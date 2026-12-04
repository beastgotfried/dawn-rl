"""Bounded, real native pipeline measurement with no optimizer updates.

Requires an explicitly owned emulator endpoint and bound lifecycle command.
Writes evidence only after the collector has confirmed stopped gameplay.
"""
from __future__ import annotations

import argparse
import gc
from collections import deque
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import os
import resource
from pathlib import Path
import signal
import threading
import time
import weakref


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def diagnostic_error_type(error):
    """Export fixed categories, never arbitrary exception names or messages."""
    for kind in (KeyboardInterrupt, SystemExit, MemoryError, TimeoutError, OSError,
                 ValueError, TypeError, RuntimeError, AssertionError):
        if isinstance(error, kind):
            return kind.__name__
    return 'ExternalError'


def export_trajectory_evidence(env, directory):
    archive = env.save_trajectory_evidence(directory)
    return {'manifest_file': str(directory/'manifest.json'),
            'manifest_sha256': digest(directory/'manifest.json'),
            'retained_frames': archive['retained_frames'], 'counts': archive['counts'],
            'export_complete': archive['export_complete'], 'coverage_complete': False,
            'optimizer_updates': 0, 'scope': 'diagnostic no-learning collection'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--resume', type=Path, required=True)
    parser.add_argument('--authorization-file', type=Path, required=True)
    parser.add_argument('--menu-command', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--episodes', type=int, default=3)
    parser.add_argument('--steps', type=int, default=1200)
    parser.add_argument('--torch-threads', type=int, default=4)
    parser.add_argument('--override-discounts', action='store_true',
                        help='Apply configured gamma/lambda on resume, retaining all other learner state')
    parser.add_argument('--host-activity-pid', action='append', default=[], metavar='LABEL=PID',
                        help='Sample bounded host activity for an explicit process; never control it')
    parser.add_argument('--diagnostic-stages', action='store_true',
                        help='Record bounded substage, process-resource and GC timing for fault attribution')
    args = parser.parse_args()
    if not 1 <= args.episodes <= 10 or not 100 <= args.steps <= 2000:
        parser.error('episodes must be 1..10 and steps 100..2000')
    if not 1 <= args.torch_threads <= 64:
        parser.error('torch-threads must be 1..64')
    host_pids = {}
    for value in args.host_activity_pid:
        label, separator, pid = value.partition('=')
        if (not separator or not label.replace('_', '').isalnum()
                or len(label) > 40 or not pid.isdecimal() or int(pid) <= 0 or label in host_pids):
            parser.error('host activity processes require unique alphanumeric LABEL=positivePID')
        host_pids[label] = int(pid)
    args.output.mkdir(parents=True, exist_ok=False)

    import torch
    from dawn_rl.emulator_stream import EmulatorStreamConfig, EmulatorStreamTransport
    from dawn_rl.hud_observations import HudCalibration
    from dawn_rl.live_cli import read_configuration, validate_measurements, _transport_diagnostics, _configure_resumed_ppo
    from dawn_rl.live_env import LiveEnvConfig, LiveRaceEnv, RaceControls
    from dawn_rl.live_training import CollectorConfig, collect_rollout, sanitize_collection_failure
    from dawn_rl.menu_controls import BoundDeviceMenus
    from dawn_rl.ppo import PPOConfig, PPOTrainer
    from dawn_rl.race_vision import ProgressReward, RaceCalibration, RaceVision
    from dawn_rl.realtime import TimingConfig
    from dawn_rl.visual_reward import VisualRewardConfig, VisualRewardShaper
    import dawn_rl.live_training as training

    profile = deque(maxlen=4096)
    profile_entries = 0
    gc_events = deque(maxlen=256)
    def observe_gc(phase, info):
        gc_events.append({'phase': phase, 'generation': info.get('generation'),
                          'at': time.monotonic(), 'thread_id': threading.get_ident()})
    if args.diagnostic_stages:
        gc.callbacks.append(observe_gc)
    def measured(name, function):
        def call(*values, **kwargs):
            nonlocal profile_entries
            started = time.monotonic()
            cpu_started = time.thread_time_ns()
            usage_before = resource.getrusage(resource.RUSAGE_SELF) if args.diagnostic_stages else None
            try:
                return function(*values, **kwargs)
            finally:
                entry = {'stage': name, 'started_at': started, 'ended_at': time.monotonic(),
                         'thread_cpu_seconds': (time.thread_time_ns()-cpu_started)/1e9,
                         'native_thread_id': threading.get_native_id()}
                if usage_before is not None:
                    after = resource.getrusage(resource.RUSAGE_SELF)
                    entry['process_resource_delta'] = {key: getattr(after, key)-getattr(usage_before, key)
                        for key in ('ru_utime', 'ru_stime', 'ru_minflt', 'ru_majflt', 'ru_nvcsw', 'ru_nivcsw')}
                profile.append(entry)
                profile_entries += 1
        return call
    training._sample = measured('inference', training._sample)
    training._forward = measured('prepared_forward', training._forward)
    from dawn_rl.visual_reward import VisualRewardShaper
    VisualRewardShaper.measure = measured('visual_measurement', VisualRewardShaper.measure)
    training._images = measured('collector_images', training._images)
    training._value = measured('bootstrap', training._value)

    config = read_configuration(args.config)
    torch.set_num_threads(args.torch_threads)
    torch.manual_seed(7)
    trainer = PPOTrainer.load_checkpoint(args.resume, device='cpu')
    learner_configuration = _configure_resumed_ppo(
        trainer, PPOConfig(**config['ppo']), override_discounts=args.override_discounts)
    trainer.model.eval()
    if args.diagnostic_stages:
        trainer.model.forward = measured('model_forward', trainer.model.forward)
        trainer.model.get_action_and_value = measured('action_distribution', trainer.model.get_action_and_value)
        trainer.model.get_action_and_value_from_output = measured(
            'action_distribution_finish', trainer.model.get_action_and_value_from_output)
    counters = lambda: (trainer.policy_version, trainer.optimizer_steps, trainer.transitions_processed)
    original_counters = counters()
    with torch.inference_mode():
        dtypes = getattr(trainer.model.config, 'observation_dtypes', {})
        warmup = {name: torch.zeros((1, *shape), dtype=dtypes.get(name, torch.uint8))
                  for name, shape in trainer.model.config.observation_shapes.items()}
        for _ in range(10):
            trainer.model.get_action_and_value(warmup)
    authorization = args.authorization_file.read_text().strip()
    host_activity = None
    if host_pids:
        from hcr_host_activity import HostActivitySampler
        host_activity = HostActivitySampler({'trainer': os.getpid(), **host_pids})
        host_activity.start()
    native_transports = []

    def factory():
        native = EmulatorStreamTransport(EmulatorStreamConfig(**config['transport'], authorization=authorization))
        native_transports.append(native)
        if host_activity is not None:
            host_activity.add_pid('bridge', native._bridge.pid)
            host_activity.add_pid('guardian', native._guardian.pid)
        try:
            return BoundDeviceMenus(native, args.menu_command)
        except BaseException:
            native.close()
            raise

    stop = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.set())
    report = {
        'schema_version': 1, 'kind': 'native_pipeline_no_learning', 'passed': False,
        'started_at_utc': datetime.now(timezone.utc).isoformat(),
        'config': str(args.config), 'config_sha256': digest(args.config),
        'calibration': config['race_calibration'],
        'calibration_sha256': digest(config['race_calibration']),
        'checkpoint': str(args.resume), 'checkpoint_sha256': digest(args.resume),
        'initial_counters': original_counters, 'torch_threads': args.torch_threads,
        'learner_configuration': learner_configuration,
        'cpu_runtime_environment': {key: os.environ.get(key) for key in ('OMP_WAIT_POLICY', 'KMP_BLOCKTIME')},
        'source_sha256': {str(p): digest(p) for p in sorted(Path('src/dawn_rl').glob('*.py'))},
        'episodes': [], 'optimizer_updates': 0,
        'effective_input_latency_measured': False,
        'diagnostic_stages': args.diagnostic_stages,
    }
    (args.output / 'configuration.json').write_text(json.dumps(config, indent=2)+'\n')

    def read_diagnostic(field, operation, fallback=None):
        # A reporting failure must not replace the original collection error or
        # prevent the remaining diagnostic reads and mandatory cleanup below.
        try:
            report[field] = operation()
        except BaseException as diagnostic_error:
            report.setdefault('diagnostic_error_types', {})[field] = diagnostic_error_type(diagnostic_error)
            report[field] = {'diagnostics_unavailable': True} if fallback is None else fallback

    env = transport = None
    exported_perception_epochs = set()
    last_exported_recorder = None

    def export_perception_trace():
        if env is None or not config['environment'].get('diagnostic_trace'):
            return
        epoch = env._stream_epoch
        if epoch in exported_perception_epochs:
            return
        value = env.capture.diagnostic_trace_snapshot()
        trace_path = args.output / f'perception-trace-{epoch:02d}.json'
        trace_path.write_text(json.dumps(value, indent=2)+'\n')
        report.setdefault('perception_traces', []).append(
            {'stream_epoch': epoch, 'file': trace_path.name, 'sha256': digest(trace_path)})
        exported_perception_epochs.add(epoch)

    try:
        vision = RaceVision(RaceCalibration.load(config['race_calibration']))
        reward, hud = ProgressReward(**config['reward']), HudCalibration(**config['hud_calibration'])
        timing, environment = TimingConfig(**config['timing']), LiveEnvConfig(**config['environment'])
        controls, visual = RaceControls(**config['controls']), VisualRewardShaper(VisualRewardConfig(**config['visual_reward']))
        if args.diagnostic_stages:
            visual.fuel_estimator = measured('fuel_estimator', visual.fuel_estimator)
            visual.pose_estimator = measured('pose_estimator', visual.pose_estimator)
        transport = factory()
        env = LiveRaceEnv(transport, vision, reward, hud,
                          timing=timing, config=environment, controls=controls,
                          transport_factory=factory, visual_reward=visual,
                          **({'trajectory_evidence_config':config['trajectory_evidence']}
                             if 'trajectory_evidence' in config else {}))
        if args.diagnostic_stages:
            env.step = measured('environment_step', env.step)
            env._advance_reward = measured('visual_reward', env._advance_reward)
        for index in range(args.episodes):
            rollout = collect_rollout(trainer, env, CollectorConfig(
                args.steps, config['environment']['max_episode_seconds']), stop_event=stop)
            metrics = {**env.metrics(), **rollout.metrics, 'transitions': rollout.batch.size}
            failures = validate_measurements(metrics, timing=TimingConfig(**config['timing']))
            record = {'index': index, 'metrics': metrics, 'passed': not failures, 'failures': failures}
            if getattr(env, '_trajectory_evidence', None) is not None:
                directory=args.output/'trajectory-evidence'/f'collection-{index:04d}'
                record['trajectory_evidence']=export_trajectory_evidence(env,directory)
                # Do not retain the previous episode's pixel budget through
                # reset while the next recorder is collecting another one.
                last_exported_recorder=weakref.ref(env._trajectory_evidence)
            report['episodes'].append(record)
            if config['environment'].get('diagnostic_trace'):
                read_diagnostic('post_halt_perception_tail', lambda: env.capture.recent_metadata())
                read_diagnostic('perception_trace_export', export_perception_trace)
            (args.output / f'transitions-{index:02d}.jsonl').write_text(
                ''.join(json.dumps({'event': 'transition', 'rollout_index': index, **row},
                                   separators=(',', ':'))+'\n' for row in rollout.transitions))
            (args.output / 'report.json').write_text(json.dumps(report, indent=2)+'\n')
            print(json.dumps(record), flush=True)
            if failures:
                raise RuntimeError('native measurement admission failed')
        assert counters() == original_counters
        assert digest(args.resume) == report['checkpoint_sha256']
        assert digest(args.config) == report['config_sha256']
        assert digest(config['race_calibration']) == report['calibration_sha256']
        report['passed'] = True
    except BaseException as exc:
        report['error_type'] = type(exc).__name__
        read_diagnostic('collection_failure', lambda: sanitize_collection_failure(getattr(exc, 'collection_failure', None)))
        read_diagnostic('collection_diagnostics', lambda: getattr(exc, 'collection_diagnostics', None))
        if env is not None:
            read_diagnostic('environment_diagnostics', lambda: env.diagnostics())
            read_diagnostic('transport_diagnostics', lambda: _transport_diagnostics(env.transport))
            read_diagnostic('failure_metrics', lambda: env.metrics())
            if config['environment'].get('diagnostic_trace'):
                read_diagnostic('post_halt_perception_tail', lambda: env.capture.recent_metadata())
    finally:
        if env is None and transport is not None:
            try:
                transport.close()
                report['environment_closed'] = True
            except BaseException as exc:
                report.update(environment_closed=False, passed=False, cleanup_error_type=diagnostic_error_type(exc))
        if env is not None:
            try:
                env.close()
                report['environment_closed'] = True
            except BaseException as exc:
                report.update(environment_closed=False, passed=False, cleanup_error_type=diagnostic_error_type(exc))
            if (getattr(env, '_trajectory_evidence', None) is not None
                    and (last_exported_recorder is None
                         or env._trajectory_evidence is not last_exported_recorder())):
                # Retain accepted pre-failure frames if mandatory close now
                # confirms release; the env still enforces its stopped gate.
                read_diagnostic('final_trajectory_evidence', lambda: export_trajectory_evidence(
                    env, args.output/'trajectory-evidence'/'final-cleanup'))
            read_diagnostic('cleanup_transport_diagnostics', lambda: _transport_diagnostics(env.transport))
            if config['environment'].get('diagnostic_trace'):
                read_diagnostic('post_cleanup_perception_tail', lambda: env.capture.recent_metadata())
                read_diagnostic('selection_trace', env.selection_trace_snapshot)
                read_diagnostic('perception_trace_export', export_perception_trace)
            if not report['passed']:
                read_diagnostic('failure_frames', lambda: env.save_failure_frames(args.output / 'failure-frames'),
                                fallback={'available': False})
        if host_activity is not None:
            host_activity.stop()
            read_diagnostic('host_activity', host_activity.snapshot)
        if config['transport'].get('diagnostic_trace'):
            read_diagnostic('capture_traces', lambda: [
                {'stream_epoch': index, 'trace': native.capture_trace_snapshot()}
                for index, native in enumerate(native_transports)])
        for field in ('host_activity', 'capture_traces', 'selection_trace'):
            if field in report:
                trace_path = args.output / (field.replace('_', '-') + '.json')
                trace_path.write_text(json.dumps(report[field], indent=2)+'\n')
                report[field] = {'file': trace_path.name, 'sha256': digest(trace_path)}
        report['final_counters'] = counters()
        if args.diagnostic_stages:
            gc.callbacks.remove(observe_gc)
            report['gc_events'] = list(gc_events)
        report['runtime_profile'] = {
            'file': 'runtime-profile.json', 'scope': 'recent_bounded_stage_window',
            'entry_cap': profile.maxlen, 'total_entries': profile_entries,
            'retained_entries': len(profile), 'evicted_entries': max(0, profile_entries-len(profile)),
            'retained_started_at': profile[0]['started_at'] if profile else None,
            'retained_ended_at': profile[-1]['ended_at'] if profile else None,
            'stages': ['inference', 'prepared_forward', 'visual_measurement', 'collector_images', 'bootstrap'] + (
                ['model_forward', 'action_distribution', 'action_distribution_finish', 'environment_step', 'visual_reward',
                 'fuel_estimator', 'pose_estimator']
                if args.diagnostic_stages else []),
            'cpu_scope': 'Calling-thread CPU only; excludes Torch worker threads.',
            'process_resource_scope': 'Process-wide deltas, including concurrent perception threads; not per-stage CPU attribution.',
            'guard_scope': 'Before-inference freshness rejection happens before a profiled inference call.',
            'inference_scope': 'inference is the _sample call: full forward+draw synchronously, draw/validation only with prepared_forward. Collector inference timestamps include joined measurement/reward wait; split stages identify compute separately.',
        }
        (args.output / 'runtime-profile.json').write_text(json.dumps(list(profile), separators=(',', ':'))+'\n')
        report['completed_at_utc'] = datetime.now(timezone.utc).isoformat()
        (args.output / 'report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({'passed': report['passed'], 'report': str(args.output / 'report.json')}), flush=True)
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
