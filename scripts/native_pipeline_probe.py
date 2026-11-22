"""Bounded, real native pipeline measurement with no optimizer updates.

Requires an explicitly owned emulator endpoint and bound lifecycle command.
Writes evidence only after the collector has confirmed stopped gameplay.
"""
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import threading
import time


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def diagnostic_error_type(error):
    """Export fixed categories, never arbitrary exception names or messages."""
    for kind in (KeyboardInterrupt, SystemExit, MemoryError, TimeoutError, OSError,
                 ValueError, TypeError, RuntimeError, AssertionError):
        if isinstance(error, kind):
            return kind.__name__
    return 'ExternalError'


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
    args = parser.parse_args()
    if not 1 <= args.episodes <= 10 or not 100 <= args.steps <= 2000:
        parser.error('episodes must be 1..10 and steps 100..2000')
    if not 1 <= args.torch_threads <= 64:
        parser.error('torch-threads must be 1..64')
    args.output.mkdir(parents=True, exist_ok=False)

    import torch
    from dawn_rl.emulator_stream import EmulatorStreamConfig, EmulatorStreamTransport
    from dawn_rl.hud_observations import HudCalibration
    from dawn_rl.live_cli import read_configuration, validate_measurements, _transport_diagnostics
    from dawn_rl.live_env import LiveEnvConfig, LiveRaceEnv, RaceControls
    from dawn_rl.live_training import CollectorConfig, collect_rollout, sanitize_collection_failure
    from dawn_rl.menu_controls import BoundDeviceMenus
    from dawn_rl.ppo import PPOTrainer
    from dawn_rl.race_vision import ProgressReward, RaceCalibration, RaceVision
    from dawn_rl.realtime import TimingConfig
    from dawn_rl.visual_reward import VisualRewardConfig, VisualRewardShaper
    import dawn_rl.live_training as training

    profile = deque(maxlen=4096)
    profile_entries = 0
    def measured(name, function):
        def call(*values, **kwargs):
            nonlocal profile_entries
            started = time.monotonic()
            cpu_started = time.thread_time_ns()
            try:
                return function(*values, **kwargs)
            finally:
                profile.append({'stage': name, 'started_at': started, 'ended_at': time.monotonic(),
                                'thread_cpu_seconds': (time.thread_time_ns()-cpu_started)/1e9})
                profile_entries += 1
        return call
    training._sample = measured('inference', training._sample)
    training._images = measured('collector_images', training._images)
    training._value = measured('bootstrap', training._value)

    config = read_configuration(args.config)
    torch.set_num_threads(args.torch_threads)
    torch.manual_seed(7)
    trainer = PPOTrainer.load_checkpoint(args.resume, device='cpu')
    trainer.model.eval()
    counters = lambda: (trainer.policy_version, trainer.optimizer_steps, trainer.transitions_processed)
    original_counters = counters()
    with torch.inference_mode():
        warmup = {name: torch.zeros((1, *shape), dtype=torch.uint8)
                  for name, shape in trainer.model.config.observation_shapes.items()}
        for _ in range(10):
            trainer.model.get_action_and_value(warmup)
    authorization = args.authorization_file.read_text().strip()

    def factory():
        native = EmulatorStreamTransport(EmulatorStreamConfig(**config['transport'], authorization=authorization))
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
        'checkpoint': str(args.resume), 'checkpoint_sha256': digest(args.resume),
        'initial_counters': original_counters, 'torch_threads': args.torch_threads,
        'cpu_runtime_environment': {key: os.environ.get(key) for key in ('OMP_WAIT_POLICY', 'KMP_BLOCKTIME')},
        'source_sha256': {str(p): digest(p) for p in sorted(Path('src/dawn_rl').glob('*.py'))},
        'episodes': [], 'optimizer_updates': 0,
        'effective_input_latency_measured': False,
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
    try:
        vision = RaceVision(RaceCalibration.load(config['race_calibration']))
        reward, hud = ProgressReward(**config['reward']), HudCalibration(**config['hud_calibration'])
        timing, environment = TimingConfig(**config['timing']), LiveEnvConfig(**config['environment'])
        controls, visual = RaceControls(**config['controls']), VisualRewardShaper(VisualRewardConfig(**config['visual_reward']))
        transport = factory()
        env = LiveRaceEnv(transport, vision, reward, hud,
                          timing=timing, config=environment, controls=controls,
                          transport_factory=factory, visual_reward=visual)
        for index in range(args.episodes):
            rollout = collect_rollout(trainer, env, CollectorConfig(args.steps, 60), stop_event=stop)
            metrics = {**env.metrics(), **rollout.metrics, 'transitions': rollout.batch.size}
            failures = validate_measurements(metrics, timing=TimingConfig(**config['timing']))
            record = {'index': index, 'metrics': metrics, 'passed': not failures, 'failures': failures}
            report['episodes'].append(record)
            (args.output / f'transitions-{index:02d}.jsonl').write_text(
                ''.join(json.dumps({'event': 'transition', 'rollout_index': index, **row},
                                   separators=(',', ':'))+'\n' for row in rollout.transitions))
            (args.output / 'report.json').write_text(json.dumps(report, indent=2)+'\n')
            print(json.dumps(record), flush=True)
            if failures:
                raise RuntimeError('native measurement admission failed')
        assert counters() == original_counters
        assert digest(args.resume) == report['checkpoint_sha256']
        report['passed'] = True
    except BaseException as exc:
        report['error_type'] = type(exc).__name__
        read_diagnostic('collection_failure', lambda: sanitize_collection_failure(getattr(exc, 'collection_failure', None)))
        read_diagnostic('collection_diagnostics', lambda: getattr(exc, 'collection_diagnostics', None))
        if env is not None:
            read_diagnostic('environment_diagnostics', lambda: env.diagnostics())
            read_diagnostic('transport_diagnostics', lambda: _transport_diagnostics(env.transport))
            read_diagnostic('failure_metrics', lambda: env.metrics())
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
            read_diagnostic('cleanup_transport_diagnostics', lambda: _transport_diagnostics(env.transport))
            if not report['passed']:
                read_diagnostic('failure_frames', lambda: env.save_failure_frames(args.output / 'failure-frames'),
                                fallback={'available': False})
        report['final_counters'] = counters()
        report['runtime_profile'] = {
            'file': 'runtime-profile.json', 'scope': 'recent_bounded_stage_window',
            'entry_cap': profile.maxlen, 'total_entries': profile_entries,
            'retained_entries': len(profile), 'evicted_entries': max(0, profile_entries-len(profile)),
            'retained_started_at': profile[0]['started_at'] if profile else None,
            'retained_ended_at': profile[-1]['ended_at'] if profile else None,
            'stages': ['inference', 'collector_images', 'bootstrap'],
            'cpu_scope': 'Calling-thread CPU only; excludes Torch worker threads.',
            'guard_scope': 'Before-inference freshness rejection happens before a profiled inference call.',
        }
        (args.output / 'runtime-profile.json').write_text(json.dumps(list(profile), separators=(',', ':'))+'\n')
        report['completed_at_utc'] = datetime.now(timezone.utc).isoformat()
        (args.output / 'report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({'passed': report['passed'], 'report': str(args.output / 'report.json')}), flush=True)
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
