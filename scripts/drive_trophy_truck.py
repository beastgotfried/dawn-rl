"""One frozen HCR1 Trophy Truck race. Assisted actions are never PPO samples."""
import argparse
import gc
import json
import math
from pathlib import Path
import time

import numpy as np
from PIL import Image

from dawn_rl.countryside_assist import CountrysideAssist, PROTOTYPE_SHA256, pitch
from dawn_rl.emulator_stream import EmulatorStreamConfig, EmulatorStreamTransport
from dawn_rl.hcr import HCRAction
from dawn_rl.hud_observations import HudCalibration
from dawn_rl.live_cli import read_configuration
from dawn_rl.live_env import GameplayGap, LiveEnvConfig, LiveRaceEnv, RaceControls, TerminalBeforeDispatch
from dawn_rl.menu_controls import BoundDeviceMenus
from dawn_rl.race_vision import ProgressReward, RaceCalibration, RaceVision
from dawn_rl.realtime import TimingConfig
from dawn_rl.thread_runtime import collection_thread_qos
from dawn_rl.visual_reward import VisualRewardConfig, VisualRewardShaper


class PitchAssist:
    def __init__(self):
        self.previous = None
        self.history = []

    def correct(self, rgb, timestamp, distance, policy):
        angle = pitch(rgb)
        if angle is None:
            return policy
        rate = 0
        if self.previous is not None:
            last_time, last_angle = self.previous
            dt = timestamp - last_time
            if 0 < dt < .4:
                delta = (angle - last_angle + 90) % 180 - 90
                angle = (last_angle + delta + 180) % 360 - 180
                rate = max(-160, min(160, delta / dt))
        self.previous = timestamp, angle
        if distance is not None:
            self.history.append((timestamp, distance))
        self.history = [entry for entry in self.history if timestamp - entry[0] < .65]
        speed = 12
        if len(self.history) >= 3:
            start, end = self.history[0], self.history[-1]
            speed = (end[1] - start[1]) / (end[0] - start[0])
        limit = max(37, min(70, 94 - 3.6 * speed))
        predicted = angle + .32 * rate
        if predicted > limit:
            return HCRAction.BRAKE_REVERSE
        if predicted < limit - 13:
            return HCRAction.ACCELERATE
        return policy


def _require_history(sample):
    history = getattr(sample, 'frame_sequence_ids', ())
    if (sample.valid_frames != 4 or len(history) != 4 or history[-1] != sample.sequence_id
            or any(type(seq) is not int or seq < 0 for seq in history)
            or any(a >= b for a, b in zip(history, history[1:]))):
        raise ValueError('inference requires four chronological history frames ending at the head')


def choose_action(sample, images, runner, assist, now, max_age):
    reading = sample.reading
    if reading.state != 'gameplay' or not .9 <= reading.state_confidence <= 1:
        raise ValueError('inference requires verified gameplay')
    _require_history(sample)
    if not 0 <= now - sample.captured_at < max_age:
        raise ValueError('stale input')
    logits, value = runner.forward_numpy(images)
    if not np.isfinite(logits).all() or not np.isfinite(value).all():
        raise ValueError('nonfinite policy output')
    policy = HCRAction(int(np.argmax(logits)))
    distance = reading.distance_m if reading.confidence >= .9 else None
    return policy, assist.correct(sample.diagnostic_pixels, sample.captured_at, distance, policy)


def _release_time(env, gap: GameplayGap):
    release = gap.release_receipt
    released = release.get('accepted_at') if isinstance(release, dict) else None
    if (not isinstance(release, dict) or release.get('accepted') is not True
            or type(release.get('applied_action')) is not int or release['applied_action'] != HCRAction.COAST
            or type(release.get('lease_expirations')) is not int
            or release['lease_expirations'] != 0 or env._lease_expirations != 0
            or type(released) not in (float, int)
            or not gap.sample.captured_at < released <= time.monotonic()
            or (gap.interrupted_until is not None and not released < gap.interrupted_until)):
        raise ValueError('unconfirmed release after source gap')
    return released


def resume_after_gap(env, gap: GameplayGap):
    """Start a new frozen decision segment, without credit for uncontrolled travel."""
    released = _release_time(env, gap)
    source = gap.sample
    deadline = min(released + env.config.frame_timeout_seconds,
                   env._episode_started + env.config.max_episode_seconds)
    sequence = source.sequence_id
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise ValueError('no fresh history after release')
        sample = env.capture.latest(after_sequence=sequence, timeout=remaining)
        reading = sample.reading
        if (sample.sequence_id <= sequence or sample.invalidations != source.invalidations
                or sample.generation != source.generation or reading.state != 'gameplay'
                or not .9 <= reading.state_confidence <= 1):
            raise ValueError('screen changed after source gap')
        sequence = sample.sequence_id
        if sample.valid_frames != 4:
            continue
        stamps = sample.frame_timestamps
        if (len(stamps) != 4 or stamps[-1] != sample.captured_at
                or any(type(t) not in (float, int) or not math.isfinite(t) for t in stamps)
                or any(a >= b for a, b in zip(stamps, stamps[1:]))):
            raise ValueError('invalid timestamps after source gap')
        _require_history(sample)
        if (stamps[0] > released and sample.frame_sequence_ids[0] > source.sequence_id
                and reading.distance_m is not None and reading.confidence >= env.reward.min_confidence):
            break
    now = time.monotonic()
    dt = sample.captured_at - env.reward.measured_at
    if (now >= deadline or not 0 <= now - sample.captured_at < env.timing.max_frame_age_seconds
            or not 0 < dt <= .5 or abs(reading.distance_m - env.reward.distance_m)
            > env.reward.max_speed_mps * dt + env.reward.quantization_slack_m):
        raise ValueError('stale or implausible observation after release')
    env.reward.reset(reading, sample.captured_at)
    if env.visual_reward is not None:
        env.visual_reward.reset()
    env._decision = sample
    env._next_tick = now + 1 / env.timing.control_hz
    return env._copy_images(sample), env._info(sample), released


def drive(env, runner, report, *, countryside_assist=False):
    assist_type = CountrysideAssist if countryside_assist else PitchAssist
    assist = assist_type()
    report['mode'] = 'countryside-assist' if countryside_assist else 'pitch-assist'
    if countryside_assist:
        report['assist_prototype_sha256'] = PROTOTYPE_SHA256
    env.capture.latest(after_sequence=6, timeout=1.0)
    images, info = env.reset()
    report['maximum_m'] = info['distance_m']
    report['first_sequence'] = info['source_sequence_id']
    while True:
        sample = env._decision
        if sample is None or sample.sequence_id != info['source_sequence_id']:
            raise ValueError('missing or mismatched decision frame')
        latest = env.capture.latest(timeout=env.config.frame_timeout_seconds)
        if latest.invalidations != sample.invalidations:
            raise ValueError('discontinuous input before inference')
        if latest.reading.state == 'terminal':
            env._fresh(latest)
            if not report['actions'] or latest.captured_at <= sample.captured_at:
                raise ValueError('terminal without a preceding action')
            report['result'] = 'terminal'
            return
        if (latest.reading.state != 'gameplay' or latest.generation != sample.generation
                or latest.valid_frames != 4 or not .9 <= latest.reading.state_confidence <= 1):
            raise ValueError('unverified screen before inference')
        policy, action = choose_action(sample, images, runner, assist, time.monotonic(),
                                       env.timing.max_frame_age_seconds)
        report['last_inference_sequence'] = sample.sequence_id
        report['inferences'].append({'sequence': sample.sequence_id, 'state': sample.reading.state,
                                     'confidence': sample.reading.state_confidence,
                                     'history': sample.frame_sequence_ids})
        if not 0 <= time.monotonic() - sample.captured_at < env.timing.max_frame_age_seconds:
            raise ValueError('stale input after assist')
        try:
            images, _, terminal, truncated, info = env.step(action, release_on_history_loss=True)
        except GameplayGap as exc:
            gaps = report.setdefault('source_interruptions', [])
            if len(gaps) >= 3:
                raise
            event = {'sequence': sample.sequence_id, 'action': int(action),
                     'accepted_at': exc.receipt['accepted_at'], 'gap_sequence': exc.sample.sequence_id,
                     'previous_distance_m': env.reward.distance_m}
            gaps.append(event)
            images, info, released = resume_after_gap(env, exc)
            event.update(released_at=released, resumed_sequence=info['source_sequence_id'],
                         resumed_distance_m=info['distance_m'],
                         uncredited_delta_m=info['distance_m'] - event['previous_distance_m'])
            assist = assist_type()
            continue
        except TerminalBeforeDispatch as exc:
            report['cancelled_before_dispatch'] = {'sequence': sample.sequence_id, 'action': int(action)}
            info, terminal, truncated = exc.info, True, False
        else:
            report['actions'].append({'sequence': sample.sequence_id, 'policy': int(policy),
                                      'action': int(action), 'age_ms': info['source_age_at_schedule_ms'],
                                      'expirations': info['lease_expirations']})
            if (not 0 <= info['source_age_at_schedule_ms'] < env.timing.max_frame_age_seconds * 1000
                    or type(info['lease_expirations']) is not int or info['lease_expirations'] != 0):
                raise ValueError('stale or expired action receipt')
        if info['distance_m'] is not None:
            report['maximum_m'] = max(report['maximum_m'], info['distance_m'])
        if terminal or truncated:
            report['result'] = 'terminal' if terminal else info['truncation_reason']
            return


def close_and_report(env, output, report):
    report['closed'] = False
    try:
        env.close()
        report['closed'] = True
    finally:
        report['episode_outcome'] = report['result']
        report['uninterrupted'] = (report['closed'] and report.get('halt') is True
                                   and report['result'] == 'terminal' and not report.get('source_interruptions'))
        if not report['closed'] or not report.get('halt'):
            report['result'] = 'failed'
        try:
            report['transport'] = env.transport.diagnostics()
            report['metrics'] = env.metrics()
            report['trace'] = env.capture.diagnostic_trace_snapshot()
        except Exception:
            report['diagnostics_unavailable'] = True
        (output / 'report.json').write_text(json.dumps(report, allow_nan=False) + '\n')
    env.save_failure_frames(output / 'failure-frames')


def main():
    import cv2
    import torch
    from dawn_rl.fast_inference import NativeBnnsPolicyRunner
    from dawn_rl.ppo import PPOTrainer

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('config', 'checkpoint', 'authorization-file', 'menu-command', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--countryside-assist', action='store_true',
                        help='opt into the experimental Countryside bridge assist for this frozen diagnostic')
    args = parser.parse_args()
    cfg = read_configuration(args.config)
    calibration = RaceCalibration.load(cfg['race_calibration'])
    if not calibration.ready or (calibration.width, calibration.height) != (1200, 540):
        parser.error('expected the calibrated 1200x540 Trophy Truck profile')
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    trainer = PPOTrainer.load_checkpoint(args.checkpoint, device='cpu')
    trainer.model.eval()
    runner = NativeBnnsPolicyRunner(trainer.model)
    timing = TimingConfig(**cfg['timing'])
    config = LiveEnvConfig(**cfg['environment'])
    if trainer.model.config.observation_shapes != {
        'screen': (12, 72, 160), 'fuel': (3, 16, 96), 'rpm': (3, 48, 64),
    } or timing.control_hz != 10 or timing.history_hz not in (15, 30):
        parser.error('expected a visual-only 10 Hz Trophy Truck checkpoint and profile')
    visual = VisualRewardShaper(VisualRewardConfig(**cfg['visual_reward']))
    if args.authorization_file.stat().st_size > 16384:
        parser.error('authorization file exceeds 16 KiB')
    stream = EmulatorStreamConfig(**cfg['transport'], authorization=args.authorization_file.read_text().strip())
    args.output.mkdir(parents=True, exist_ok=False)
    report = {'policy_version': trainer.policy_version, 'actions': [], 'inferences': [],
              'result': 'failed', 'halt': False}
    gc.collect()
    with collection_thread_qos(), EmulatorStreamTransport(stream) as transport:
        env = LiveRaceEnv(BoundDeviceMenus(transport, args.menu_command), RaceVision(calibration),
                          ProgressReward(**cfg['reward']), HudCalibration(**cfg['hud_calibration']),
                          timing=timing, config=config, controls=RaceControls(**cfg['controls']),
                          visual_reward=visual)
        stopped = None
        restore_gc = gc.isenabled()
        gc.disable()
        try:
            drive(env, runner, report, countryside_assist=args.countryside_assist)
        finally:
            try:
                env.halt()
                stopped = env.capture.latest()
                if stopped.reading.state == 'terminal':
                    deadline = time.monotonic() + 2
                    while time.monotonic() < deadline:
                        stopped = env.capture.latest(after_sequence=stopped.sequence_id)
                report['stopped'] = stopped.reading.terminal_reason or stopped.reading.state
                if report['result'] == 'terminal' and stopped.reading.state != 'terminal':
                    raise ValueError('unverified result screen')
                report['halt'] = True
            finally:
                try:
                    close_and_report(env, args.output, report)
                finally:
                    if restore_gc:
                        gc.enable()
                if stopped is not None and stopped.diagnostic_pixels is not None:
                    Image.fromarray(stopped.diagnostic_pixels).save(args.output / 'stopped.png')
    print(report['result'], report['maximum_m'], 'm', report['stopped'],
          'interruptions:', len(report.get('source_interruptions', [])))


if __name__ == '__main__':
    main()
