"""One frozen HCR1 Trophy Truck race. Assisted actions are never PPO samples."""
import argparse
import gc
import json
import math
from pathlib import Path
import time

import numpy as np
from PIL import Image

from dawn_rl.emulator_stream import EmulatorStreamConfig, EmulatorStreamTransport
from dawn_rl.hcr import HCRAction
from dawn_rl.hud_observations import HudCalibration
from dawn_rl.live_cli import read_configuration
from dawn_rl.live_env import LiveEnvConfig, LiveRaceEnv, RaceControls, TerminalBeforeDispatch
from dawn_rl.menu_controls import BoundDeviceMenus
from dawn_rl.race_vision import ProgressReward, RaceCalibration, RaceVision
from dawn_rl.realtime import TimingConfig
from dawn_rl.thread_runtime import collection_thread_qos
from dawn_rl.visual_reward import VisualRewardConfig, VisualRewardShaper


def pitch(rgb):
    """Estimate nose-up degrees from the orange body, not the wheels or terrain."""
    import cv2

    body = rgb[120:405, 60:475]
    mask = cv2.inRange(body, (250, 169, 14), (255, 175, 20))
    for color in ((254, 174, 85), (253, 139, 11), (254, 197, 89), (210, 142, 13)):
        mask |= cv2.inRange(body, tuple(n - 2 for n in color), tuple(n + 2 for n in color))
    m = cv2.moments(mask, True)
    x, y, z = m['mu20'], m['mu02'], m['mu11']
    if m['m00'] < 450 or math.hypot(x - y, 2 * z) < .62 * (x + y):
        return None
    angle = .5 * math.atan2(-2 * z, x - y)
    c, s = math.cos(angle), -math.sin(angle)
    # The long nose resolves the 180-degree ambiguity of the principal axis.
    skew = m['mu30'] * c**3 + 3 * m['mu21'] * c*c*s + 3 * m['mu12'] * c*s*s + m['mu03'] * s**3
    if skew < 0:
        angle += math.pi
    return (math.degrees(angle) + 5.5 + 180) % 360 - 180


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


def choose_action(sample, images, runner, assist, now, max_age):
    reading = sample.reading
    if reading.state != 'gameplay' or not .9 <= reading.state_confidence <= 1:
        raise ValueError('inference requires verified gameplay')
    if sample.valid_frames != 4:
        raise ValueError('incomplete scene history')
    if not 0 <= now - sample.captured_at < max_age:
        raise ValueError('stale input')
    logits, value = runner.forward_numpy(images)
    if not np.isfinite(logits).all() or not np.isfinite(value).all():
        raise ValueError('nonfinite policy output')
    policy = HCRAction(int(np.argmax(logits)))
    distance = reading.distance_m if reading.confidence >= .9 else None
    return policy, assist.correct(sample.diagnostic_pixels, sample.captured_at, distance, policy)


def drive(env, runner, report):
    assist = PitchAssist()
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
        if latest.reading.state != 'gameplay' or latest.generation != sample.generation:
            raise ValueError('unverified screen before inference')
        policy, action = choose_action(sample, images, runner, assist, time.monotonic(),
                                       env.timing.max_frame_age_seconds)
        report['last_inference_sequence'] = sample.sequence_id
        report['inferences'].append({'sequence': sample.sequence_id, 'state': sample.reading.state,
                                     'confidence': sample.reading.state_confidence,
                                     'history': sample.frame_sequence_ids})
        try:
            images, _, terminal, truncated, info = env.step(action)
        except TerminalBeforeDispatch as exc:
            report['cancelled_before_dispatch'] = {'sequence': sample.sequence_id, 'action': int(action)}
            info, terminal, truncated = exc.info, True, False
        else:
            report['actions'].append({'sequence': sample.sequence_id, 'policy': int(policy),
                                      'action': int(action), 'age_ms': info['source_age_at_schedule_ms'],
                                      'expirations': info['lease_expirations']})
        if info['distance_m'] is not None:
            report['maximum_m'] = max(report['maximum_m'], info['distance_m'])
        if terminal or truncated:
            report['result'] = 'terminal' if terminal else info['truncation_reason']
            return


def main():
    import cv2
    import torch
    from dawn_rl.fast_inference import NativeBnnsPolicyRunner
    from dawn_rl.ppo import PPOTrainer

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('config', 'checkpoint', 'authorization-file', 'menu-command', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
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
    } or timing.control_hz != 10:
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
            drive(env, runner, report)
        finally:
            try:
                env.halt()
                report['halt'] = True
                stopped = env.capture.latest()
                if stopped.reading.state == 'terminal':
                    deadline = time.monotonic() + 2
                    while time.monotonic() < deadline:
                        stopped = env.capture.latest(after_sequence=stopped.sequence_id)
                report['stopped'] = stopped.reading.terminal_reason or stopped.reading.state
                if report['result'] == 'terminal' and stopped.reading.state != 'terminal':
                    raise ValueError('unverified result screen')
            finally:
                try:
                    env.close()
                finally:
                    if restore_gc:
                        gc.enable()
                report['metrics'] = env.metrics()
                report['trace'] = env.capture.diagnostic_trace_snapshot()
                (args.output / 'report.json').write_text(json.dumps(report, allow_nan=False) + '\n')
                env.save_failure_frames(args.output / 'failure-frames')
                if stopped is not None and stopped.diagnostic_pixels is not None:
                    Image.fromarray(stopped.diagnostic_pixels).save(args.output / 'stopped.png')
    print(report['result'], report['maximum_m'], 'm', report['stopped'])


if __name__ == '__main__':
    main()
