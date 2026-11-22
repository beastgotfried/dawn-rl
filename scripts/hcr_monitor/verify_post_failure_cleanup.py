"""Explicit zero-pressure release and fresh stopped-state evidence; no driving."""
from pathlib import Path
import datetime
import hashlib
import json
import subprocess
import threading
import time

from PIL import Image
from dawn_rl.emulator_stream import EmulatorStreamConfig, FrameDecoder, _GrpcClient
from dawn_rl.race_vision import RaceCalibration, RaceVision

ROOT = Path.cwd()
UTC = datetime.timezone.utc


def now():
    return datetime.datetime.now(UTC).isoformat()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    manifest = json.loads(Path('artifacts/native-session-002/active-monitor.json').read_text())
    RUN = Path(manifest['run_dir'])
    OUT = RUN / ('post-failure-cleanup-' + datetime.datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ'))
    OUT.mkdir(exist_ok=False)
    command = subprocess.run(['ps', '-p', str(manifest['pid']), '-o', 'command='], capture_output=True, text=True).stdout
    assert not command.strip(), 'Old trainer PID still exists'
    status_path, error_path = RUN / 'status.json', RUN / 'launch-error.json'
    status, error = json.loads(status_path.read_text()), json.loads(error_path.read_text())
    cleanup = error['cleanup_transport_diagnostics']
    assert cleanup['closed'] and cleanup['stop_requested']
    assert not cleanup['bridge_alive'] and not cleanup['guardian_alive']
    cfg = json.loads(Path(manifest['config']).read_text())
    config = EmulatorStreamConfig(**cfg['transport'], authorization=Path(manifest['authorization_file']).read_text().strip())
    checkpoint = Path(status['last_checkpoint'])
    report = {
        'schema_version': 1, 'kind': 'post_failure_cleanup', 'from_run_dir': str(RUN),
        'pid': manifest['pid'], 'process_command_marker': manifest['process_command_marker'],
        'window_id': manifest['window_id'], 'monitor_stop_after_utc': manifest['monitor_stop_after_utc'],
        'status_sha256': digest(status_path), 'launch_error_sha256': digest(error_path),
        'trainer_command_absent': True, 'transport_cleanup': cleanup,
        'checkpoint': {'path': str(checkpoint), 'sha256': digest(checkpoint), 'policy_version': status['learner_counters']['policy_version']},
        'release': {'operation': 'release_all', 'contacts': [0, 1, 2], 'pressure': 0,
                    'rpc_timeout_seconds': config.rpc_timeout_seconds, 'acknowledgements': []},
    }
    client = _GrpcClient(config)
    timer = threading.Timer(10, client.close)
    timer.daemon = True
    timer.start()
    try:
        for _ in range(3):
            started_at = now()
            started = time.monotonic()
            client.release_all()
            elapsed = time.monotonic() - started
            report['release']['acknowledgements'].append({
                'acknowledged': True, 'started_at_utc': started_at,
                'completed_at_utc': now(), 'elapsed_seconds': elapsed,
            })
            assert elapsed <= config.rpc_timeout_seconds
            time.sleep(config.rpc_timeout_seconds)
        release_end = datetime.datetime.fromisoformat(report['release']['acknowledgements'][-1]['completed_at_utc'])
        decoder = FrameDecoder(config)
        vision = RaceVision(RaceCalibration.load(cfg['race_calibration']))
        samples = []
        for message in client.frames():
            frame = decoder.decode(message)
            captured = datetime.datetime.fromtimestamp(message.timestampUs / 1_000_000, UTC)
            reading = vision.analyze(frame.pixels)
            assert captured > release_end
            report['last_observed_state'] = reading.state
            assert reading.state in ('terminal', 'paused', 'ready', 'menu')
            assert reading.terminal_reason not in ('revive_prompt', 'revive_prompt_obscured')
            assert time.monotonic() - frame.captured_at <= cfg['timing']['max_frame_age_seconds']
            samples.append({'state': reading.state, 'terminal_reason': reading.terminal_reason,
                            'sequence_id': frame.sequence_id, 'captured_at_utc': captured.isoformat()})
            if len(samples) >= 30:
                image_path = OUT / 'stopped.png'
                Image.fromarray(frame.pixels).save(image_path)
                evidence = {'state': reading.state, 'recognized': True, 'captured_at_utc': captured.isoformat(),
                            'calibration_sha256': digest(Path(cfg['race_calibration'])),
                            'image_path': str(image_path), 'image_sha256': digest(image_path), 'samples': samples}
                evidence_path = OUT / 'stopped-state.json'
                evidence_path.write_text(json.dumps(evidence, indent=2) + '\n')
                report['stopped_state'] = {key: evidence[key] for key in ('state', 'recognized', 'captured_at_utc')}
                report['stopped_state'].update(evidence_file=str(evidence_path), evidence_sha256=digest(evidence_path))
                break
        assert 'stopped_state' in report
    except BaseException as exc:
        report['verification_error'] = {'type': type(exc).__name__, 'stage': 'release_or_stopped_state'}
        (OUT / 'failed-evidence.json').write_text(json.dumps(report, indent=2) + '\n')
        raise
    finally:
        timer.cancel()
        client.close()
    report['observed_at_utc'] = now()
    assert digest(status_path) == report['status_sha256'] and digest(error_path) == report['launch_error_sha256']
    (OUT / 'evidence.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'evidence': str(OUT / 'evidence.json'), 'release_acknowledgements': report['release']['acknowledgements'], 'stopped_state': report['stopped_state']}, indent=2))


if __name__ == '__main__':
    main()
