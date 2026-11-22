"""Request orderly stop for the verified training PID at one fixed window end."""
from pathlib import Path
import argparse
import datetime
import json
import os
import signal
import shlex
import subprocess
import time


def matches(manifest):
    result = subprocess.run(
        ['ps', '-p', str(manifest['pid']), '-o', 'lstart=', '-o', 'command='],
        capture_output=True, text=True, check=False,
    )
    parts = result.stdout.strip().split(None, 5)
    if result.returncode or len(parts) != 6:
        return False, ''
    command = parts[5]
    expected = manifest.get('process_identity')
    if not isinstance(expected, dict):
        return False, command  # Substring markers cannot authorize a signal.
    try:
        argv = shlex.split(command)
    except ValueError:
        return False, command
    identity = {'pid': manifest['pid'], 'started_at': ' '.join(parts[:5]),
                'command': command, 'argv': argv}
    return identity == expected, command


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--window-id', required=True)
    args = parser.parse_args()
    root = Path('artifacts/native-session-002')
    path = root / 'active-monitor.json'
    report = {'window_id': args.window_id, 'guardian_pid': os.getpid(), 'signal_sent': False}
    bound_stop = None
    print(json.dumps({'guardian_pid': os.getpid(), 'window_id': args.window_id}), flush=True)
    while True:
        try:
            manifest = json.loads(path.read_text())
        except (OSError, ValueError):
            # A monitor may be publishing the small manifest concurrently.
            time.sleep(.1)
            continue
        if manifest.get('window_id') != args.window_id:
            report['outcome'] = 'superseded_window'
            break
        stop = datetime.datetime.fromisoformat(manifest['monitor_stop_after_utc'])
        if stop.tzinfo is None:
            raise RuntimeError('Window cutoff must include timezone')
        if bound_stop is None:
            bound_stop = stop
            report['bound_monitor_stop_after_utc'] = stop.isoformat()
        elif stop != bound_stop:
            # A recovery can replace the trainer identity, never extend this
            # guardian's original deadline even if the manifest is changed.
            report['cutoff_change_observed'] = stop.isoformat()
            bound_stop = min(bound_stop, stop)
        remaining = (bound_stop - datetime.datetime.now(datetime.timezone.utc)).total_seconds()
        if remaining > 0:
            time.sleep(min(5, remaining))
            continue
        valid, command = matches(manifest)
        report.update(checked_pid=manifest['pid'], command_matches=valid,
                      checked_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
        if valid:
            try:
                # Re-read identity immediately before signalling to narrow the
                # PID reuse race; start time and complete argv must both match.
                if matches(manifest)[0]:
                    os.kill(manifest['pid'], signal.SIGTERM)
                    report['signal_sent'] = True
            except ProcessLookupError:
                pass
            for _ in range(30):
                if not matches(manifest)[0]:
                    break
                time.sleep(1)
            report['process_still_matches'] = matches(manifest)[0]
        else:
            report['process_still_matches'] = False
        report['outcome'] = 'deadline_checked'
        break
    (root / ('deadline-' + args.window_id + '.json')).write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
