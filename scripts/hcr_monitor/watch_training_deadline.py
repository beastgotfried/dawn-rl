"""Request orderly stop for the verified training PID at one fixed window end."""
from pathlib import Path
import argparse
import datetime
import json
import os
import signal
import shlex
import subprocess
import tempfile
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


class GuardianInterrupted(BaseException):
    def __init__(self, signum):
        self.signum = signum


def _interrupt(signum, _frame):
    raise GuardianInterrupted(signum)


def _write_report(path, report):
    """Publish a complete report and persist its replacement directory entry."""
    fd, temporary = tempfile.mkstemp(prefix='.' + path.name + '.', suffix='.tmp',
                                     dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as stream:
            json.dump(report, stream, indent=2)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass


def main(argv=None, *, root=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--window-id', required=True)
    args = parser.parse_args(argv)
    root = Path('artifacts/native-session-002') if root is None else Path(root)
    path = root / 'active-monitor.json'
    report = {'window_id': args.window_id, 'guardian_pid': os.getpid(), 'signal_sent': False,
              'started_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat()}
    bound_stop = None
    handlers = {}
    phase = 'startup'
    exit_code = 0
    try:
        for signum in (signal.SIGTERM, signal.SIGINT):
            handlers[signum] = signal.signal(signum, _interrupt)
        print(json.dumps({'guardian_pid': os.getpid(), 'window_id': args.window_id}), flush=True)
        while True:
            phase = 'read_manifest'
            try:
                manifest = json.loads(path.read_text())
            except (OSError, ValueError) as exc:
                # A monitor may be publishing the small manifest concurrently.
                # Once bound, a deadline cannot silently disappear behind an
                # unreadable replacement. An old identity is not authority to
                # signal whichever trainer might have replaced it meanwhile.
                if (bound_stop is not None and
                        datetime.datetime.now(datetime.timezone.utc) >= bound_stop):
                    report.update(error_reason='manifest_unreadable_at_deadline',
                                  manifest_error_type=type(exc).__name__,
                                  deadline_check_completed=False)
                    raise RuntimeError('Manifest unreadable at bound deadline') from exc
                time.sleep(.1)
                continue
            if manifest.get('window_id') != args.window_id:
                report['outcome'] = 'superseded_window'
                break
            phase = 'bind_cutoff'
            stop = datetime.datetime.fromisoformat(manifest['monitor_stop_after_utc'])
            if stop.tzinfo is None:
                raise RuntimeError('Window cutoff must include timezone')
            if bound_stop is None:
                bound_stop = stop
                report['bound_monitor_stop_after_utc'] = stop.isoformat()
                _write_report(root / ('deadline-' + args.window_id + '.ready.json'), {
                    'window_id': args.window_id, 'guardian_pid': os.getpid(),
                    'bound_monitor_stop_after_utc': stop.isoformat(),
                    'ready_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    'state': 'deadline_bound',
                })
            elif stop != bound_stop:
                # A recovery can replace the trainer identity, never extend this
                # guardian's original deadline even if the manifest is changed.
                report['cutoff_change_observed'] = stop.isoformat()
                bound_stop = min(bound_stop, stop)
            remaining = (bound_stop - datetime.datetime.now(datetime.timezone.utc)).total_seconds()
            if remaining > 0:
                phase = 'wait_deadline'
                time.sleep(min(5, remaining))
                continue
            phase = 'verify_trainer'
            valid, command = matches(manifest)
            report.update(checked_pid=manifest['pid'], command_matches=valid,
                          checked_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
            if valid:
                phase = 'signal_trainer'
                try:
                    # Re-read identity immediately before signalling to narrow the
                    # PID reuse race; start time and complete argv must both match.
                    if matches(manifest)[0]:
                        report['signal_attempted'] = True
                        os.kill(manifest['pid'], signal.SIGTERM)
                        report['signal_sent'] = True
                except ProcessLookupError:
                    pass
                phase = 'wait_trainer_exit'
                for _ in range(30):
                    if not matches(manifest)[0]:
                        break
                    time.sleep(1)
                report['process_still_matches'] = matches(manifest)[0]
            else:
                report['process_still_matches'] = False
            report['outcome'] = 'deadline_checked'
            break
    except GuardianInterrupted as exc:
        report.update(outcome='guardian_interrupted', interrupted_phase=phase,
                      interruption_signal=signal.Signals(exc.signum).name,
                      interruption_signal_number=exc.signum)
        if report.get('signal_attempted') and not report['signal_sent']:
            # An interrupt can land between kill() and recording its return.
            report['signal_sent'] = None
            report['signal_delivery_unconfirmed'] = True
        exit_code = 128 + exc.signum
    except Exception as exc:
        # Record the type and phase, not arbitrary exception text that could
        # contain operational data from a malformed manifest or subprocess.
        report.update(outcome='guardian_error', error_phase=phase,
                      error_type=type(exc).__name__)
        exit_code = 1
    finally:
        # A second orderly-stop signal must not interrupt atomic publication.
        # SIGKILL, host shutdown and storage failure remain outside this promise.
        for signum in handlers:
            signal.signal(signum, signal.SIG_IGN)
        report['finished_at_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        try:
            _write_report(root / ('deadline-' + args.window_id + '.json'), report)
        except Exception as exc:
            report['report_write_error_type'] = type(exc).__name__
            exit_code = exit_code or 1
        finally:
            for signum, previous in handlers.items():
                signal.signal(signum, previous)
        print(json.dumps(report), flush=True)
    return exit_code


if __name__ == '__main__':
    raise SystemExit(main())
