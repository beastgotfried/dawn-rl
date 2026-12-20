"""Host console tests do not start an emulator or send input."""
from subprocess import CompletedProcess, TimeoutExpired
from types import SimpleNamespace

import pytest

from scripts import launch_host_emulator as launcher


@pytest.mark.parametrize('landscape', [False, True])
def test_launcher_changes_sensor_only_after_requested_device_boot(monkeypatch, tmp_path, landscape):
    monkeypatch.setattr(launcher, 'EMULATOR_BIN', tmp_path / 'emulator')
    launcher.EMULATOR_BIN.touch()
    discovery = iter([None, {'pid': 321, 'grpc_token': 'fixture', 'grpc_port': 8558}])
    monkeypatch.setattr(launcher, '_find_grpc_info', lambda port: next(discovery))
    monkeypatch.setattr(launcher.subprocess, 'Popen',
                        lambda *a, **k: SimpleNamespace(pid=321, poll=lambda: None))
    events = []
    def boot(argv, **kwargs):
        events.append(argv)
        return CompletedProcess(argv, 0, stdout='1')
    monkeypatch.setattr(launcher.subprocess, 'run', boot)
    monkeypatch.setattr(launcher, 'set_landscape', lambda avd, port: events.append((avd, port)))
    args = ['--avd', 'test-avd', '--port', '5558', '--grpc-port', '8558',
            '--auth-out', str(tmp_path / 'auth'), '--log-out', str(tmp_path / 'log')]
    assert launcher.main(args + (['--landscape'] if landscape else [])) == 0
    assert events[0] == ['adb', '-s', 'emulator-5558', 'shell', 'getprop', 'sys.boot_completed']
    assert events[1:] == ([('test-avd', 5558)] if landscape else [])


def test_landscape_sets_and_checks_only_the_selected_avd(monkeypatch):
    calls = []
    replies = iter(['hcr1\r\nOK\r\n', 'OK\r\n', 'acceleration = 9.77631:0:0.812349\r\nOK\r\n'])

    def run(argv, **kwargs):
        calls.append(argv)
        assert 0 < kwargs['timeout'] <= 5
        return CompletedProcess(argv, 0, stdout=next(replies))

    monkeypatch.setattr(launcher.subprocess, 'run', run)
    launcher.set_landscape('hcr1', 5554)
    assert all(cmd[:4] == ['adb', '-s', 'emulator-5554', 'emu'] for cmd in calls)
    assert [cmd[4:] for cmd in calls] == [
        ['avd', 'name'], ['sensor', 'set', 'acceleration', '9.77631:0:0.812349'],
        ['sensor', 'get', 'acceleration'],
    ]


@pytest.mark.parametrize('reply', ['other\nOK', 'KO: disconnected', '', None])
def test_landscape_rejects_wrong_or_unavailable_device_before_set(monkeypatch, reply):
    def run(argv, **kwargs):
        assert argv[4:] == ['avd', 'name']
        if reply is None:
            raise TimeoutExpired(argv, 5)
        return CompletedProcess(argv, 0, stdout=reply)

    monkeypatch.setattr(launcher.subprocess, 'run', run)
    with pytest.raises(RuntimeError, match='landscape'):
        launcher.set_landscape('hcr1', 5554)


@pytest.mark.parametrize('reply', ['acceleration = 0:9.77631:0.812349\nOK', 'acceleration = nan:0:0\nOK',
                                    'acceleration = -9.77631:0:0.812349\nOK', 'OK'])
def test_landscape_rejects_unconfirmed_orientation(monkeypatch, reply):
    replies = iter(['hcr1\nOK', 'OK', reply])
    monkeypatch.setattr(launcher.subprocess, 'run',
                        lambda argv, **kw: CompletedProcess(argv, 0, stdout=next(replies)))
    with pytest.raises(RuntimeError, match='landscape'):
        launcher.set_landscape('hcr1', 5554)
