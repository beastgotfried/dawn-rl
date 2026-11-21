import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from dawn_rl.live_cli import check_configuration, main, read_configuration, validate_measurements
from dawn_rl.realtime import TimingConfig


def configuration(tmp_path, **changes):
    value = json.loads(Path("configs/hcr-live.json").read_text())
    # Keep legacy test fixtures stable when the deployed profile changes.
    value["timing"]["capture_hz"] = 30.0
    value["timing"].pop("history_hz", None)
    value["race_calibration"] = str(tmp_path / "missing-calibration.json")
    for key, item in changes.items():
        value[key] = item
    path = tmp_path / "config.json"
    path.write_text(json.dumps(value))
    return path, value


def test_check_never_connects_or_initializes_training(tmp_path, monkeypatch, capsys):
    from dawn_rl import emulator_stream
    monkeypatch.setattr(emulator_stream, "EmulatorStreamTransport",
                        lambda *_: pytest.fail("configuration check must not contact a device"))
    path, _ = configuration(tmp_path)
    assert main(["check", "--config", str(path)]) == 2
    report = json.loads(capsys.readouterr().out)
    assert report["device_contacted"] is False
    assert report["training_started"] is False
    assert report["missing_digits"] == list("0123456789")


def test_train_refuses_missing_real_calibration_before_any_device_contact(tmp_path, monkeypatch, capsys):
    from dawn_rl import emulator_stream
    monkeypatch.setattr(emulator_stream, "EmulatorStreamTransport",
                        lambda *_: pytest.fail("incomplete calibration must block launch"))
    path, _ = configuration(tmp_path)
    assert main(["train", "--config", str(path)]) == 2
    assert "race calibration file is missing" in json.loads(capsys.readouterr().out)["blockers"]


def test_live_config_rejects_silent_rate_downgrade(tmp_path):
    path, value = configuration(tmp_path)
    value["timing"]["control_hz"] = 2
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="20 Hz"):
        read_configuration(path)


@pytest.mark.parametrize("capture,history", [(30, None), (60, 30)])
def test_explicit_profiles_report_distinct_capture_history_and_action_targets(tmp_path, capture, history):
    path, value = configuration(tmp_path)
    value["timing"].update(capture_hz=capture, history_hz=history)
    path.write_text(json.dumps(value))
    loaded = read_configuration(path)
    report = check_configuration(loaded)
    assert report["capture_hz_target"] == capture
    assert report["history_hz_target"] == 30
    assert report["control_hz_target"] == 20
    assert report["device_contacted"] is False


@pytest.mark.parametrize("capture,history,control", [
    (60, None, 20), (30, 30, 20), (60, 20, 20), (45, 30, 20), (60, 30, 30),
])
def test_other_rate_combinations_are_not_silently_treated_as_supported_profiles(tmp_path, capture, history, control):
    path, value = configuration(tmp_path)
    value["timing"].update(capture_hz=capture, history_hz=history, control_hz=control)
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="20 Hz control"):
        read_configuration(path)


def test_live_config_rejects_inconsistent_crop_geometry(tmp_path):
    path, value = configuration(tmp_path)
    value["transport"]["width"] = 2400
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="geometry"):
        read_configuration(path)


def test_config_does_not_persist_authorization_secrets(tmp_path):
    path, value = configuration(tmp_path)
    value["transport"]["authorization"] = "test secret"
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="credentials"):
        read_configuration(path)


def test_measurements_need_rates_age_and_enough_valid_transitions():
    good = {"observed_source_hz": 29.9, "scheduled_action_hz": 19.9,
            "source_age_at_schedule_p95_ms": 45, "action_interval_p95_ms": 52,
            "transitions": 200}
    assert validate_measurements(good) == []
    for key, bad in [("observed_source_hz", 2), ("scheduled_action_hz", 15),
                     ("source_age_at_schedule_p95_ms", 100), ("action_interval_p95_ms", 80),
                     ("transitions", 5), ("observed_source_hz", float("nan")),
                     ("scheduled_action_hz", 200), ("observed_source_hz", 60)]:
        assert validate_measurements({**good, key: bad})
    assert len(validate_measurements({})) == 5


def test_fresh_head_measurements_require_sixty_hz_without_relaxing_control_or_age_limits():
    timing = TimingConfig(capture_hz=60, history_hz=30, control_hz=20)
    good = {"observed_source_hz": 59.8, "scheduled_action_hz": 19.9,
            "source_age_at_schedule_p95_ms": 28, "action_interval_p95_ms": 52,
            "transitions": 200}
    assert validate_measurements(good, timing=timing) == []
    assert validate_measurements(good)  # The default still represents the legacy profile.
    for key, bad in [("observed_source_hz", 30), ("observed_source_hz", 53.9),
                     ("observed_source_hz", 66.1), ("scheduled_action_hz", 15),
                     ("scheduled_action_hz", 30), ("source_age_at_schedule_p95_ms", 100),
                     ("action_interval_p95_ms", 60)]:
        assert validate_measurements({**good, key: bad}, timing=timing)
    for capture in (54, 66):
        assert validate_measurements({**good, "observed_source_hz": capture}, timing=timing) == []


def test_check_reports_missing_protobuf_namespace_without_import_crash(tmp_path, monkeypatch):
    from dawn_rl import live_cli
    _, value = configuration(tmp_path)

    def find_spec(name):
        if name == "google.protobuf":
            raise ModuleNotFoundError("No module named 'google'")
        return object()

    monkeypatch.setattr(live_cli.importlib.util, "find_spec", find_spec)
    report = check_configuration(value)
    assert report["dependencies"]["google.protobuf"] is False
    assert not report["configuration_complete"]
    assert "install the rl and streaming extras" in report["blockers"]


def fake_cli_launch(tmp_path, monkeypatch, *, fail_start=False, fail_close=False, fresh_head=False,
                    transport_diagnostics=None):
    """Only test CLI lifecycle/reporting; absolutely no real backend is opened."""
    import torch
    from dawn_rl import emulator_stream, live_cli, live_env, live_training, ppo, race_vision

    path, payload = configuration(tmp_path)
    if fresh_head:
        payload["timing"].update(capture_hz=60, history_hz=30)
        path.write_text(json.dumps(payload))
    monkeypatch.setattr(live_cli, "check_configuration", lambda _: {
        "configuration_complete": True, "live_validated": False,
        "training_started": False, "scope": "synthetic_cli_test",
    })

    class FakeModel:
        config = SimpleNamespace(observation_shapes={"screen": (1, 1, 1), "fuel": (1, 1, 1), "rpm": (1, 1, 1)})
        sampled_warmups = 0

        def __call__(self, _):
            return None

        def get_action_and_value(self, _, *, deterministic):
            assert deterministic is False
            self.sampled_warmups += 1

    trainer = SimpleNamespace(model=FakeModel(), device="cpu", optimizer_steps=7,
                              policy_version=3, rollouts_processed=3, transitions_processed=24)
    monkeypatch.setattr(ppo, "PPOTrainer", SimpleNamespace(load_checkpoint=lambda *a, **kw: trainer))
    monkeypatch.setattr(torch, "set_num_threads", lambda _: None)
    monkeypatch.setattr(torch, "manual_seed", lambda _: None)
    handlers = {live_cli.signal.SIGINT: object(), live_cli.signal.SIGTERM: object()}
    initial_handlers = dict(handlers)

    def signal_setter(name, handler):
        previous, handlers[name] = handlers[name], handler
        return previous

    monkeypatch.setattr(live_cli.signal, "signal", signal_setter)

    class FakeTransport:
        def __init__(self, _):
            assert trainer.model.sampled_warmups == 10
            if fail_start:
                raise ConnectionError("synthetic backend startup failure")

        def close(self):
            return None

        def diagnostics(self):
            if isinstance(transport_diagnostics, Exception):
                raise transport_diagnostics
            return transport_diagnostics or {"failure_code": None, "bridge_alive": True}

    monkeypatch.setattr(emulator_stream, "EmulatorStreamTransport", FakeTransport)
    monkeypatch.setattr(race_vision.RaceCalibration, "load", lambda _: object())
    monkeypatch.setattr(race_vision, "RaceVision", lambda _: object())

    class FakeEnv:
        def __init__(self, *a, **kw):
            pass

        def metrics(self):
            return {"observed_source_hz": 60 if fresh_head else 30, "scheduled_action_hz": 20,
                    "source_age_at_schedule_p95_ms": 40, "action_interval_p95_ms": 50}

        def close(self):
            if fail_close:
                raise RuntimeError("synthetic cleanup failure")

    monkeypatch.setattr(live_env, "LiveRaceEnv", FakeEnv)
    monkeypatch.setattr(live_training, "collect_rollout", lambda *a, **kw: SimpleNamespace(
        batch=SimpleNamespace(size=200), metrics={"termination_reason": "rollout_limit"}))
    run_dir = tmp_path / "new-run"
    arguments = ["validate", "--config", str(path), "--resume", str(tmp_path / "existing.pt"),
                 "--run-dir", str(run_dir)]
    return arguments, run_dir, handlers, initial_handlers


def test_cli_passes_fresh_head_profile_to_live_measurement_gate(tmp_path, monkeypatch, capsys):
    args, directory, handlers, original = fake_cli_launch(tmp_path, monkeypatch, fresh_head=True)
    assert main(args) == 0
    validation = json.loads((directory / "validation.json").read_text())
    assert validation["passed"]
    assert validation["measurements"]["observed_source_hz"] == 60
    assert validation["optimizer_updates"] == 0
    assert handlers == original


def test_failed_resumed_launch_does_not_claim_new_optimizer_steps(tmp_path, monkeypatch, capsys):
    args, directory, handlers, original = fake_cli_launch(tmp_path, monkeypatch, fail_start=True)
    assert main(args) == 1
    report = json.loads((directory / "launch-error.json").read_text())
    assert report["training_started"] is False
    assert handlers == original


def test_validate_cleanup_failure_is_reported_and_handlers_restored(tmp_path, monkeypatch, capsys):
    args, directory, handlers, original = fake_cli_launch(tmp_path, monkeypatch, fail_close=True)
    assert main(args) == 1
    report = json.loads((directory / "launch-error.json").read_text())
    assert report["status"] == "failed"
    assert handlers == original


def test_configuration_write_failure_restores_signal_handlers(tmp_path, monkeypatch, capsys):
    args, directory, handlers, original = fake_cli_launch(tmp_path, monkeypatch)
    write_text = Path.write_text

    def failing_write(path, *a, **kw):
        if path.name == "configuration.json":
            raise OSError("synthetic full filesystem")
        return write_text(path, *a, **kw)

    monkeypatch.setattr(Path, "write_text", failing_write)
    assert main(args) == 1
    assert handlers == original


def test_explicit_integration_credentials_are_passed_but_not_persisted(tmp_path, monkeypatch, capsys):
    from dawn_rl import emulator_stream
    args, directory, _, _ = fake_cli_launch(tmp_path, monkeypatch)
    received = []

    class Transport:
        def __init__(self, config):
            received.append(config)
        def close(self):
            pass

    monkeypatch.setattr(emulator_stream, "EmulatorStreamTransport", Transport)
    token = tmp_path / "session-auth"
    token.write_text("Bearer ephemeral-test-value\n")
    ca = tmp_path / "ca.pem"
    ca.write_bytes(b"test-ca-bytes")
    assert main([*args, "--authorization-file", str(token), "--tls-ca-file", str(ca)]) == 0
    assert received[0].authorization == "Bearer ephemeral-test-value"
    assert received[0].tls_root_certificates == b"test-ca-bytes"
    assert "ephemeral-test-value" not in capsys.readouterr().out
    for path in directory.glob("*.json"):
        assert "ephemeral-test-value" not in path.read_text()


def test_menu_command_wraps_only_the_native_transport(tmp_path, monkeypatch):
    from dawn_rl import live_env
    from dawn_rl.menu_controls import BoundDeviceMenus
    args, _, _, _ = fake_cli_launch(tmp_path, monkeypatch)
    executable = tmp_path / "bound-device"
    executable.write_text("#!/bin/sh\nexit 0\n")
    executable.chmod(0o700)
    original = live_env.LiveRaceEnv
    observed = []

    def environment(transport, *a, **kw):
        observed.append(transport)
        return original(transport, *a, **kw)

    monkeypatch.setattr(live_env, "LiveRaceEnv", environment)
    assert main([*args, "--menu-command", str(executable)]) == 0
    assert isinstance(observed[0], BoundDeviceMenus)
    assert observed[0].command == str(executable)


@pytest.mark.parametrize("known", [True, False])
def test_live_failure_reports_safe_project_diagnostics(tmp_path, monkeypatch, capsys, known):
    from dawn_rl import live_training
    from dawn_rl.live_env import LiveEnvironmentError
    args, directory, _, _ = fake_cli_launch(tmp_path, monkeypatch)

    def fail(*a, **kw):
        if known:
            raise LiveEnvironmentError("source image is stale: age=51.0ms, limit=50.0ms")
        raise ConnectionError("private-session-token-do-not-log")

    monkeypatch.setattr(live_training, "collect_rollout", fail)
    assert main(args) == 1
    report = json.loads((directory / "launch-error.json").read_text())
    assert ("diagnostic" in report) is known
    assert report["measurements"]["observed_source_hz"] == 30
    assert "private-session-token" not in capsys.readouterr().out
    assert "private-session-token" not in json.dumps(report)


@pytest.mark.parametrize("known_code", [True, False])
def test_cli_preserves_safe_transport_evidence_through_cleanup_failure(tmp_path, monkeypatch, capsys, known_code):
    from dawn_rl import live_training
    args, directory, handlers, original = fake_cli_launch(
        tmp_path, monkeypatch, fail_close=True,
        transport_diagnostics={
            "failure_code": "frame_stream_failed" if known_code else "private-session-token",
            "closed": False, "bridge_alive": False, "guardian_alive": True,
            "stop_requested": "private-session-token", "authorization": "private-session-token",
        })

    def fail(*a, **kw):
        raise RuntimeError("private-session-token")

    monkeypatch.setattr(live_training, "collect_rollout", fail)
    assert main(args) == 1
    report = json.loads((directory / "launch-error.json").read_text())
    expected = {"failure_code": "frame_stream_failed" if known_code else "unknown_transport_failure",
                "closed": False, "bridge_alive": False, "guardian_alive": True}
    assert report["transport_diagnostics"] == report["cleanup_transport_diagnostics"] == expected
    assert report["error_type"] == report["cleanup_error_type"] == "RuntimeError"
    assert report["environment_closed"] is False
    assert "diagnostic" not in report
    assert "private-session-token" not in json.dumps(report)
    assert "private-session-token" not in capsys.readouterr().out
    assert handlers == original


def test_diagnostics_failure_does_not_mask_original_error_or_leak_details(tmp_path, monkeypatch, capsys):
    from dawn_rl import live_training
    args, directory, _, _ = fake_cli_launch(
        tmp_path, monkeypatch, transport_diagnostics=RuntimeError("private-session-token"))
    monkeypatch.setattr(live_training, "collect_rollout",
                        lambda *a, **kw: (_ for _ in ()).throw(ConnectionError("private-session-token")))
    assert main(args) == 1
    report = json.loads((directory / "launch-error.json").read_text())
    assert report["error_type"] == "ConnectionError"
    assert report["transport_diagnostics"] == {"diagnostics_unavailable": True}
    assert report["cleanup_transport_diagnostics"] == {"diagnostics_unavailable": True}
    assert "private-session-token" not in json.dumps(report)
    assert "private-session-token" not in capsys.readouterr().out
