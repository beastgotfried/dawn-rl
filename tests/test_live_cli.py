import json
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from dawn_rl.live_cli import (_configure_resumed_ppo, check_configuration, main,
                             read_configuration, validate_measurements)
from dawn_rl.realtime import TimingConfig


@pytest.mark.parametrize("change", [
    {"target_steps": True}, {"target_steps": 0}, {"target_steps": 16385},
    {"max_episodes": 0}, {"max_seconds": float("nan")},
    {"max_seconds": True}, {"max_observation_bytes": 2**33}, {"unknown": 1},
])
def test_batch_config_rejects_unbounded_or_ambiguous_values(tmp_path, change):
    batch = dict(target_steps=2048, max_episodes=16, max_seconds=600.,
                 max_observation_bytes=512*1024**2)
    path, _ = configuration(tmp_path, training_batch={**batch, **change})
    with pytest.raises(ValueError, match="training_batch"):
        read_configuration(path)


def test_batch_cli_passes_explicit_limits_and_defaults_to_no_retry(tmp_path, monkeypatch):
    from dawn_rl import live_training, network_telemetry
    args, directory, handlers, original = fake_cli_launch(tmp_path, monkeypatch)
    args[0] = "train"
    path = Path(args[args.index("--config")+1])
    value = json.loads(path.read_text())
    value["training_batch"] = dict(target_steps=2048, max_episodes=16,
                                    max_seconds=600., max_observation_bytes=512*1024**2)
    path.write_text(json.dumps(value))
    monkeypatch.setattr(network_telemetry, "NetworkRecorder", lambda *a, **k: object())
    calls = []

    def run(*a, **kw):
        calls.append(kw)
        return {"status": "completed"}

    monkeypatch.setattr(live_training, "run_training", run)
    assert main(args) == 0
    assert len(calls) == 1
    assert {k: v for k, v in asdict(calls[0]["batch_config"]).items() if v is not None} == value["training_batch"]
    assert calls[0]["collector_config"].max_steps == 2048
    assert calls[0]["limits"].max_collection_retries == 0
    assert handlers == original


def test_explicit_step_size_migration_preserves_moments_weights_and_counters(tmp_path):
    import copy
    import torch
    from dawn_rl.hud_policy import HudImpalaActorCritic, HudPolicyConfig
    from dawn_rl.ppo import PPOTrainer

    trainer = PPOTrainer(HudImpalaActorCritic(HudPolicyConfig(
        image_height=16, image_width=32, depths=(4, 8, 8), embedding_dim=32,
        hidden_dim=16, hud_embedding_dim=8, fuel_height=8, fuel_width=32,
        rpm_height=16, rpm_width=16)))
    for parameter in trainer.model.parameters():
        parameter.grad = torch.full_like(parameter, .001)
    trainer.optimizer.step()
    trainer.optimizer.zero_grad(set_to_none=True)
    trainer.policy_version = trainer.optimizer_steps = trainer.rollouts_processed = 1
    trainer.transitions_processed = 4
    requested = replace(trainer.config, learning_rate=trainer.config.learning_rate/2)
    before_weights = copy.deepcopy(trainer.model.state_dict())
    before_state = copy.deepcopy(trainer.optimizer.state_dict()["state"])
    before_rng = trainer.shuffle_generator.get_state().clone()
    with pytest.raises(ValueError, match="learning_rate"):
        _configure_resumed_ppo(trainer, requested)
    provenance = _configure_resumed_ppo(trainer, requested, override_learning_rate=True)
    assert provenance["learning_rate_override"]["effective"] == requested.learning_rate
    assert provenance["discount_overrides"] == {}
    assert all(torch.equal(value, before_weights[key]) for key, value in trainer.model.state_dict().items())
    for parameter, values in trainer.optimizer.state_dict()["state"].items():
        assert all(torch.equal(value, before_state[parameter][name]) for name, value in values.items())
    assert torch.equal(trainer.shuffle_generator.get_state(), before_rng)
    checkpoint = trainer.save_checkpoint(tmp_path/"migrated.pt")
    restored = PPOTrainer.load_checkpoint(checkpoint)
    assert restored.config == requested
    assert restored.optimizer.param_groups[0]["lr"] == requested.learning_rate
    assert (restored.policy_version, restored.optimizer_steps,
            restored.rollouts_processed, restored.transitions_processed) == (1, 1, 1, 4)


def test_learning_rate_migration_rejects_inconsistent_optimizer_without_partial_change():
    from dawn_rl.ppo import PPOConfig
    config = PPOConfig()
    trainer = SimpleNamespace(config=config, optimizer=SimpleNamespace(param_groups=[{"lr": .4}]))
    with pytest.raises(ValueError, match="saved optimizer"):
        _configure_resumed_ppo(trainer, replace(config, learning_rate=.0001), override_learning_rate=True)
    assert trainer.config == config and trainer.optimizer.param_groups[0]["lr"] == .4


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


def test_incompatible_driving_rewards_fail_before_startup(tmp_path):
    path, _ = configuration(tmp_path, reward={'version': 2}, visual_reward={})
    with pytest.raises(ValueError, match='versions must agree'):
        read_configuration(path)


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


@pytest.mark.parametrize("capture,history,control", [(30, None, 20), (60, 30, 20), (60, 30, 10)])
def test_explicit_profiles_report_distinct_capture_history_and_action_targets(tmp_path, capture, history, control):
    path, value = configuration(tmp_path)
    value["timing"].update(capture_hz=capture, history_hz=history, control_hz=control)
    if control == 10:
        value["timing"]["max_action_age_seconds"] = value["transport"]["max_action_age_seconds"] = 0.2
    path.write_text(json.dumps(value))
    loaded = read_configuration(path)
    report = check_configuration(loaded)
    assert report["capture_hz_target"] == capture
    assert report["history_hz_target"] == 30
    assert report["control_hz_target"] == control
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


def test_ten_hz_profile_rejects_the_old_short_action_lease(tmp_path):
    path, value = configuration(tmp_path)
    value["timing"].update(capture_hz=60, history_hz=30, control_hz=10)
    value["timing"]["max_action_age_seconds"] = value["transport"]["max_action_age_seconds"] = 0.1
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="one control period plus maximum input-frame age"):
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


def test_ten_hz_gate_scales_action_interval_but_keeps_source_freshness_bound():
    timing = TimingConfig(capture_hz=60, history_hz=30, control_hz=10, max_action_age_seconds=0.2)
    good = {"observed_source_hz": 59.8, "scheduled_action_hz": 9.95,
            "source_age_at_schedule_p95_ms": 28, "action_interval_p95_ms": 103,
            "transitions": 200}
    assert validate_measurements(good, timing=timing) == []
    for key, bad in [("scheduled_action_hz", 8.9), ("scheduled_action_hz", 11.1),
                     ("scheduled_action_hz", 20), ("action_interval_p95_ms", 120),
                     ("source_age_at_schedule_p95_ms", 100)]:
        assert validate_measurements({**good, key: bad}, timing=timing)
    assert validate_measurements({**good, "action_interval_p95_ms": 119.9}, timing=timing) == []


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
                    transport_diagnostics=None, control_hz=20, environment_diagnostics=None):
    """Only test CLI lifecycle/reporting; absolutely no real backend is opened."""
    import torch
    from dawn_rl import emulator_stream, live_cli, live_env, live_training, ppo, race_vision

    path, payload = configuration(tmp_path)
    if fresh_head:
        payload["timing"].update(capture_hz=60, history_hz=30, control_hz=control_hz)
        if control_hz == 10:
            payload["timing"]["max_action_age_seconds"] = payload["transport"]["max_action_age_seconds"] = 0.2
        path.write_text(json.dumps(payload))
    monkeypatch.setattr(live_cli, "check_configuration", lambda _: {
        "configuration_complete": True, "live_validated": False,
        "training_started": False, "scope": "synthetic_cli_test",
    })

    class FakeModel(torch.nn.Module):
        config = SimpleNamespace(observation_shapes={"screen": (1, 1, 1), "fuel": (1, 1, 1), "rpm": (1, 1, 1)})
        sampled_warmups = 0

        def forward(self, _):
            return None

        def get_action_and_value(self, _, *, deterministic):
            assert deterministic is False
            self.sampled_warmups += 1

    trainer = SimpleNamespace(model=FakeModel(), device="cpu", optimizer_steps=7,
                              policy_version=3, rollouts_processed=3, transitions_processed=24,
                              config=ppo.PPOConfig(**payload["ppo"]))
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
            return {"observed_source_hz": 60 if fresh_head else 30, "scheduled_action_hz": control_hz,
                    "source_age_at_schedule_p95_ms": 40, "action_interval_p95_ms": 1000 / control_hz}

        def diagnostics(self):
            if isinstance(environment_diagnostics, Exception):
                raise environment_diagnostics
            return environment_diagnostics or {"failure_latched": False}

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


@pytest.mark.parametrize("override", [False, True])
def test_resume_discount_migration_is_explicit_and_recorded_before_device_start(tmp_path, monkeypatch, capsys, override):
    args, directory, _, _ = fake_cli_launch(tmp_path, monkeypatch, fresh_head=True, control_hz=10)
    path = Path(args[args.index("--config") + 1])
    payload = json.loads(path.read_text())
    previous = dict(payload["ppo"])
    payload["ppo"].update(gamma=0.9801, gae_lambda=0.9025)
    path.write_text(json.dumps(payload))
    if not override:
        with pytest.raises(SystemExit) as failed:
            main(args)
        assert failed.value.code == 2
        assert "--override-discounts" in capsys.readouterr().err
        assert not directory.exists()
        return
    assert main([*args, "--override-discounts"]) == 0
    provenance = json.loads((directory / "readiness.json").read_text())["learner_configuration"]
    assert provenance["checkpoint_ppo"] == previous
    assert provenance["effective_ppo"] == payload["ppo"]
    assert provenance["discount_override_requested"] is True
    assert provenance["discount_overrides"] == {
        "gamma": {"previous": 0.99, "effective": 0.9801},
        "gae_lambda": {"previous": 0.95, "effective": 0.9025},
    }
    validation = json.loads((directory / "validation.json").read_text())
    assert validation["passed"] and validation["measurements"]["scheduled_action_hz"] == 10
    assert validation["optimizer_updates"] == 0


@pytest.mark.parametrize("field,value", [("learning_rate", 1e-4), ("entropy_coef", 0.02), ("epochs", 2)])
@pytest.mark.parametrize("override", [False, True])
def test_resume_never_silently_overrides_other_ppo_settings(field, value, override):
    from dawn_rl.ppo import PPOConfig
    original = PPOConfig()
    trainer = SimpleNamespace(config=original)
    requested = replace(original, gamma=0.9801, gae_lambda=0.9025, **{field: value})
    with pytest.raises(ValueError, match=field):
        _configure_resumed_ppo(trainer, requested, override_discounts=override)
    assert trainer.config is original


def test_discount_override_requires_a_resumed_learner(tmp_path, monkeypatch, capsys):
    args, directory, _, _ = fake_cli_launch(tmp_path, monkeypatch)
    args[args.index("--resume")] = "--checkpoint"
    with pytest.raises(SystemExit) as failed:
        main([*args, "--override-discounts"])
    assert failed.value.code == 2
    assert "requires --resume" in capsys.readouterr().err
    assert not directory.exists()


def test_discount_migration_preserves_loaded_weights_optimizer_counters_and_rng(tmp_path):
    import copy
    import torch
    from dawn_rl.hud_policy import HudImpalaActorCritic, HudPolicyConfig
    from dawn_rl.ppo import PPOTrainer

    original = PPOTrainer(HudImpalaActorCritic(HudPolicyConfig(
        image_height=16, image_width=32, depths=(4, 8, 8), embedding_dim=32,
        hidden_dim=16, hud_embedding_dim=8, fuel_height=8, fuel_width=32,
        rpm_height=16, rpm_width=16)))
    # Populate real Adam moments in this synthetic checkpoint, without any device.
    for parameter in original.model.parameters():
        parameter.grad = torch.full_like(parameter, 0.001)
    original.optimizer.step()
    original.optimizer.zero_grad(set_to_none=True)
    original.policy_version = original.optimizer_steps = original.rollouts_processed = 1
    original.transitions_processed = 4
    original.save_checkpoint(tmp_path / "old.pt")
    resumed = PPOTrainer.load_checkpoint(tmp_path / "old.pt")
    model, optimizer = resumed.model, resumed.optimizer
    weights = copy.deepcopy(model.state_dict())
    optimizer_state = copy.deepcopy(optimizer.state_dict())
    shuffle_state, torch_state = resumed.shuffle_generator.get_state(), torch.get_rng_state()
    requested = replace(resumed.config, gamma=0.99 ** 2, gae_lambda=0.95 ** 2)
    provenance = _configure_resumed_ppo(resumed, requested, override_discounts=True)
    assert resumed.model is model and resumed.optimizer is optimizer
    assert resumed.policy_version == resumed.optimizer_steps == resumed.rollouts_processed == 1
    assert resumed.transitions_processed == 4
    assert torch.equal(resumed.shuffle_generator.get_state(), shuffle_state)
    assert torch.equal(torch.get_rng_state(), torch_state)
    assert all(torch.equal(weights[name], value) for name, value in resumed.model.state_dict().items())
    assert resumed.optimizer.state_dict()["param_groups"] == optimizer_state["param_groups"]
    for parameter, values in resumed.optimizer.state_dict()["state"].items():
        assert all(torch.equal(value, optimizer_state["state"][parameter][name]) for name, value in values.items())
    assert provenance["effective_ppo"] == requested.to_dict()
    resumed.save_checkpoint(tmp_path / "new.pt")
    future = PPOTrainer.load_checkpoint(tmp_path / "new.pt")
    matching = _configure_resumed_ppo(future, requested)
    assert matching["discount_overrides"] == {} and not matching["discount_override_requested"]
    assert future.config == requested and future.optimizer_steps == 1 and future.transitions_processed == 4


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
        replacement = kw["transport_factory"]()
        observed.append(replacement)
        replacement.close()
        return original(transport, *a, **kw)

    monkeypatch.setattr(live_env, "LiveRaceEnv", environment)
    assert main([*args, "--menu-command", str(executable)]) == 0
    assert isinstance(observed[0], BoundDeviceMenus)
    assert observed[0].command == str(executable)
    assert isinstance(observed[1], BoundDeviceMenus)
    assert observed[1] is not observed[0]
    assert observed[1].transport is not observed[0].transport
    assert observed[1].command == str(executable)


def test_cli_failure_diagnostics_follow_replaced_episode_transport(tmp_path, monkeypatch, capsys):
    from dawn_rl import live_env, live_training
    args, directory, _, _ = fake_cli_launch(tmp_path, monkeypatch)
    original = live_env.LiveRaceEnv
    replacement = SimpleNamespace(diagnostics=lambda: {
        "failure_code": "frame_stream_failed", "closed": True,
        "stream_failure": {"stage": "decode", "reason": "clock_offset_changed"}})

    def environment(transport, *a, **kw):
        env = original(transport, *a, **kw)
        env.transport = replacement
        return env

    def fail(*args, **kwargs):
        raise RuntimeError("synthetic current stream failed")

    monkeypatch.setattr(live_env, "LiveRaceEnv", environment)
    monkeypatch.setattr(live_training, "collect_rollout", fail)
    assert main(args) == 1
    report = json.loads((directory / "launch-error.json").read_text())
    for name in ("transport_diagnostics", "cleanup_transport_diagnostics"):
        assert report[name] == replacement.diagnostics()
    capsys.readouterr()


def test_cli_closes_native_transport_when_menu_wrapper_creation_fails(tmp_path, monkeypatch, capsys):
    from dawn_rl import emulator_stream
    args, _, _, _ = fake_cli_launch(tmp_path, monkeypatch)
    closed = []

    class Native:
        def __init__(self, config):
            pass
        def close(self):
            closed.append(True)

    monkeypatch.setattr(emulator_stream, "EmulatorStreamTransport", Native)
    assert main([*args, "--menu-command", str(tmp_path / "absent")]) == 1
    assert closed == [True]
    capsys.readouterr()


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


@pytest.mark.parametrize("valid", [True, False])
def test_cli_retains_only_allowlisted_prior_collection_failure(tmp_path, monkeypatch, capsys, valid):
    from dawn_rl import live_training
    from dawn_rl.live_env import LiveEnvironmentError
    args, directory, _, _ = fake_cli_launch(tmp_path, monkeypatch)
    prior = {"error_type": "LiveTimingError", "reason": "stale_before_inference"} if valid else {
        "error_type": "private-session-token", "reason": "private-session-token"}
    error = LiveEnvironmentError("could not verify stopped gameplay; optimizer must not run")
    error.collection_failure = {
        "prior_error": {**prior, "message": "private-session-token"},
        "phase": "inference" if valid else "private-session-token",
        "completed_partial_steps": 2 if valid else True,
        "termination_reason": None if valid else "private-session-token",
        "authorization": "private-session-token",
    }
    monkeypatch.setattr(live_training, "collect_rollout",
                        lambda *a, **kw: (_ for _ in ()).throw(error))
    assert main(args) == 1
    report = json.loads((directory / "launch-error.json").read_text())
    assert report["collection_failure"] == {
        "prior_error": prior if valid else {"error_type": "ExternalError", "reason": "external_error"},
        "phase": "inference" if valid else "unknown",
        "completed_partial_steps": 2 if valid else None,
        "termination_reason": None,
        "halt_confirmed": False,
    }
    assert report["error_type"] == "LiveEnvironmentError"
    assert "private-session-token" not in json.dumps(report)
    assert "private-session-token" not in capsys.readouterr().out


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


@pytest.mark.parametrize("detail,expected", [
    ({"stage": "decode", "reason": "clock_offset_changed", "clock": {
        "anchor_span_seconds": 0.000001, "receipt_span_seconds": 0.003001,
        "offset_low_change_seconds": -0.003, "offset_high_change_seconds": 0.0,
        "anchor_age_seconds": 12.003, "secret": "private-session-token"}},
     {"stage": "decode", "reason": "clock_offset_changed", "clock": {
        "anchor_span_seconds": 0.000001, "receipt_span_seconds": 0.003001,
        "offset_low_change_seconds": -0.003, "offset_high_change_seconds": 0.0,
        "anchor_age_seconds": 12.003}}),
    ({"stage": "decode", "reason": "clock_offset_changed", "secret": "private-session-token"},
     {"stage": "decode", "reason": "clock_offset_changed"}),
    ({"stage": "receive", "reason": "grpc_error", "grpc_status": "UNAVAILABLE",
      "details": "private-session-token"},
     {"stage": "receive", "reason": "grpc_error", "grpc_status": "UNAVAILABLE"}),
    ({"stage": "receive", "reason": "private-session-token", "grpc_status": "private-session-token"},
     {"stage": "receive", "reason": "unknown_exception"}),
    ({"stage": "private-session-token", "reason": "grpc_error"}, None),
])
def test_cli_resanitizes_stream_failure_and_preserves_it_through_cleanup(
        tmp_path, monkeypatch, capsys, detail, expected):
    from dawn_rl import live_training
    args, directory, _, _ = fake_cli_launch(
        tmp_path, monkeypatch, fail_close=True,
        transport_diagnostics={"failure_code": "frame_stream_failed", "stream_failure": detail})
    monkeypatch.setattr(live_training, "collect_rollout",
                        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("private-session-token")))
    assert main(args) == 1
    report = json.loads((directory / "launch-error.json").read_text())
    for name in ("transport_diagnostics", "cleanup_transport_diagnostics"):
        assert report[name].get("stream_failure") == expected
        assert ("stream_failure" in report[name]) is (expected is not None)
    assert "private-session-token" not in json.dumps(report)
    assert "private-session-token" not in capsys.readouterr().out


def test_cli_records_bounded_environment_metadata_without_pixels_or_unknown_text(tmp_path, monkeypatch, capsys):
    from dawn_rl import live_training
    raw = {"failure_latched": True, "failure_kind": "private-session-token",
           "exception": "private-session-token", "pixels": b"private-session-token",
           "current": {"state": "private-session-token", "terminal_reason": "private-session-token",
                       "distance_m": float("nan"), "valid_frames": 3, "invalidations": 0},
           "recent_frames": [{"state": "gameplay", "sequence_id": i, "captured_at": i / 60,
                              "pixels": b"private-session-token", "detail": "private-session-token"}
                             for i in range(40)]}
    args, directory, _, _ = fake_cli_launch(tmp_path, monkeypatch, environment_diagnostics=raw)
    monkeypatch.setattr(live_training, "collect_rollout",
                        lambda *a, **kw: (_ for _ in ()).throw(ConnectionError("private-session-token")))
    assert main(args) == 1
    report = json.loads((directory / "launch-error.json").read_text())
    diagnostics = report["environment_diagnostics"]
    assert diagnostics["failure_latched"] and diagnostics["failure_kind"] == "external"
    assert diagnostics["current"]["state"] == "unknown"
    assert diagnostics["current"]["terminal_reason"] == "other"
    assert diagnostics["current"]["distance_m"] is None
    assert diagnostics["current"]["valid_frames"] == 3
    assert [frame["sequence_id"] for frame in diagnostics["recent_frames"]] == list(range(8, 40))
    assert "private-session-token" not in json.dumps(report, allow_nan=False)
    assert "private-session-token" not in capsys.readouterr().out


def test_environment_diagnostics_failure_never_masks_primary_failure(tmp_path, monkeypatch, capsys):
    from dawn_rl import live_training
    args, directory, _, _ = fake_cli_launch(
        tmp_path, monkeypatch, environment_diagnostics=RuntimeError("private-session-token"))
    monkeypatch.setattr(live_training, "collect_rollout",
                        lambda *a, **kw: (_ for _ in ()).throw(ConnectionError("private-session-token")))
    assert main(args) == 1
    report = json.loads((directory / "launch-error.json").read_text())
    assert report["error_type"] == "ConnectionError"
    assert report["environment_diagnostics"] == {"diagnostics_unavailable": True}
    assert "private-session-token" not in capsys.readouterr().out


@pytest.mark.parametrize("export_fails", [False, True])
def test_failure_frame_export_follows_cleanup_and_never_masks_error(
        tmp_path, monkeypatch, capsys, export_fails):
    from dawn_rl import live_env, live_training
    args, directory, _, _ = fake_cli_launch(tmp_path, monkeypatch)
    order = []
    monkeypatch.setattr(live_env.LiveRaceEnv, "close", lambda self: order.append("closed"))

    def save_frames(self, destination):
        assert order == ["closed"]
        assert destination == directory / "failure-frames"
        order.append("exported")
        if export_fails:
            raise RuntimeError("private-session-token")
        return {"available": True, "frames": []}

    monkeypatch.setattr(live_env.LiveRaceEnv, "save_failure_frames", save_frames, raising=False)
    monkeypatch.setattr(live_training, "collect_rollout",
                        lambda *a, **kw: (_ for _ in ()).throw(ConnectionError("private-session-token")))
    assert main(args) == 1
    report = json.loads((directory / "launch-error.json").read_text())
    assert order == ["closed", "exported"]
    assert report["error_type"] == "ConnectionError"
    assert report["failure_frames"]["available"] is not export_fails
    assert "private-session-token" not in json.dumps(report)
    assert "private-session-token" not in capsys.readouterr().out
