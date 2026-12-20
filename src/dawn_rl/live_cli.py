"""Explicit continuous-stream HCR1 validation and bounded PPO training.

``check`` inspects local configuration only and never opens a device endpoint.
``validate`` collects a real bounded rollout without optimizer updates.
``train`` requires the same live rate/age checks before its first PPO update.
The legacy profile prepares 30 Hz observations for 20 Hz decisions. The
fresh-head profile prepares native 60 Hz heads with four frames spaced at
30 Hz and explicitly selects either 20 Hz or 10 Hz decisions. Model input
shapes stay unchanged. Resumed discount changes require --override-discounts;
all other configured PPO parameters must match the saved learner.
The caller must supply a supported session-owned emulator endpoint. This CLI
does not discover endpoints, read device-session credentials, launch an AVD,
or silently fall back to screenshots/longpresses.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import signal
import threading

from .emulator_stream import EmulatorStreamConfig, TRANSPORT_FAILURE_CODES, sanitize_stream_failure
from .hud_observations import HudCalibration
from .live_env import LiveEnvConfig, RaceControls, sanitize_environment_diagnostics
from .race_vision import RaceCalibration
from .realtime import TimingConfig


def read_configuration(path: Path) -> dict:
    payload = json.loads(path.read_text())
    keys = {"schema_version", "transport", "timing", "hud_calibration", "race_calibration",
            "controls", "environment", "reward", "ppo"}
    if (not isinstance(payload, dict) or not keys <= set(payload)
            or set(payload)-keys-{"visual_reward", "trajectory_evidence", "training_batch", "model"} or payload["schema_version"] != 1):
        raise ValueError("live configuration requires schema 1 and all documented fields")
    forbidden = {"authorization", "tls_root_certificates"} & set(payload["transport"])
    if forbidden:
        raise ValueError("credentials must be supplied by the owning integration, never committed in config")
    transport = EmulatorStreamConfig(**payload["transport"])
    timing = TimingConfig(**payload["timing"])
    if (timing.capture_hz, timing.history_hz, timing.control_hz) not in (
            (30, None, 20), (60, 30, 20), (60, 30, 10), (60, 15, 10), (60, 10, 10)):
        raise ValueError("this HCR1 experiment requires 20 Hz control with 30 Hz observations/default history, "
                         "or 10/20 Hz control with 60 Hz fresh heads and 10/15/30 Hz history")
    if timing.max_action_age_seconds != transport.max_action_age_seconds:
        raise ValueError("transport and actor action-age bounds must match")
    if timing.max_action_age_seconds + 1e-9 < 1.0 / timing.control_hz + timing.max_frame_age_seconds:
        raise ValueError("action-age bound must cover one control period plus maximum input-frame age")
    hud = HudCalibration(**payload["hud_calibration"])
    if (transport.width, transport.height) != (hud.screen_width, hud.screen_height):
        raise ValueError("HUD geometry must match streamed pixels")
    controls = RaceControls(**payload["controls"])
    for point in vars(controls).values():
        if point is not None and not (point[0] < transport.display_width and point[1] < transport.display_height):
            raise ValueError("menu coordinates exceed original display geometry")
    LiveEnvConfig(**payload["environment"])
    from .race_vision import ProgressReward
    ProgressReward(**payload["reward"])
    if "visual_reward" in payload:
        from .visual_reward import VisualRewardConfig
        VisualRewardConfig(**payload["visual_reward"])
    if payload['reward'].get('version', 1) != payload.get('visual_reward', {}).get('driving_reward_version', 1):
        raise ValueError('progress and visual driving reward versions must agree')
    if "trajectory_evidence" in payload:
        from .trajectory_evidence import TrajectoryEvidenceConfig
        TrajectoryEvidenceConfig(**payload["trajectory_evidence"])
    if "training_batch" in payload:
        _check_batch_configuration(payload["training_batch"])
    if "model" in payload:
        _check_model_configuration(payload["model"])
    return payload


def _check_model_configuration(value: dict) -> None:
    """Validate optional model overrides without importing Torch for check."""
    if not isinstance(value, dict) or not set(value) <= {'telemetry_dim', 'telemetry_hidden_dim', 'telemetry_window', 'course_memory'}:
        raise ValueError('model configuration permits only telemetry_dim, telemetry_hidden_dim, telemetry_window and course_memory')
    td = value.get("telemetry_dim", 0)
    hd = value.get("telemetry_hidden_dim", 64)
    if isinstance(td, bool) or not isinstance(td, int) or td < 0:
        raise ValueError("model.telemetry_dim must be a nonnegative integer")
    if isinstance(hd, bool) or not isinstance(hd, int) or hd < 1:
        raise ValueError("model.telemetry_hidden_dim must be a positive integer")
    window = value.get('telemetry_window', 1)
    if type(window) is not int or not 1 <= window <= 64:
        raise ValueError('model.telemetry_window must be an integer in [1,64]')
    if 'course_memory' in value:
        from .hill_memory import COURSE, MEMORY_DIM
        if value['course_memory'] != COURSE or td != MEMORY_DIM or window <= 1:
            raise ValueError('course memory requires matching course and telemetry window')
    elif window > 1:
        from .telemetry import SUPPORTED_TELEMETRY_DIMS
        if td not in SUPPORTED_TELEMETRY_DIMS:
            raise ValueError('model.telemetry_window requires a supported telemetry dimension')


def _check_batch_configuration(value: dict) -> None:
    """Validate the explicit collection bounds without importing Torch for check."""
    bounds = {"target_steps": 16384, "max_episodes": 256, "max_observation_bytes": 4*1024**3}
    required = {*bounds, "max_seconds"}
    optional = {"finish_active_episode_max_steps"}
    if not isinstance(value, dict) or not required <= set(value) or set(value) - required - optional:
        raise ValueError("training_batch requires explicit target_steps, max_episodes, max_seconds, max_observation_bytes")
    if "finish_active_episode_max_steps" in value and value["finish_active_episode_max_steps"] is not None:
        ceiling = value["finish_active_episode_max_steps"]
        if isinstance(ceiling, bool) or not isinstance(ceiling, int) or ceiling < value["target_steps"] or ceiling > 16384:
            raise ValueError("training_batch.finish_active_episode_max_steps must be an int in [target_steps, 16384]")
    for key, maximum in bounds.items():
        if type(value[key]) is not int or not 1 <= value[key] <= maximum:
            raise ValueError(f"training_batch {key} must be an integer in [1,{maximum}]")
    seconds = value["max_seconds"]
    if (isinstance(seconds, bool) or not isinstance(seconds, (int, float))
            or not math.isfinite(seconds) or seconds <= 0):
        raise ValueError("training_batch max_seconds must be finite and positive")


def check_configuration(payload: dict) -> dict:
    blockers = []
    timing = TimingConfig(**payload["timing"])
    # Report the effective guards alongside rate targets. These are configured
    # limits, not native validation or measured timing claims.
    environment = payload["environment"]
    selection_age = environment.get("max_visual_selection_age_seconds", 0.020)
    visual_enabled = "visual_reward" in payload
    timing_guards = {
        "capture_hz": timing.capture_hz,
        "history_hz": timing.history_hz or timing.capture_hz,
        "control_hz": timing.control_hz,
        "control_period_seconds": 1.0 / timing.control_hz,
        "max_frame_age_seconds": timing.max_frame_age_seconds,
        "max_visual_selection_age_seconds": selection_age,
        "effective_visual_selection_age_seconds": (
            min(timing.max_frame_age_seconds, selection_age) if visual_enabled else None),
        "visual_reward_enabled": visual_enabled,
        "visual_selection_age_source": ("environment.max_visual_selection_age_seconds"
                                        if "max_visual_selection_age_seconds" in environment
                                        else "legacy_default"),
        "max_action_age_seconds": timing.max_action_age_seconds,
        "max_history_gap_seconds": timing.max_history_gap_seconds,
    }
    vision_path = Path(payload["race_calibration"]).expanduser()
    calibration = None
    if not vision_path.is_file():
        blockers.append("race calibration file is missing")
    else:
        calibration = RaceCalibration.load(vision_path)
        if (calibration.width, calibration.height) != (payload["transport"]["width"], payload["transport"]["height"]):
            blockers.append("race calibration geometry differs from the stream")
        if not calibration.ready:
            blockers.append("race calibration lacks labelled glyphs or required screen states")
    if payload["controls"].get("terminal_restart") is None:
        blockers.append("terminal restart coordinates have not been calibrated")
    if payload["controls"].get("bonus_dismiss") is None:
        blockers.append("bonus popup dismissal coordinates have not been calibrated")
    if payload["controls"].get("revive_dismiss") is None:
        blockers.append("revive popup dismissal coordinates have not been calibrated")
    dependencies = {}
    for name in ("torch", "grpc", "google.protobuf"):
        try:
            dependencies[name] = importlib.util.find_spec(name) is not None
        except ModuleNotFoundError:
            dependencies[name] = False
    if not all(dependencies.values()):
        blockers.append("install the rl and streaming extras")
    return {"schema_version": 1, "scope": "local_configuration_only", "device_contacted": False,
            "configuration_complete": not blockers, "live_validated": False,
            "training_started": False, "blockers": blockers,
            "dependencies": dependencies,
            "missing_digits": list(calibration.missing_digits) if calibration else list("0123456789"),
            "missing_states": list(calibration.missing_states) if calibration else ["gameplay", "paused", "menu", "terminal", "bonus", "promotion"],
            "calibration_sha256": hashlib.sha256(vision_path.read_bytes()).hexdigest() if calibration else None,
            "capture_hz_target": timing.capture_hz,
            "history_hz_target": timing.history_hz or timing.capture_hz,
            "control_hz_target": timing.control_hz,
            "timing_guards": timing_guards,
            "training_batch": payload.get("training_batch"),
            "integration_requirement": "An explicitly configured session-owned streaming/control endpoint; no device-interface bypass is performed by check."}


def validate_measurements(metrics: dict, *, min_transitions: int = 100,
                          timing: TimingConfig | None = None) -> list[str]:
    """Check observed rates against the selected profile, defaulting to 30/20."""
    timing = timing or TimingConfig()
    if not isinstance(timing, TimingConfig):
        raise TypeError("timing must be TimingConfig")
    failures = []
    for name, target in (("observed_source_hz", timing.capture_hz), ("scheduled_action_hz", timing.control_hz)):
        minimum, maximum = target * 0.9, target * 1.1
        value = metrics.get(name)
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or not minimum <= value <= maximum):
            failures.append(f"{name} must be within {minimum}–{maximum}")
    for name, maximum in (("source_age_at_schedule_p95_ms", 100.0),
                          ("action_interval_p95_ms", 1.2 * 1000 / timing.control_hz)):
        value = metrics.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value >= maximum:
            failures.append(f"{name} exceeded or lacked the {maximum} ms bound")
    if metrics.get("transitions", 0) < min_transitions:
        failures.append(f"validation needs at least {min_transitions} consecutive valid race transitions")
    return failures


def _configure_resumed_ppo(trainer, configured, *, override_discounts: bool = False,
                           override_learning_rate: bool = False,
                           override_ppo_hparams: bool = False) -> dict:
    """Explicit, recorded PPO hyperparameter migration; preserve learned state."""
    previous, requested = asdict(trainer.config), asdict(configured)
    changed = {name for name in previous if previous[name] != requested[name]}
    if override_ppo_hparams:
        allowed = set(previous)
    else:
        allowed = {"gamma", "gae_lambda"} | ({"learning_rate"} if override_learning_rate else set())
    forbidden = changed - allowed
    if forbidden:
        raise ValueError("resumed PPO configuration differs in " + ", ".join(sorted(forbidden))
                         + "; --override-discounts permits only gamma and gae_lambda; "
                         "learning_rate requires --override-learning-rate; "
                         "other PPO fields require --override-ppo-hparams")
    discount_changes = changed & {"gamma", "gae_lambda"}
    if discount_changes and not (override_discounts or override_ppo_hparams):
        raise ValueError("resumed PPO discounts differ from configuration; use --override-discounts "
                         "to explicitly change gamma/gae_lambda while retaining learner state")
    if "learning_rate" in changed:
        # Check all required state before mutating config or optimizer groups.
        groups = trainer.optimizer.param_groups
        if len(groups) != 1 or groups[0].get("lr") != previous["learning_rate"]:
            raise ValueError("saved optimizer learning rate disagrees with learner configuration")
    previous_dict = trainer.config.to_dict()
    if changed:
        trainer.config = replace(trainer.config, **{name: requested[name] for name in changed})
        if "learning_rate" in changed:
            trainer.optimizer.param_groups[0]["lr"] = configured.learning_rate
    effective_dict = trainer.config.to_dict()
    effective = asdict(trainer.config)
    return {"resumed": True, "discount_override_requested": override_discounts or override_ppo_hparams,
            "checkpoint_ppo": previous_dict, "effective_ppo": effective_dict,
            "discount_overrides": {name: {"previous": previous[name], "effective": effective[name]}
                                   for name in sorted(discount_changes)},
            "learning_rate_override_requested": override_learning_rate or override_ppo_hparams,
            "learning_rate_override": ({"previous": previous["learning_rate"],
                                         "effective": effective["learning_rate"]}
                                        if "learning_rate" in changed else None),
            "ppo_hparams_override_requested": override_ppo_hparams,
            "ppo_hparam_overrides": {name: {"previous": previous[name], "effective": effective[name]}
                                     for name in sorted(changed)}}


def _transport_diagnostics(transport) -> dict | None:
    """Retain allowlisted evidence, never arbitrary backend output or errors."""
    diagnostic = getattr(transport, "diagnostics", None)
    if not callable(diagnostic):
        return None
    try:
        raw = diagnostic()
    except Exception:
        return {"diagnostics_unavailable": True}
    if not isinstance(raw, dict):
        return {"diagnostics_unavailable": True}
    code = raw.get("failure_code")
    result = {"failure_code": code if code is None or (
        isinstance(code, str) and code in TRANSPORT_FAILURE_CODES) else "unknown_transport_failure"}
    for name in ("closed", "stop_requested", "bridge_alive", "guardian_alive"):
        if type(raw.get(name)) is bool:
            result[name] = raw[name]
    progress = raw.get("receive_progress")
    if isinstance(progress, dict) and progress.get("stage") in {"receive", "decode", "publish", "stopped"}:
        result["receive_progress"] = {"stage": progress["stage"]}
        for name in ("entered_at", "observed_at", "source_sequence_id", "captured_at", "received_at",
                     "decoded_at", "shared_published_at", "grpc_deserialize_started_at",
                     "grpc_deserialize_completed_at", "grpc_iterator_returned_at"):
            value = progress.get(name)
            if not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value):
                result["receive_progress"][name] = value
    if result["failure_code"] == "frame_stream_failed":
        detail = sanitize_stream_failure(raw.get("stream_failure"))
        if detail is not None:
            result["stream_failure"] = detail
    return result


def _environment_diagnostics(env) -> dict | None:
    diagnostic = getattr(env, "diagnostics", None)
    if not callable(diagnostic):
        return None
    try:
        return sanitize_environment_diagnostics(diagnostic())
    except Exception:
        return {"diagnostics_unavailable": True}


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("check", "validate", "train"))
    p.add_argument("--config", type=Path, default=Path("configs/hcr-live.json"))
    p.add_argument("--run-dir", type=Path)
    models = p.add_mutually_exclusive_group()
    models.add_argument("--checkpoint", type=Path)
    models.add_argument("--resume", type=Path)
    p.add_argument("--override-discounts", action="store_true",
                   help="On resume, explicitly replace gamma/gae_lambda; a learning-rate change needs its separate flag.")
    p.add_argument("--override-learning-rate", action="store_true",
                   help="Explicitly adopt configured learning_rate on resume; keep Adam moments and record the change.")
    p.add_argument("--override-ppo-hparams", action="store_true",
                   help="Explicitly adopt all configured PPO hyperparameters on resume while preserving weights and Adam moments.")
    p.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    p.add_argument("--max-updates", type=int, default=10)
    p.add_argument("--max-transitions", type=int, default=5120)
    p.add_argument("--max-seconds", type=float, default=600)
    p.add_argument("--max-collection-retries", type=int, default=0,
                   help="Global budget for retrying discarded timing-failed rollouts after confirmed halt.")
    p.add_argument("--rollout-steps", type=int, default=None,
                   help="Per-race transition bound; defaults to the explicit batch target, or 512 in legacy mode.")
    p.add_argument("--validation-steps", type=int, default=200)
    p.add_argument("--dashboard-dir", type=Path, default=Path("artifacts/network-dashboard"))
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--torch-threads", type=int, default=1,
                   help="CPU intra-op threads; retains the measured native one-thread profile by default.")
    p.add_argument("--authorization-file", type=Path,
                   help="Explicit owning-integration authorization metadata file; never persisted in run config.")
    p.add_argument("--tls-ca-file", type=Path, help="Explicit owning-integration TLS CA PEM file.")
    p.add_argument("--menu-command", type=Path,
                   help="Explicit bound agent-device executable for lifecycle taps; frames and held driving remain native.")
    return p


def main(argv=None) -> int:
    p = parser()
    args = p.parse_args(argv)
    try:
        payload = read_configuration(args.config)
        report = check_configuration(payload)
    except (ValueError, KeyError, OSError, TypeError) as exc:
        p.error(str(exc))
    if args.mode == "check":
        print(json.dumps(report, indent=2))
        return 0 if report["configuration_complete"] else 2
    if not report["configuration_complete"]:
        print(json.dumps(report, indent=2))
        return 2
    if args.run_dir is None or (args.checkpoint is None and args.resume is None):
        p.error("validate/train require --run-dir and --checkpoint or --resume")
    if args.override_discounts and args.resume is None:
        p.error("--override-discounts requires --resume")
    if args.override_learning_rate and args.resume is None:
        p.error("--override-learning-rate requires --resume")
    if args.override_ppo_hparams and args.resume is None:
        p.error("--override-ppo-hparams requires --resume")
    if args.run_dir.exists():
        p.error("use a new run directory; existing runs are never overwritten")
    if not 100 <= args.validation_steps <= 2000:
        p.error("validation-steps must be between 100 and 2000")
    import torch
    from .emulator_stream import EmulatorStreamTransport
    from .hud_policy import HudImpalaActorCritic
    from .live_env import LiveRaceEnv, LiveEnvironmentError
    from .live_training import (BatchCollectionConfig, CollectionError, CollectorConfig, TrainingLimits, collect_rollout,
                                run_training, sanitize_collection_failure)
    from .network_telemetry import NetworkRecorder
    from .ppo import PPOConfig, PPOTrainer
    from .race_vision import ProgressReward, RaceVision, RewardUnavailable

    try:
        limits = TrainingLimits(args.max_updates, args.max_transitions, args.max_seconds,
                                max_collection_retries=args.max_collection_retries)
        batch_config = BatchCollectionConfig(**payload["training_batch"]) if "training_batch" in payload else None
        rollout_steps = args.rollout_steps if args.rollout_steps is not None else (
            (batch_config.finish_active_episode_max_steps or batch_config.target_steps)
            if batch_config is not None else 512)
        collection = CollectorConfig(rollout_steps, payload["environment"]["max_episode_seconds"])
        config = PPOConfig(**payload["ppo"])
        if args.seed < 0:
            raise ValueError("seed must be nonnegative")
    except (ValueError, TypeError) as exc:
        p.error(str(exc))
    if not 1 <= args.torch_threads <= 64:
        p.error("torch-threads must be between 1 and 64")
    torch.set_num_threads(args.torch_threads)
    report["cpu_runtime"] = {
        "torch_threads": args.torch_threads,
        "torch_interop_threads": torch.get_num_interop_threads(),
        "environment": {key: os.environ.get(key) for key in ("OMP_WAIT_POLICY", "KMP_BLOCKTIME")},
    }
    torch.manual_seed(args.seed)
    model_cfg_overrides = payload.get("model", {})
    requested_telemetry_dim = model_cfg_overrides.get("telemetry_dim", 0)
    requested_telemetry_hidden = model_cfg_overrides.get("telemetry_hidden_dim", 64)
    requested_window = model_cfg_overrides.get('telemetry_window', 1)
    course = model_cfg_overrides.get('course_memory')
    telemetry_upgraded = False
    if args.resume:
        if requested_telemetry_dim > 0:
            loaded_probe = torch.load(args.resume.expanduser(), map_location="cpu", weights_only=True)
            saved_td = (loaded_probe.get("model_config") or {}).get("telemetry_dim", 0) if isinstance(loaded_probe, dict) else 0
            if saved_td < requested_telemetry_dim:
                trainer = PPOTrainer.upgrade_checkpoint_for_telemetry(
                    args.resume, telemetry_dim=requested_telemetry_dim,
                    telemetry_hidden_dim=requested_telemetry_hidden, telemetry_window=requested_window,
                    course_memory=course, device=args.device)
                telemetry_upgraded = True
            else:
                trainer = PPOTrainer.load_checkpoint(args.resume, device=args.device)
                if trainer.model.config.telemetry_dim != requested_telemetry_dim:
                    p.error("resumed checkpoint telemetry_dim differs from configured model.telemetry_dim")
        else:
            trainer = PPOTrainer.load_checkpoint(args.resume, device=args.device)
    else:
        trainer = PPOTrainer(HudImpalaActorCritic.load_checkpoint(args.checkpoint), config,
                             device=args.device, seed=args.seed)
        if trainer.model.config.telemetry_dim != requested_telemetry_dim:
            p.error("checkpoint telemetry_dim differs from configured model.telemetry_dim")
    if getattr(trainer.model.config, 'course_memory', None) != course:
        p.error('checkpoint course memory differs from configured course')
    if course is not None:
        if not args.resume:
            p.error('course memory requires a resumable PPO checkpoint, not weights alone')
        report['course_memory'] = {'course': course, 'prior_races': trainer.course_memory.races}
    if getattr(trainer.model.config, 'telemetry_window', 1) != requested_window:
        p.error('checkpoint telemetry window differs from model.telemetry_window')
    if requested_window > 1 and trainer.model.config.telemetry_hidden_dim != requested_telemetry_hidden:
        p.error('checkpoint GRU width differs from model.telemetry_hidden_dim')
    if batch_config is not None:
        dtypes = getattr(trainer.model.config, "observation_dtypes", {})
        raw_bytes = sum(math.prod(shape) * (4 if dtypes.get(name) == torch.float32 else 1)
                        for name, shape in trainer.model.config.observation_shapes.items())
        cap_steps = batch_config.finish_active_episode_max_steps or batch_config.target_steps
        if raw_bytes * cap_steps > batch_config.max_observation_bytes:
            p.error("batch target exceeds the raw observation storage cap before native startup")
    try:
        report["learner_configuration"] = (
            _configure_resumed_ppo(trainer, config, override_discounts=args.override_discounts,
                                   override_learning_rate=args.override_learning_rate,
                                   override_ppo_hparams=args.override_ppo_hparams) if args.resume else
            {"resumed": False, "discount_override_requested": False, "checkpoint_ppo": None,
             "effective_ppo": trainer.config.to_dict(), "discount_overrides": {}})
        if telemetry_upgraded or requested_telemetry_dim > 0:
            report["learner_configuration"]["telemetry_upgraded"] = telemetry_upgraded
            report["learner_configuration"]["telemetry_dim"] = getattr(trainer.model.config, "telemetry_dim", 0)
            if requested_window > 1:
                report['learner_configuration']['telemetry_window'] = requested_window
                report['learner_configuration']['trainable_modules'] = sorted({
                    name.split('.')[0] for name, param in trainer.model.named_parameters() if param.requires_grad})
    except (ValueError, TypeError) as exc:
        p.error(str(exc))
    # Finish warmup before opening controls or starting a race.
    with torch.inference_mode():
        dtypes = getattr(trainer.model.config, "observation_dtypes", {})
        warmup = {name: torch.zeros((1, *shape), dtype=dtypes.get(name, torch.uint8), device=trainer.device)
                  for name, shape in trainer.model.config.observation_shapes.items()}
        for _ in range(10):
            trainer.model.get_action_and_value(warmup, deterministic=False)
    from .fast_inference import get_or_sync_onnx_runner
    from .live_training import _policy_stamp
    runner = get_or_sync_onnx_runner(trainer, _policy_stamp(trainer))
    if requested_window > 1:
        if os.environ.get('DAWN_RL_INFERENCE_ENGINE', '').lower() == 'bnns' and runner is None:
            p.error('requested BNNS windowed policy failed its initialization or parity check')
        report['learner_configuration']['inference_backend'] = getattr(runner, 'provider', 'torch')
    if runner is not None:
        cpu_warmup = {name: torch.zeros(shape, dtype=dtypes.get(name, torch.uint8))
                      for name, shape in trainer.model.config.observation_shapes.items()}
        for _ in range(5):
            runner.forward(cpu_warmup)
    stop, old_handlers = threading.Event(), {}
    initial_optimizer_steps = trainer.optimizer_steps
    env, transport, output, failure = None, None, None, None
    exit_code, created_run_dir = 1, False
    try:
        for name in (signal.SIGINT, signal.SIGTERM):
            old_handlers[name] = signal.signal(name, lambda *_: stop.set())
        args.run_dir.mkdir(parents=True)
        created_run_dir = True
        (args.run_dir / "configuration.json").write_text(json.dumps(payload, indent=2) + "\n")
        (args.run_dir / "readiness.json").write_text(json.dumps(report, indent=2) + "\n")
        private_options = {}
        if args.authorization_file is not None:
            if args.authorization_file.stat().st_size > 16384:
                raise ValueError("authorization metadata file exceeds 16 KiB")
            private_options["authorization"] = args.authorization_file.read_text().strip()
        if args.tls_ca_file is not None:
            if args.tls_ca_file.stat().st_size > 1024 * 1024:
                raise ValueError("TLS CA file exceeds 1 MiB")
            private_options["tls_root_certificates"] = args.tls_ca_file.read_bytes()
        def create_transport():
            native = EmulatorStreamTransport(EmulatorStreamConfig(**payload["transport"], **private_options))
            try:
                if args.menu_command is not None:
                    from .menu_controls import BoundDeviceMenus
                    return BoundDeviceMenus(native, args.menu_command)
                return native
            except BaseException:
                native.close()
                raise

        # Finish estimator dependency initialization before starting the native
        # stream or accepting controls; the first gameplay frame has a deadline.
        visual_reward = None
        if "visual_reward" in payload:
            from .visual_reward import VisualRewardConfig, VisualRewardShaper
            visual_reward = VisualRewardShaper(VisualRewardConfig(**payload["visual_reward"]))
        transport = create_transport()
        env = LiveRaceEnv(transport, RaceVision(RaceCalibration.load(payload["race_calibration"])),
                          ProgressReward(**payload["reward"]), HudCalibration(**payload["hud_calibration"]),
                          timing=TimingConfig(**payload["timing"]), config=LiveEnvConfig(**payload["environment"]),
                          controls=RaceControls(**payload["controls"]), transport_factory=create_transport,
                          visual_reward=visual_reward,
                          **({"trajectory_evidence_config": payload["trajectory_evidence"]}
                             if "trajectory_evidence" in payload else {}))
        rollout = collect_rollout(trainer, env, CollectorConfig(args.validation_steps, 120), stop_event=stop)
        measurements = {**env.metrics(), "transitions": rollout.batch.size}
        failures = validate_measurements(measurements, timing=TimingConfig(**payload["timing"]))
        validation = {"scope": "live_continuous_race_rollout", "measurements": measurements,
                      "collection": rollout.metrics,
                      "passed": not failures, "failures": failures, "optimizer_updates": 0,
                      "effective_input_latency_measured": False,
                      "note": "Source-to-scheduling latency is measured; game-effective input latency is not inferred from RPC acknowledgement."}
        (args.run_dir / "validation.json").write_text(json.dumps(validation, indent=2) + "\n")
        if failures or args.mode == "validate":
            output, exit_code = validation, 2 if failures else 0
        else:
            recorder = NetworkRecorder(trainer.model, args.dashboard_dir, min_interval_seconds=5)
            output = run_training(trainer, env, args.run_dir, limits=limits, collector_config=collection,
                                  recorder=recorder, stop_event=stop,
                                  **({"batch_config": batch_config} if batch_config is not None else {}))
            exit_code = 0 if output["status"] in {"completed", "stopped"} else 1
    except Exception as exc:
        failure = {"status": "failed", "error_type": type(exc).__name__,
                   "message": "Live pipeline stopped. Inspect configuration, validation and run events; no synthetic fallback was used."}
        # These project exceptions contain timing/state diagnostics, never
        # transport credentials. Keep unknown third-party messages private.
        if isinstance(exc, (LiveEnvironmentError, CollectionError, RewardUnavailable)):
            failure["diagnostic"] = str(exc)
        collection_failure = sanitize_collection_failure(getattr(exc, "collection_failure", None))
        if collection_failure is not None:
            failure["collection_failure"] = collection_failure
        diagnostics = _environment_diagnostics(env)
        if diagnostics is not None:
            failure["environment_diagnostics"] = diagnostics
        diagnostics = _transport_diagnostics(getattr(env, "transport", transport))
        if diagnostics is not None:
            failure["transport_diagnostics"] = diagnostics
        if env is not None and callable(getattr(env, "metrics", None)):
            try:
                failure["measurements"] = env.metrics()
            except Exception:
                pass
    finally:
        try:
            if env is not None:
                env.close()
            elif transport is not None:
                transport.close()
        except Exception as exc:
            failure = {**(failure or {}), "status": "failed", "cleanup_error_type": type(exc).__name__,
                       "environment_closed": False, "message": "Environment cleanup could not be confirmed."}
        finally:
            if failure is not None:
                if "environment_diagnostics" not in failure:
                    diagnostics = _environment_diagnostics(env)
                    if diagnostics is not None:
                        failure["environment_diagnostics"] = diagnostics
                diagnostics = _transport_diagnostics(getattr(env, "transport", transport))
                if diagnostics is not None:
                    failure["cleanup_transport_diagnostics"] = diagnostics
            for name, handler in old_handlers.items():
                signal.signal(name, handler)
    if failure is not None:
        failure["training_started"] = trainer.optimizer_steps > initial_optimizer_steps
        if created_run_dir:
            save_frames = getattr(env, "save_failure_frames", None)
            if callable(save_frames):
                try:
                    failure["failure_frames"] = save_frames(args.run_dir / "failure-frames")
                except Exception:
                    # Forensic export must not mask the live error or disclose
                    # arbitrary backend/OS exception text. Cleanup gates export.
                    failure["failure_frames"] = {"available": False, "reason": "export_failed"}
            try:
                (args.run_dir / "launch-error.json").write_text(json.dumps(failure, indent=2) + "\n")
            except OSError:
                failure["error_report_persisted"] = False
        output, exit_code = failure, 1
    elif output is not None:
        output["environment_closed"] = True
    print(json.dumps(output, indent=2))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
