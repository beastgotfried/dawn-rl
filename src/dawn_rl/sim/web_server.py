"""Local HTTP server for the interactive HCR1 web physics game and frozen-CNN RL studio."""
from __future__ import annotations

import argparse
import copy
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time
import traceback
from typing import Any
from urllib.parse import urlparse

import numpy as np
import torch

from ..hud_policy import DECISION_MODULES, HudImpalaActorCritic
from ..telemetry import TELEMETRY_V8_FEATURE_NAMES
from .env import SyntheticHcrEnv
from .physics import DEFAULT_PHYSICS_CONFIG_PATH, HcrPhysicsConfig, load_physics_config
from .terrain import CURRICULUM_MODES
from .trainer import DEFAULT_CHECKPOINT_PATH, FrozenVisualSyntheticTrainer, SyntheticTrainConfig


STATIC_DIR = Path(__file__).resolve().parent / "static"
SPRITES_DIR = Path(__file__).resolve().parents[3] / "artifacts" / "hcr-sim-web" / "sprites"


class SimStudioState:
    """Lock-separated state so live UI/AI play stays 60fps smooth while PPO trains."""

    def __init__(self, checkpoint_path: str = str(DEFAULT_CHECKPOINT_PATH)) -> None:
        self.state_lock = threading.RLock()
        self.play_lock = threading.RLock()
        self.train_lock = threading.RLock()
        self.physics_config: HcrPhysicsConfig = load_physics_config()
        self.checkpoint_path = checkpoint_path
        self.trainer: FrozenVisualSyntheticTrainer | None = None
        self.play_model: HudImpalaActorCritic | None = None
        self.play_visual_mean: torch.Tensor | None = None
        self.trainer_error: str | None = None
        self.training_thread: threading.Thread | None = None
        self.training_active = False
        self.stop_requested = False
        self.last_saved_checkpoint: str | None = None
        self.policy_version: int | None = None
        self.param_counts: dict[str, int] | None = None
        self.visual_sha_short: str | None = None
        self.visual_bank_info: dict[str, Any] | None = None
        self.history_snapshot: list[dict[str, Any]] = []
        self.run_updates_done: int = 0
        self.run_updates_target: int = 0
        self.run_steps_done: int = 0
        self.run_steps_target: int = 0
        self.run_started_at: float | None = None
        self.run_finished_at: float | None = None
        self.active_train_config: dict[str, Any] = {}
        self.lineage_counters: dict[str, int] = {}
        self.visual_integrity_ok: bool = True

        self.play_env = SyntheticHcrEnv(
            physics_config=self.physics_config,
            engine="box2d",
            mode="hard_hills_500m",
            domain_randomization=False,
            seed=101,
        )
        self.play_env.reset(mode="hard_hills_500m", seed=101)
        self._load_trainer_async()

    def _sync_play_decision_weights(self, tr: FrozenVisualSyntheticTrainer) -> None:
        """Copy only the 10,436 decision-layer weights into the live play model."""
        dec_state = {
            k: v.detach().cpu().clone()
            for k, v in tr.model.state_dict().items()
            if any(k.startswith(f"{m}.") for m in DECISION_MODULES)
        }
        with self.play_lock:
            if self.play_model is None:
                self.play_model = copy.deepcopy(tr.model).to("cpu").eval()
                self.play_visual_mean = tr.visual_bank_mean.detach().cpu().clone()
            else:
                self.play_model.load_state_dict(dec_state, strict=False)
                self.play_model.eval()

    def _predict_play_action(self, telemetry: np.ndarray, *, deterministic: bool = False) -> dict[str, Any] | None:
        if self.play_model is None or self.play_visual_mean is None:
            return None
        tel_t = torch.from_numpy(np.asarray(telemetry, dtype=np.float32)).unsqueeze(0)
        with torch.inference_mode():
            logits, value = self.play_model.forward_from_visual_features(
                self.play_visual_mean, tel_t, max_telemetry_norm=3.0,
            )
            probs = torch.softmax(logits, dim=-1)
            dist = torch.distributions.Categorical(logits=logits)
            action = torch.argmax(logits, dim=-1) if deterministic else dist.sample()
            log_prob = dist.log_prob(action)
        return {
            "action": int(action.item()),
            "probs": [float(x) for x in probs[0].tolist()],
            "value": float(value[0].item()),
            "log_prob": float(log_prob[0].item()),
        }

    def _load_trainer_async(self) -> None:
        def _worker() -> None:
            try:
                cfg = SyntheticTrainConfig(
                    checkpoint_path=self.checkpoint_path,
                    engine="box2d",
                    mode="mixed_curriculum",
                    updates=60,
                    steps_per_update=2048,
                )
                tr = FrozenVisualSyntheticTrainer(cfg, physics_config=self.physics_config)
                self._sync_play_decision_weights(tr)
                with self.state_lock:
                    self.trainer = tr
                    self.trainer_error = None
                    self.policy_version = tr.base_trainer.policy_version
                    self.param_counts = dict(tr.param_counts)
                    self.visual_sha_short = tr.initial_visual_sha256[:16]
                    self.visual_bank_info = dict(tr.visual_bank_info)
                    self.history_snapshot = list(tr.history)
                    self.lineage_counters = {
                        "policy_version": tr.base_trainer.policy_version,
                        "optimizer_steps": tr.base_trainer.optimizer_steps,
                        "rollouts_processed": tr.base_trainer.rollouts_processed,
                        "transitions_processed": tr.base_trainer.transitions_processed,
                    }
                    self.visual_integrity_ok = True
            except Exception as exc:
                with self.state_lock:
                    self.trainer_error = f"{type(exc).__name__}: {exc}"

        t = threading.Thread(target=_worker, daemon=True)
        t.start()

    def status_payload(self) -> dict[str, Any]:
        with self.state_lock:
            now = time.monotonic()
            elapsed = 0.0
            if self.run_started_at is not None:
                end_t = now if self.training_active else (self.run_finished_at or now)
                elapsed = max(0.0, end_t - self.run_started_at)
            pct = (
                100.0 * self.run_updates_done / self.run_updates_target
                if self.run_updates_target > 0 else 0.0
            )
            eta = None
            if self.training_active and self.run_updates_done > 0 and self.run_updates_done < self.run_updates_target:
                sec_per_upd = elapsed / self.run_updates_done
                eta = round(sec_per_upd * (self.run_updates_target - self.run_updates_done), 1)
            elif not self.training_active and self.run_updates_target > 0 and self.run_updates_done >= self.run_updates_target:
                eta = 0.0

            latest = self.history_snapshot[-1] if self.history_snapshot else None
            return {
                "checkpoint_path": self.checkpoint_path,
                "checkpoint_name": Path(self.checkpoint_path).name,
                "trainer_ready": self.trainer is not None,
                "trainer_error": self.trainer_error,
                "training_active": self.training_active,
                "policy_version": self.policy_version,
                "lineage_counters": dict(self.lineage_counters),
                "param_counts": self.param_counts,
                "trainable_modules": list(DECISION_MODULES),
                "frozen_modules": ["encoder", "embedding", "fuel_encoder", "rpm_encoder", "mlp"],
                "visual_backbone_sha256": self.visual_sha_short,
                "visual_integrity_ok": self.visual_integrity_ok,
                "visual_bank_info": self.visual_bank_info,
                "progress": {
                    "updates_done": self.run_updates_done,
                    "updates_target": self.run_updates_target,
                    "percent": round(min(100.0, pct), 1),
                    "steps_done": self.run_steps_done,
                    "steps_target": self.run_steps_target,
                    "elapsed_seconds": round(elapsed, 1),
                    "eta_seconds": eta,
                },
                "active_train_config": dict(self.active_train_config),
                "latest_update": latest,
                "history": list(self.history_snapshot),
                "last_saved_checkpoint": self.last_saved_checkpoint,
                "curriculum_modes": list(CURRICULUM_MODES),
                "telemetry_names": list(TELEMETRY_V8_FEATURE_NAMES),
                "engine": self.play_env.engine,
                "physics": self.physics_config.to_dict(),
            }

    def reset_sim(self, body: dict[str, Any]) -> dict[str, Any]:
        with self.play_lock:
            mode = str(body.get("mode", self.play_env.mode))
            if mode not in CURRICULUM_MODES:
                mode = "hard_hills_500m"
            engine = str(body.get("engine", self.play_env.engine))
            if engine in ("box2d", "spring"):
                self.play_env.engine = engine
            seed = body.get("seed")
            seed_int = int(seed) if seed is not None else None
            diff = float(body.get("difficulty_scale", self.play_env.difficulty_scale))
            self.play_env.mode = mode
            self.play_env.difficulty_scale = diff
            self.play_env.base_physics = HcrPhysicsConfig(**self.physics_config.to_dict())
            tel, info = self.play_env.reset(
                mode=mode, seed=seed_int,
                physics_override=HcrPhysicsConfig(**self.physics_config.to_dict()),
                difficulty_scale=diff,
            )
            return {
                "snapshot": self.play_env.sim.render_snapshot(),
                "telemetry": [round(float(x), 4) for x in tel.tolist()],
                "reward_info": {
                    "reward": 0.0,
                    "reward_progress": 0.0,
                    "reward_air_balance": 0.0,
                    "reward_topple_risk": 0.0,
                    "reward_refuel": 0.0,
                    "pitch_vs_terrain_deg": info.get("pitch_vs_terrain_deg"),
                    "air_balance_phase": info.get("air_balance_phase"),
                },
                "policy": None,
            }

    def step_sim(self, body: dict[str, Any]) -> dict[str, Any]:
        with self.play_lock:
            use_policy = bool(body.get("use_policy", False))
            deterministic = bool(body.get("deterministic", False))
            steps = max(1, min(8, int(body.get("steps", 1))))
            human_action = int(body.get("action", 0))
            policy_out: dict[str, Any] | None = None
            last_info: dict[str, Any] = {}
            tel = self.play_env.last_telemetry

            for _ in range(steps):
                if self.play_env.sim is not None and self.play_env.sim.state.terminated:
                    break
                if use_policy:
                    policy_out = self._predict_play_action(tel, deterministic=deterministic)
                    act = policy_out["action"] if policy_out is not None else 0
                else:
                    act = human_action if human_action in (0, 1, 2) else 0
                tel, rew, term, trunc, last_info = self.play_env.step(act)
                if term or trunc:
                    break

            snap = self.play_env.sim.render_snapshot()
            return {
                "snapshot": snap,
                "telemetry": [round(float(x), 4) for x in tel.tolist()],
                "policy": policy_out,
                "reward_info": {
                    "reward": round(float(last_info.get("reward", 0.0)), 4),
                    "reward_progress": round(float(last_info.get("reward_progress", 0.0)), 4),
                    "reward_air_balance": round(float(last_info.get("reward_air_balance", 0.0)), 4),
                    "reward_topple_risk": round(float(last_info.get("reward_topple_risk", 0.0)), 4),
                    "reward_refuel": round(float(last_info.get("reward_refuel", 0.0)), 4),
                    "air_balance_touchdown_penalty": round(float(last_info.get("air_balance_touchdown_penalty", 0.0)), 4),
                    "pitch_vs_terrain_deg": (
                        round(float(last_info["pitch_vs_terrain_deg"]), 2)
                        if last_info.get("pitch_vs_terrain_deg") is not None else None
                    ),
                    "air_balance_phase": last_info.get("air_balance_phase"),
                    "episode_summary": last_info.get("episode_summary"),
                },
            }

    def update_physics(self, body: dict[str, Any]) -> dict[str, Any]:
        with self.state_lock:
            cur = self.physics_config.to_dict()
            for key, val in body.items():
                if key in cur and key != "save":
                    cur[key] = type(cur[key])(val)
            self.physics_config = HcrPhysicsConfig(**cur)
        with self.play_lock:
            self.play_env.base_physics = HcrPhysicsConfig(**cur)
            if self.play_env.sim is not None:
                self.play_env.sim.config = HcrPhysicsConfig(**cur)
        if self.trainer is not None:
            self.trainer.env.base_physics = HcrPhysicsConfig(**cur)
        if bool(body.get("save", False)):
            raw = json.loads(DEFAULT_PHYSICS_CONFIG_PATH.read_text()) if DEFAULT_PHYSICS_CONFIG_PATH.exists() else {}
            veh = raw.setdefault("vehicle", {})
            upg = veh.setdefault("upgrades", {})
            phy = raw.setdefault("physics", {})
            upg["engine"] = self.physics_config.engine_level
            upg["suspension"] = self.physics_config.suspension_level
            upg["tires"] = self.physics_config.tires_level
            upg["awd"] = self.physics_config.awd_level
            for k in (
                "gravity_mps2", "base_engine_accel_mps2", "base_suspension_k",
                "base_suspension_damping", "base_tire_grip",
                "air_accel_pitch_torque", "air_brake_pitch_torque",
            ):
                phy[k] = getattr(self.physics_config, k)
            DEFAULT_PHYSICS_CONFIG_PATH.write_text(json.dumps(raw, indent=2) + "\n")
        return {"physics": self.physics_config.to_dict(), "saved": bool(body.get("save", False))}

    def start_training(self, body: dict[str, Any]) -> dict[str, Any]:
        with self.state_lock:
            if self.trainer is None:
                return {"started": False, "error": self.trainer_error or "trainer still loading"}
            if self.training_active:
                return {"started": False, "error": "training already active"}
            tr = self.trainer
            cfg = tr.config
            engine = str(body.get("engine", self.play_env.engine))
            if engine in ("box2d", "spring"):
                cfg.engine = engine
                tr.env.engine = engine
            cfg.mode = str(body.get("mode", cfg.mode))
            if cfg.mode not in CURRICULUM_MODES:
                cfg.mode = "mixed_curriculum"
            cfg.updates = max(1, min(500, int(body.get("updates", cfg.updates))))
            cfg.steps_per_update = max(256, min(8192, int(body.get("steps_per_update", cfg.steps_per_update))))
            cfg.difficulty_scale = max(0.5, min(1.8, float(body.get("difficulty_scale", cfg.difficulty_scale))))
            cfg.learning_rate = max(1e-5, min(2e-3, float(body.get("learning_rate", cfg.learning_rate))))
            cfg.domain_randomization = bool(body.get("domain_randomization", cfg.domain_randomization))
            cfg.domain_randomization_strength = max(
                0.0, min(0.35, float(body.get("domain_randomization_strength", cfg.domain_randomization_strength)))
            )
            cfg.output_dir = str(body.get("output_dir", cfg.output_dir))
            for pg in tr.decision_optimizer.param_groups:
                pg["lr"] = cfg.learning_rate
            tr.env.mode = cfg.mode
            tr.env.difficulty_scale = cfg.difficulty_scale
            tr.env.domain_randomization = cfg.domain_randomization
            tr.env.domain_randomization_strength = cfg.domain_randomization_strength
            tr.env.base_physics = HcrPhysicsConfig(**self.physics_config.to_dict())

            self.training_active = True
            self.stop_requested = False
            self.run_updates_done = 0
            self.run_updates_target = cfg.updates
            self.run_steps_done = 0
            self.run_steps_target = cfg.updates * cfg.steps_per_update
            self.run_started_at = time.monotonic()
            self.run_finished_at = None
            self.active_train_config = {
                "engine": cfg.engine,
                "mode": cfg.mode,
                "updates": cfg.updates,
                "steps_per_update": cfg.steps_per_update,
                "difficulty_scale": cfg.difficulty_scale,
                "learning_rate": cfg.learning_rate,
                "domain_randomization": cfg.domain_randomization,
                "domain_randomization_strength": cfg.domain_randomization_strength,
                "target_kl": cfg.target_kl,
                "output_dir": cfg.output_dir,
            }

            def _train_loop() -> None:
                try:
                    out_dir = Path(cfg.output_dir)
                    out_dir.mkdir(parents=True, exist_ok=True)
                    for _ in range(cfg.updates):
                        if self.stop_requested:
                            break
                        with self.train_lock:
                            row = tr.run_one_update()
                        self._sync_play_decision_weights(tr)
                        with self.state_lock:
                            self.policy_version = tr.base_trainer.policy_version
                            self.run_updates_done += 1
                            self.run_steps_done += int(row.get("steps", cfg.steps_per_update))
                            self.lineage_counters = {
                                "policy_version": tr.base_trainer.policy_version,
                                "optimizer_steps": tr.base_trainer.optimizer_steps,
                                "rollouts_processed": tr.base_trainer.rollouts_processed,
                                "transitions_processed": tr.base_trainer.transitions_processed,
                            }
                            self.visual_integrity_ok = bool(row.get("visual_cnn_frozen_verified", True))
                            self.history_snapshot.append(row)
                        time.sleep(0.01)  # Yield cleanly to HTTP handler threads
                    with self.train_lock:
                        ckpt = out_dir / f"checkpoint-policy-{tr.base_trainer.policy_version}.pt"
                        saved = tr.save_live_compatible_checkpoint(ckpt)
                    with self.state_lock:
                        self.last_saved_checkpoint = str(saved)
                        (out_dir / "synthetic_train_report.json").write_text(json.dumps({
                            "config": cfg.__dict__,
                            "param_counts": tr.param_counts,
                            "visual_backbone_sha256": tr.initial_visual_sha256,
                            "final_checkpoint": str(saved),
                            "history": list(self.history_snapshot),
                        }, indent=2))
                except Exception as exc:
                    with self.state_lock:
                        self.trainer_error = f"{type(exc).__name__}: {exc}"
                finally:
                    with self.state_lock:
                        self.training_active = False
                        self.stop_requested = False
                        self.run_finished_at = time.monotonic()

            self.training_thread = threading.Thread(target=_train_loop, daemon=True)
            self.training_thread.start()
            return {"started": True, "updates": cfg.updates, "mode": cfg.mode}

    def stop_training(self) -> dict[str, Any]:
        with self.state_lock:
            self.stop_requested = True
            return {"stopping": True, "training_active": self.training_active}

    def save_checkpoint(self, body: dict[str, Any]) -> dict[str, Any]:
        with self.train_lock:
            tr = self.trainer
            if tr is None:
                return {"saved": False, "error": "trainer not loaded"}
            out_dir = Path(str(body.get("output_dir", tr.config.output_dir)))
            out_dir.mkdir(parents=True, exist_ok=True)
            ckpt = out_dir / f"checkpoint-policy-{tr.base_trainer.policy_version}.pt"
            saved = tr.save_live_compatible_checkpoint(ckpt)
            ver = tr.base_trainer.policy_version
        with self.state_lock:
            self.last_saved_checkpoint = str(saved)
        return {"saved": True, "path": str(saved), "policy_version": ver}


def make_handler(state: SimStudioState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, payload: dict[str, Any], status: int = 200) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0:
                return {}
            data = self.rfile.read(length)
            return json.loads(data.decode("utf-8"))

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                html_path = STATIC_DIR / "index.html"
                raw = html_path.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            if parsed.path.startswith("/sprites/"):
                fname = Path(parsed.path).name
                sp = SPRITES_DIR / fname
                if sp.exists() and sp.is_file() and sp.suffix.lower() == ".png":
                    raw = sp.read_bytes()
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "image/png")
                    self.send_header("Cache-Control", "public, max-age=3600")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                self._send_json({"error": "sprite not found"}, status=404)
                return
            if parsed.path == "/api/status":
                self._send_json(state.status_payload())
                return
            self._send_json({"error": "not found"}, status=404)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            try:
                body = self._read_json()
                if parsed.path == "/api/sim/reset":
                    self._send_json(state.reset_sim(body))
                elif parsed.path == "/api/sim/step":
                    self._send_json(state.step_sim(body))
                elif parsed.path == "/api/physics/update":
                    self._send_json(state.update_physics(body))
                elif parsed.path == "/api/train/start":
                    self._send_json(state.start_training(body))
                elif parsed.path == "/api/train/stop":
                    self._send_json(state.stop_training())
                elif parsed.path == "/api/train/save":
                    self._send_json(state.save_checkpoint(body))
                else:
                    self._send_json({"error": "not found"}, status=404)
            except Exception as exc:
                self._send_json({"error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc()}, status=500)

    return Handler


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="HCR1 Synthetic Physics Game & Frozen-CNN RL Studio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT_PATH))
    args = parser.parse_args(argv)

    state = SimStudioState(checkpoint_path=args.checkpoint)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    print(f"HCR1 Synthetic RL Studio listening on http://{args.host}:{args.port} (checkpoint: {args.checkpoint})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
