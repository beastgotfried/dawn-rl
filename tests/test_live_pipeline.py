"""Synthetic end-to-end gRPC→stream→race env→PPO→telemetry integration.

The fake's color codes are explicit test labels, not HCR1 screenshots or a
validated game reward extractor. No emulator or real game is contacted.
"""
from concurrent.futures import ThreadPoolExecutor
import json
import multiprocessing as mp
import threading
import time

import numpy as np
import pytest

grpc = pytest.importorskip("grpc")
pytest.importorskip("google.protobuf")
torch = pytest.importorskip("torch")
from google.protobuf.empty_pb2 import Empty

from dawn_rl.emulator_proto import Image, ImageFormat, SERVICE, TouchEvent
from dawn_rl.emulator_stream import EmulatorStreamConfig, EmulatorStreamTransport
from dawn_rl.hud_observations import HudCalibration
from dawn_rl.hud_policy import HudImpalaActorCritic, HudPolicyConfig
from dawn_rl.live_env import LiveRaceEnv
from dawn_rl.live_training import CollectorConfig, TrainingLimits, run_training
from dawn_rl.network_telemetry import NetworkRecorder
from dawn_rl.ppo import PPOConfig, PPOTrainer
from dawn_rl.race_vision import ProgressReward, RaceReading


class SyntheticController:
    def __init__(self):
        self.state, self.distance, self.pedal = "menu", 0, 0
        self.menu_taps = []
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.server = grpc.server(ThreadPoolExecutor(max_workers=8))
        handlers = {
            "streamScreenshot": grpc.unary_stream_rpc_method_handler(
                self.frames, request_deserializer=ImageFormat.FromString,
                response_serializer=Image.SerializeToString),
            "sendTouch": grpc.unary_unary_rpc_method_handler(
                self.touch, request_deserializer=TouchEvent.FromString,
                response_serializer=Empty.SerializeToString),
        }
        self.server.add_generic_rpc_handlers((grpc.method_handlers_generic_handler(SERVICE.strip("/"), handlers),))
        self.port = self.server.add_insecure_port("127.0.0.1:0")
        self.server.start()

    def frames(self, request, context):
        seq = 0
        while context.is_active() and not self.stop.is_set():
            with self.lock:
                if self.state == "gameplay":
                    self.distance = max(0, self.distance + (1 if self.pedal == 1 else -1 if self.pedal == 2 else 0))
                state, distance = self.state, self.distance
            pixels = np.zeros((request.height, request.width, 3), np.uint8)
            pixels[..., 0] = {"menu": 1, "gameplay": 2, "paused": 3}[state]
            pixels[..., 1] = distance % 256
            pixels[..., 2] = seq % 256
            yield Image(format=request, image=pixels.tobytes(), seq=seq, timestampUs=time.time_ns() // 1000)
            seq += 1
            self.stop.wait(.01)

    def touch(self, event, context):
        with self.lock:
            for touch in event.touches:
                if touch.identifier in (0, 1):
                    if touch.pressure:
                        self.pedal = touch.identifier + 1
                    elif self.pedal == touch.identifier + 1:
                        self.pedal = 0
                elif touch.identifier == 2 and touch.pressure:
                    point = touch.x, touch.y
                    self.menu_taps.append(point)
                    if point == (1798, 730) and self.state == "menu":
                        self.state, self.distance = "gameplay", 0
                    elif point == (2234, 80) and self.state == "gameplay":
                        self.state = "paused"
                    elif point == (1260, 470) and self.state == "paused":
                        self.state, self.distance = "gameplay", 0
        return Empty()

    def close(self):
        self.stop.set()
        self.server.stop(0).wait(timeout=2)


class SyntheticVision:
    def analyze(self, pixels):
        state = {1: "menu", 2: "gameplay", 3: "paused"}[int(pixels[0, 0, 0])]
        return RaceReading(state, float(pixels[0, 0, 1]) / 10 if state == "gameplay" else None, 1.0,
                           detail="explicit synthetic integration-test color label")


def _exercise_connected_pipeline(tmp_path):
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.manual_seed(31)
    server = SyntheticController()
    transport = None
    try:
        # This is a protocol/lifecycle integration test, not a machine speed
        # benchmark. Narrow channels retain the actual image schema, network
        # operations and learner while reducing unrelated CI CPU contention.
        model = HudImpalaActorCritic(HudPolicyConfig(
            depths=(4, 8, 8), embedding_dim=32, hidden_dim=16, hud_embedding_dim=8))
        # Warm both the network and categorical sampling before actor clocks.
        with torch.inference_mode():
            for _ in range(10):
                model.get_action_and_value({key: torch.zeros((1, *shape), dtype=torch.uint8)
                                            for key, shape in model.config.observation_shapes.items()})
        trainer = PPOTrainer(model, PPOConfig(epochs=1, minibatch_size=4, target_kl=None), seed=31)
        before = {name: value.clone() for name, value in model.state_dict().items()}
        transport = EmulatorStreamTransport(EmulatorStreamConfig(
            f"127.0.0.1:{server.port}", "bottom_up", 0.001, width=32, height=16,
            guardian_timeout_seconds=.07,
        ))
        env = LiveRaceEnv(transport, SyntheticVision(), ProgressReward(),
                          HudCalibration(32, 16, (0, 0, 10, 4), (16, 8, 32, 16)))
        phases = []

        def observer(owner, batch, metrics):
            assert server.state == "paused"
            assert server.pedal == 0
            phases.append((owner.policy_version, batch.size, transport.stats()))

        trainer.observer = observer
        recorder = NetworkRecorder(model, tmp_path / "telemetry", min_interval_seconds=0)
        state = run_training(
            trainer, env, tmp_path / "run", limits=TrainingLimits(2, 16, 30),
            collector_config=CollectorConfig(8, 10), recorder=recorder,
        )
        assert state["status"] == "completed"
        assert state["updates_completed"] == 2 and state["transitions_collected"] == 16
        assert state["training_started"] and state["environment_closed"]
        assert len(phases) == 2 and all(count == 8 for _, count, _ in phases)
        assert any(not torch.equal(before[name], value) for name, value in model.state_dict().items())
        assert server.menu_taps.count((1798, 730)) == 1
        assert server.menu_taps.count((1260, 470)) == 1
        assert server.menu_taps.count((2234, 80)) == 2
        assert server.pedal == 0
        restored = PPOTrainer.load_checkpoint(tmp_path / "run" / "checkpoint-latest.pt")
        assert restored.policy_version == trainer.policy_version == 2
        events = [json.loads(line) for line in (tmp_path / "run" / "events.jsonl").read_text().splitlines()]
        transitions = [row for row in events if row["event"] == "transition"]
        assert len(transitions) == 16
        assert all(row["action_accepted"] and row["effective_input_at"] is None for row in transitions)
        assert all(row["outcome_source_sequence_id"] > row["decision_source_sequence_id"] for row in transitions)
        telemetry = json.loads((tmp_path / "telemetry" / "latest.json").read_text())
        assert telemetry["mode"] == "training"
        assert telemetry["sample"]["weights_status"] == "updated"
        assert telemetry["metrics"]["collected_steps"] == 8
        # Perception consumes raw arrivals continuously, selecting 30 Hz source
        # slots. Raw delivery can now match the producer; prepared observations
        # and 20 Hz actions remain separate measured rates.
        assert phases[-1][2]["source_frames_received"] >= phases[-1][2]["delivered_frames"]
        assert phases[-1][2]["delivered_frames"] > state["transitions_collected"]
    finally:
        if transport is not None:
            transport.close()
        server.close()
        torch.set_num_threads(previous_threads)


def test_concrete_stream_to_two_ppo_updates_with_real_checkpoints_and_telemetry(tmp_path):
    # Isolate the deadline-sensitive actor from the full pytest process's
    # accumulated Torch/gRPC state and object heap. Keep the real production
    # 50/100ms bounds; this is still not a real-device throughput benchmark.
    process = mp.get_context("spawn").Process(target=_exercise_connected_pipeline, args=(tmp_path,))
    process.start()
    try:
        process.join(timeout=45)
        assert not process.is_alive(), "connected pipeline did not finish within its test bound"
        assert process.exitcode == 0, "connected pipeline failed; see child traceback"
    finally:
        if process.is_alive():
            process.terminate()
            process.join(timeout=2)
