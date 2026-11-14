from pathlib import Path

from dawn_rl.trajectory import ShotRecord, TrajectoryStore


def test_trajectory_store_round_trip(tmp_path: Path):
    store = TrajectoryStore(tmp_path / "run.jsonl")
    record = ShotRecord(
        episode_id="episode-1",
        level_id="mock-001",
        step=0,
        astra_proposal={"angle_degrees": 42.0, "power": 0.78},
        action={"delta_angle": 0.0, "delta_power": 0.0},
        reward=1.15,
        terminated=False,
        truncated=False,
        info={"hit": True},
    )

    store.append(record)
    rows = list(store.read())

    assert rows == [record.to_dict()]
