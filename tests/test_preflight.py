from pathlib import Path

import pytest

from dawn_rl.preflight import check_android_seam, check_hcr_environment, check_mock_environment


def test_mock_preflight_runs_all_local_checks():
    result = check_mock_environment()

    assert result["observation_valid"] is True
    assert result["next_observation_valid"] is True
    assert result["hit"] is True


def test_android_preflight_writes_dry_run_frames(tmp_path: Path):
    result = check_android_seam(tmp_path)

    assert Path(result["before_frame"]).is_file()
    assert Path(result["after_frame"]).is_file()
    assert result["settled"] is True
    assert result["events"] == 3


def test_hcr_preflight_runs_one_driving_step():
    result = check_hcr_environment()

    assert result["level_id"] == "countryside"
    assert result["observation_valid"] is True
    assert result["next_observation_valid"] is True
    assert result["progress_delta"] > 0.0


@pytest.mark.parametrize("game,client_name", [
    ("hcr1", "PiParsewaveHCRClient"),
    ("angry-birds", "PiParsewaveClient"),
])
def test_live_preflight_selects_game_schema(monkeypatch, game, client_name):
    from dawn_rl import preflight

    class Client:
        def __init__(self, model):
            assert model == "model-fixture"

        def propose(self, frame):
            assert frame == "frame-fixture.png"
            return self

        def to_dict(self):
            return {"schema": game}

    monkeypatch.setattr(preflight, client_name, Client)
    result = preflight.check_parsewave("frame-fixture.png", "model-fixture", game)
    assert result["proposal"] == {"schema": game}
    assert result["game"] == game
