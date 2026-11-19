"""Offline integration checks: saved image -> policy -> checkpoint/report."""
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

torch = pytest.importorskip("torch")

from dawn_rl.policy import ImpalaActorCritic
from dawn_rl.policy_check import main


def test_policy_check_writes_untrained_checkpoint_and_explicit_benchmark_scope(tmp_path: Path, capsys):
    source = tmp_path / "source.png"
    pixels = np.random.default_rng(5).integers(0, 256, (90, 200, 3), dtype=np.uint8)
    Image.fromarray(pixels).save(source)
    destination = tmp_path / "check"
    threads = torch.get_num_threads()
    try:
        assert main([
            "--output-dir", str(destination), "--device", "cpu",
            "--frame", str(source), "--iterations", "2", "--warmup", "1", "--cpu-threads", "2",
        ]) == 0
    finally:
        torch.set_num_threads(threads)
    summary = json.loads(capsys.readouterr().out)
    report = json.loads((destination / "report.json").read_text())
    assert summary["gameplay_evaluated"] is False
    assert report["training_status"] == "untrained_random_initialization"
    assert report["valid_input_frames"] == 1
    assert report["checkpoint_round_trip_identical"] is True
    assert report["input_shape"] == [1, 12, 72, 160]
    assert report["synthetic_gradient_checks"]["cpu"]["changed_parameter_tensors"]
    benchmark = report["benchmarks"][0]
    assert len(benchmark["samples_ms"]) == 2
    assert "input_dispatch" in benchmark["excludes"]
    assert benchmark["median_ms"] > 0
    restored = ImpalaActorCritic.load_checkpoint(destination / "untrained-policy.pt")
    assert restored.parameter_count == report["parameter_count"]


def test_policy_check_never_overwrites_existing_directory(tmp_path: Path):
    marker = tmp_path / "keep.txt"
    marker.write_text("existing")
    threads = torch.get_num_threads()
    try:
        with pytest.raises(FileExistsError):
            main(["--output-dir", str(tmp_path), "--device", "cpu", "--iterations", "1", "--warmup", "1"])
    finally:
        torch.set_num_threads(threads)
    assert marker.read_text() == "existing"
    assert not (tmp_path / "untrained-policy.pt").exists()
