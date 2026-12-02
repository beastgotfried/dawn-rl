"""Spatial OCR padding contracts; synthetic cases are not native accuracy evidence."""
from dataclasses import replace

import numpy as np
from PIL import Image, ImageDraw
import pytest

from dawn_rl.race_vision import RaceCalibration, RaceVision


def labelled_frame():
    image = Image.new("RGB", (240, 108), (60, 100, 140))
    draw = ImageDraw.Draw(image)
    draw.rectangle((210, 4, 225, 14), fill=(255, 150, 0))
    draw.rectangle((75, 20, 86, 44), fill="white")
    draw.rectangle((78, 23, 83, 41), fill=(60, 100, 140))
    draw.rectangle((95, 30, 97, 44), fill="white")
    draw.rectangle((95, 30, 110, 33), fill="white")
    draw.rectangle((102, 30, 104, 44), fill="white")
    draw.rectangle((108, 30, 110, 44), fill="white")
    frame = np.array(image)
    cal = RaceCalibration(width=240, height=108, distance_roi=(60, 15, 180, 50))
    cal.add_distance_sample(frame, "0m", source="explicit synthetic test label")
    cal.add_state_sample(frame, "gameplay", [(210, 4, 226, 15)], source="synthetic marker")
    return cal, frame


def test_spatial_padding_restores_clipped_glyph_from_real_source_pixels():
    cal, frame = labelled_frame()
    clipped = replace(cal, distance_roi=(60, 24, 180, 50))
    assert RaceVision(clipped).analyze(frame).distance_m is None
    result = RaceVision(replace(clipped, distance_padding_pixels=6)).analyze(frame)
    assert result.distance_m == 0
    assert result.confidence == 1
    assert "padded 6px" in result.detail


def test_padding_preserves_complete_core_and_confidence_thresholds():
    cal, frame = labelled_frame()
    assert RaceVision(cal).analyze(frame) == RaceVision(replace(cal, distance_padding_pixels=6)).analyze(frame)
    assert replace(cal, distance_padding_pixels=6).glyph_max_error == cal.glyph_max_error
    assert replace(cal, distance_padding_pixels=6).glyph_min_margin == cal.glyph_min_margin


def test_padding_never_synthesizes_missing_glyph_pixels():
    cal, frame = labelled_frame()
    frame[20:28, 75:87] = (60, 100, 140)
    result = RaceVision(replace(cal, distance_roi=(60, 24, 180, 50), distance_padding_pixels=6)).analyze(frame)
    assert result.distance_m is None


def test_padding_rejects_unanchored_exterior_components_instead_of_dropping_them():
    cal, frame = labelled_frame()
    frame[25:43, 55:59] = 255
    padded = replace(cal, distance_roi=(60, 24, 180, 50), distance_padding_pixels=6)
    result = RaceVision(padded).analyze(frame)
    assert result.distance_m is None
    assert "outside calibrated anchor" in result.detail


def test_padding_rejects_glyph_still_clipped_at_expanded_border():
    cal, frame = labelled_frame()
    padded = replace(cal, distance_roi=(60, 28, 180, 50), distance_padding_pixels=6)
    result = RaceVision(padded).analyze(frame)
    assert result.distance_m is None
    assert "remains clipped" in result.detail


def test_conflicting_core_and_padded_values_abstain(monkeypatch):
    cal, frame = labelled_frame()
    vision = RaceVision(replace(cal, distance_roi=(60, 24, 180, 50), distance_padding_pixels=6))
    results = iter([(8.0, .99, "core"), (0.0, 1.0, "padded")])
    monkeypatch.setattr(vision, "_match_distance_components", lambda _: next(results))
    result = vision.analyze(frame)
    assert result.distance_m is None
    assert "disagree" in result.detail


def test_padding_keeps_non_gameplay_distance_unavailable():
    cal, frame = labelled_frame()
    cal.states.clear()
    cal.add_state_sample(frame, "menu", [(210, 4, 226, 15)], source="synthetic menu marker")
    result = RaceVision(replace(cal, distance_padding_pixels=6)).analyze(frame)
    assert result.state == "menu" and result.distance_m is None


@pytest.mark.parametrize("value", [-1, 17, True, 2.5, None, "6"])
def test_padding_is_strictly_bounded_native_pixels(value):
    with pytest.raises(ValueError, match="padding"):
        RaceCalibration(distance_padding_pixels=value)


def test_padding_serializes_and_legacy_default_remains_zero(tmp_path):
    cal, frame = labelled_frame()
    original = tmp_path/"original.json"
    cal.save(original)
    assert "distance_padding_pixels" not in original.read_text()
    assert RaceCalibration.load(original).distance_padding_pixels == 0
    padded = replace(cal, distance_roi=(60, 24, 180, 50), distance_padding_pixels=6)
    target = tmp_path/"padded.json"
    padded.save(target)
    restored = RaceCalibration.load(target)
    assert restored.distance_padding_pixels == 6
    assert RaceVision(restored).analyze(frame).distance_m == 0
