from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import pytest

from dawn_rl.race_vision import (
    GlyphTemplate, ProgressReward, RaceCalibration, RaceReading, RaceVision,
    ResetPlanner, RewardUnavailable, build_archived_calibration,
)


def reading(distance=0, state="gameplay", confidence=1):
    return RaceReading(state, distance, confidence, "crash" if state == "terminal" else None)


@pytest.fixture
def simple_calibration():
    # A small explicit image fixture with fixed UI patches and labelled glyphs.
    cal = RaceCalibration(width=240, height=108, distance_roi=(60, 15, 180, 50))
    image = Image.new("RGB", (240, 108), (60, 100, 140))
    draw = ImageDraw.Draw(image)
    draw.rectangle((210, 4, 225, 14), fill=(255, 150, 0))
    draw.rectangle((75, 20, 86, 44), fill="white")
    draw.rectangle((78, 23, 83, 41), fill=(60, 100, 140))
    # Stylized connected m, shorter than the numeral; explicitly labelled.
    draw.rectangle((95, 30, 97, 44), fill="white")
    draw.rectangle((95, 30, 110, 33), fill="white")
    draw.rectangle((102, 30, 104, 44), fill="white")
    draw.rectangle((108, 30, 110, 44), fill="white")
    array = np.asarray(image).copy()
    cal.add_distance_sample(array, "0m", source="synthetic unit-test fixture")
    cal.add_state_sample(array, "gameplay", [(210, 4, 226, 15)], source="synthetic unit-test fixture")
    return cal, array


def test_labelled_distance_and_resolution_contract(simple_calibration):
    cal, frame = simple_calibration
    result = RaceVision(cal).analyze(frame)
    assert result.state == "gameplay"
    assert result.distance_m == 0
    assert result.confidence == 1
    with pytest.raises(ValueError, match="calibrated shape"):
        RaceVision(cal).analyze(frame[::2, ::2])
    with pytest.raises(ValueError, match="calibrated shape"):
        RaceVision(cal).analyze(frame.astype(np.float32))


def test_unknown_screen_and_unreadable_glyphs_fail_closed(simple_calibration):
    cal, frame = simple_calibration
    vision = RaceVision(cal)
    no_ui = frame.copy()
    no_ui[4:15, 210:226] = 0
    assert vision.analyze(no_ui).state == "unknown"
    hidden_digits = frame.copy()
    hidden_digits[15:50, 60:180] = 0
    output = vision.analyze(hidden_digits)
    assert output.state == "gameplay" and output.distance_m is None
    assert output.confidence == 0


def test_ambiguous_screen_templates_fail_closed(simple_calibration):
    cal, frame = simple_calibration
    cal.add_state_sample(frame, "menu", [(210, 4, 226, 15)], source="ambiguous fixture")
    cal.add_state_sample(frame, "paused", [(210, 4, 226, 15)], source="ambiguous fixture")
    result = RaceVision(cal).analyze(frame)
    assert result.state == "unknown" and result.distance_m is None


def test_ambiguous_digit_templates_fail_closed(simple_calibration):
    cal, frame = simple_calibration
    zero = next(g for g in cal.glyphs if g.character == "0")
    cal.glyphs.append(GlyphTemplate("8", zero.mask, zero.aspect))
    result = RaceVision(cal).analyze(frame)
    assert result.distance_m is None and "ambiguous" in result.detail


def test_glyph_cache_observes_replaced_appended_and_removed_templates(simple_calibration):
    cal, frame = simple_calibration
    vision = RaceVision(cal)
    assert vision.analyze(frame).distance_m == 0
    zero = cal.glyphs[0]
    cal.glyphs[0] = GlyphTemplate("8", zero.mask, zero.aspect)
    assert vision.analyze(frame).distance_m == 8
    cal.glyphs.append(zero)
    assert vision.analyze(frame).distance_m is None  # Two identical masks with different labels.
    cal.glyphs = [zero, cal.glyphs[1]]
    assert vision.analyze(frame).distance_m == 0
    cal.glyphs.reverse()
    assert vision.analyze(frame).distance_m == 0
    cal.glyphs.clear()
    assert vision.analyze(frame).detail == "no labelled distance glyphs"


def test_batched_glyph_scores_equal_scalar_matching_at_acceptance_boundary(simple_calibration, monkeypatch):
    import math
    import dawn_rl.race_vision as module

    cal, frame = simple_calibration
    zero, suffix = cal.glyphs
    changed = zero.mask.copy()
    # One bit in the normalized mask changes the accepted score from one.
    changed[0, 0] = not changed[0, 0]
    aspect = zero.aspect * 1.01
    scalar_error = float(np.logical_xor(changed, zero.mask).sum()
                         / max(1, np.logical_or(changed, zero.mask).sum()))
    scalar_error += 0.1 * abs(math.log(aspect / zero.aspect))
    monkeypatch.setattr(module, "_components", lambda *_: [
        (0, 0, 1, 1, changed, aspect), (2, 0, 3, 1, suffix.mask, suffix.aspect),
    ])
    # Keep multiple masks per character to exercise minimum-score selection.
    rng = np.random.default_rng(7)
    for _ in range(40):
        cal.glyphs.append(GlyphTemplate("0", rng.random(zero.mask.shape) > 0.5, zero.aspect))
    cal.glyph_max_error = scalar_error
    vision = RaceVision(cal)
    accepted = vision.analyze(frame)
    assert accepted.distance_m == 0
    assert accepted.confidence == 1.0 - scalar_error
    cal.glyph_max_error = np.nextafter(scalar_error, -np.inf)
    assert vision.analyze(frame).distance_m is None


def test_non_gameplay_never_leaks_visible_distance(simple_calibration):
    cal, frame = simple_calibration
    cal.states.clear()
    cal.add_state_sample(frame, "paused", [(210, 4, 226, 15)], source="synthetic pause marker")
    result = RaceVision(cal).analyze(frame)
    assert result.state == "paused" and result.distance_m is None


def test_terminal_without_distance_is_explicit(simple_calibration):
    cal, frame = simple_calibration
    # The terminal marker may coexist with unchanged gameplay HUD anchors.
    cal.add_state_sample(frame, "terminal", [(210, 4, 226, 15)], source="synthetic terminal marker", terminal_reason="out_of_fuel")
    frame[15:50, 60:180] = 0
    result = RaceVision(cal).analyze(frame)
    assert result.state == "terminal"
    assert result.terminal_reason == "out_of_fuel"
    assert result.distance_m is None
    assert result.confidence == 0 and result.state_confidence == 1


@pytest.mark.parametrize("ready_first", [False, True])
def test_ready_revive_template_overrides_better_obscured_body_match(simple_calibration, ready_first):
    cal, frame = simple_calibration
    variants = [("revive_prompt", (210, 4, 226, 15)),
                ("revive_prompt_obscured", (10, 70, 50, 100))]
    for reason, roi in variants if ready_first else reversed(variants):
        cal.add_state_sample(frame, "terminal", [roi], source="synthetic revive fixture",
                             terminal_reason=reason)
    # The body matches exactly while the ready heading/control has a small,
    # still-accepted difference. Priority must not depend on order or score.
    frame[4:15, 210:226] = (250, 145, 5)
    result = RaceVision(cal).analyze(frame)
    assert result.state == "terminal" and result.terminal_reason == "revive_prompt"
    assert result.state_confidence == pytest.approx(1 - 5 / 255)


def test_obscured_revive_is_terminal_without_imputed_distance_or_changed_penalty(simple_calibration):
    cal, frame = simple_calibration
    cal.add_state_sample(frame, "terminal", [(210, 4, 226, 15)],
                         source="synthetic ready fixture", terminal_reason="revive_prompt")
    cal.add_state_sample(frame, "terminal", [(10, 70, 50, 100)],
                         source="synthetic obscured fixture", terminal_reason="revive_prompt_obscured")
    frame[4:15, 210:226] = 0
    frame[15:50, 60:180] = 0
    result = RaceVision(cal).analyze(frame)
    assert result.state == "terminal" and result.terminal_reason == "revive_prompt_obscured"
    assert result.distance_m is None and result.state_confidence == 1
    reward = ProgressReward(distance_scale=.1, terminal_penalty=-5)
    reward.reset(reading(10), 1)
    assert reward.advance(result, 1.1) == -5 and reward.distance_m == 10


def test_ready_revive_priority_does_not_resolve_conflicting_screen_classes(simple_calibration):
    cal, frame = simple_calibration
    for state, reason in [("terminal", "revive_prompt"),
                          ("terminal", "revive_prompt_obscured"), ("paused", None)]:
        cal.add_state_sample(frame, state, [(210, 4, 226, 15)],
                             source="conflicting fixture", terminal_reason=reason)
    assert RaceVision(cal).analyze(frame).state == "unknown"


def test_terminal_state_confidence_cannot_promote_uncertain_distance(simple_calibration, monkeypatch):
    cal, frame = simple_calibration
    cal.add_state_sample(frame, "terminal", [(210, 4, 226, 15)],
                         source="synthetic terminal marker", terminal_reason="out_of_fuel")
    vision = RaceVision(cal)
    monkeypatch.setattr(vision, "_distance", lambda _: (12.0, 0.8, "uncertain glyph fixture"))
    result = vision.analyze(frame)
    assert result.confidence == 0.8 and result.state_confidence == 1
    reward = ProgressReward(terminal_penalty=-5)
    reward.reset(reading(10), 1.0)
    assert reward.advance(result, 1.05) == -5
    assert reward.distance_m == 10 and reward.finished


def test_vehicle_calibration_handles_trophy_truck_hud_and_paused_state():
    from pathlib import Path

    root = Path(__file__).parents[1]
    calibration = RaceCalibration.load(root / "configs/calibrations/hcr1-1200x540-v9-trophy-truck.json")
    evidence = Path("/tmp/dawn-rl-test-subagent-emulator-5556")
    frame_path = evidence / "native-baseline-end.png"
    if not frame_path.is_file():
        pytest.skip("isolated Trophy Truck evidence is not present")
    vision = RaceVision(calibration)
    paused = vision.analyze(np.asarray(Image.open(frame_path).convert("RGB"), dtype=np.uint8))
    assert paused.state == "paused"
    assert paused.distance_m is None
    assert paused.state_confidence >= 0.99
    for name, expected in (("native-baseline-start.png", 0.0),
                           ("native-baseline-mid.png", 16.0),
                           ("native-stock-ocr-27m.png", 27.0)):
        reading = vision.analyze(np.asarray(Image.open(evidence / name).convert("RGB"), dtype=np.uint8))
        assert reading.state == "gameplay"
        assert reading.distance_m == expected
        assert reading.state_confidence >= 0.99


def test_trophy_truck_1711_lifecycle_and_missing_anchors():
    from dawn_rl.live_cli import read_configuration

    root = Path(__file__).parents[1]
    config = read_configuration(root / "configs/hcr-live-10hz-trophy-truck-1711.json")
    vision = RaceVision(RaceCalibration.load(root / config["race_calibration"]))
    # Each tile retains the original HUD pixels at native capture coordinates.
    with Image.open(Path(__file__).with_name("hcr1_1711_patches.png")) as image:
        tiles = np.split(np.array(image), 15)
    expected = [
        ("menu", None, None),  # Trophy Truck
        ("menu", None, None),  # Countryside
        ("menu", None, None),  # Tune
        ("gameplay", 0, None),
        ("gameplay", 239, None),
        ("paused", None, None),
        ("terminal", None, "revive_prompt"),
        ("terminal", None, "driver_down"),
        ("terminal", None, "out_of_fuel"),
        ("bonus", None, None),
        ("terminal", None, "terminal"),  # Driver down and out of fuel
        ("terminal", None, "driver_down"),  # Record crown
        ("terminal", None, "out_of_fuel"),  # Dark terrain behind the result
        ("terminal", None, "driver_down"),  # Dark terrain behind the arrow
        ("terminal", None, "out_of_fuel"),  # Sky behind title, dirt behind gem
    ]
    for frame, target in zip(tiles, expected, strict=True):
        result = vision.analyze(frame)
        assert (result.state, result.distance_m, result.terminal_reason) == target
        assert result.state_confidence >= 0.9

    # The result card can span the boundary between terrain and sky.
    driver_down = tiles[13].copy()
    driver_down[127:170, 647:685] = tiles[7][127:170, 647:685]
    # The opposite combination occurs with a sky-backed title and a dark distance arrow.
    sky_title = next(t.patches[0] for t in vision.calibration.states if t.terminal_reason == 'driver_down')
    mixed = tiles[13].copy()
    mixed[29:84, 710:995] = np.asarray(Image.fromarray(sky_title.pixels).resize(
        (285, 55), Image.Resampling.NEAREST))
    for frame in (driver_down, mixed):
        result = vision.analyze(frame)
        assert (result.state, result.terminal_reason) == ('terminal', 'driver_down')
        assert result.state_confidence >= .9 and result.distance_m is None
        for left, top, right, bottom in [(710, 29, 995, 84), (647, 127, 685, 170)]:
            missing = frame.copy()
            missing[top:bottom, left:right] = 0
            assert vision.analyze(missing).state == 'unknown'

    # At the 1,087 m bridge, dirt backs the title while sky backs the gem.
    bridge = tiles[12].copy()
    bridge[174:214, 648:683] = tiles[8][174:214, 648:683]
    result = vision.analyze(bridge)
    assert (result.state, result.terminal_reason) == ('terminal', 'out_of_fuel')
    assert result.state_confidence >= .9 and result.distance_m is None
    for left, top, right, bottom in [(726, 28, 978, 81), (648, 174, 683, 214)]:
        missing = bridge.copy()
        missing[top:bottom, left:right] = 0
        assert vision.analyze(missing).state == 'unknown'

    for index, box in [(0, (830, 402, 970, 480)), (4, (110, 0, 155, 40)),
                       (7, (640, 120, 692, 173)), (9, (797, 76, 835, 114)),
                       (10, (747, 61, 975, 111)), (11, (640, 120, 692, 173)),
                       (12, (640, 168, 690, 222)), (13, (640, 120, 692, 173)),
                       (14, (648, 174, 683, 214))]:
        left, top, right, bottom = box
        tiles[index][top:bottom, left:right] = 0
        assert vision.analyze(tiles[index]).state == "unknown"


def test_calibration_round_trip_and_readiness(tmp_path, simple_calibration):
    cal, frame = simple_calibration
    path = cal.save(tmp_path / "calibration.json")
    restored = RaceCalibration.load(path)
    assert RaceVision(restored).analyze(frame) == RaceVision(cal).analyze(frame)
    assert restored.missing_digits == tuple("123456789")
    assert restored.missing_states == ("paused", "menu", "terminal", "bonus", "promotion")
    assert not restored.ready
    assert restored.labelled_samples == cal.labelled_samples


def test_bad_labels_do_not_modify_calibration(simple_calibration):
    cal, frame = simple_calibration
    count = len(cal.glyphs)
    with pytest.raises(ValueError, match="components"):
        cal.add_distance_sample(frame, "123m")
    with pytest.raises(ValueError, match="explicit travelled"):
        cal.add_distance_sample(frame, "0")
    assert len(cal.glyphs) == count


@pytest.mark.parametrize("kwargs", [
    {"width": True}, {"distance_roi": (0, 0, 3000, 10)}, {"white_threshold": 256},
    {"glyph_max_error": float("nan")}, {"glyph_min_margin": 0},
])
def test_invalid_calibration_rejected(kwargs):
    with pytest.raises(ValueError):
        RaceCalibration(**kwargs)


def test_progress_reward_forward_reverse_and_reset():
    reward = ProgressReward()
    reward.reset(reading(10), 1)
    assert reward.advance(reading(12), 1.05) == 2
    assert reward.advance(reading(11), 1.10) == -1
    assert reward.advance(reading(11), 1.15) == 0
    reward.reset(reading(0), 3)
    assert reward.advance(reading(1), 3.05) == 1


def test_terminal_penalty_once_and_missing_distance_not_imputed():
    reward = ProgressReward(terminal_penalty=-7)
    reward.reset(reading(10), 1)
    assert reward.advance(reading(None, "terminal"), 1.05) == -7
    assert reward.distance_m == 10
    with pytest.raises(RewardUnavailable, match="reset"):
        reward.advance(reading(None, "terminal"), 1.10)


def test_terminal_can_include_last_measured_progress():
    reward = ProgressReward(terminal_penalty=-5)
    reward.reset(reading(10), 1)
    assert reward.advance(reading(12, "terminal"), 1.05) == -3


@pytest.mark.parametrize("next_reading, timestamp", [
    (reading(50), 1.05), (reading(None), 1.05), (reading(None, "paused"), 1.05),
    (reading(11, confidence=0.6), 1.05), (reading(11), 1),
    (reading(11), 0.9), (reading(11), 2),
])
def test_invalid_progress_does_not_corrupt_reward_baseline(next_reading, timestamp):
    reward = ProgressReward()
    reward.reset(reading(10), 1)
    with pytest.raises(RewardUnavailable):
        reward.advance(next_reading, timestamp)
    assert reward.distance_m == 10 and reward.timestamp == 1
    assert reward.advance(reading(11), 1.05) == 1


def test_reset_requires_valid_gameplay():
    reward = ProgressReward()
    with pytest.raises(RewardUnavailable):
        reward.advance(reading(0), 1)
    with pytest.raises(RewardUnavailable):
        reward.reset(reading(None, "menu"), 1)
    with pytest.raises(RewardUnavailable):
        reward.reset(reading(0, confidence=0.1), 1)


def test_reset_planner_real_state_sequence_and_cooldown():
    planner = ResetPlanner()
    assert planner.next(reading(None, "menu"), 1).point == (1798, 730)
    assert planner.next(reading(None, "menu"), 1.1).kind == "wait"
    assert planner.next(reading(0), 1.2).kind == "ready"
    planner.begin()
    assert planner.next(reading(50), 10).point == (2234, 80)
    assert planner.next(reading(None, "paused"), 11.1).point == (1260, 470)
    assert planner.next(reading(0), 11.2).kind == "ready"


def test_reset_never_guesses_promotion_or_terminal_button():
    for state in ("promotion", "terminal", "bonus"):
        planner = ResetPlanner()
        action = planner.next(reading(None, state), 0)
        assert action.kind == "blocked" and action.point is None
    planner = ResetPlanner(terminal_restart=(1400, 900))
    assert planner.next(reading(None, "terminal"), 0).point == (1400, 900)


def test_reset_unknown_timeout_tap_budget_and_repeated_observation():
    planner = ResetPlanner(timeout_seconds=2)
    assert planner.next(reading(None, "unknown", 0), 0).kind == "wait"
    assert planner.next(reading(None, "unknown", 0), 3).kind == "blocked"
    with pytest.raises(ValueError, match="increasing"):
        planner.next(reading(0), 3)
    planner = ResetPlanner(max_taps=1)
    assert planner.next(reading(None, "menu"), 0).kind == "tap"
    assert planner.next(reading(None, "menu"), 2).kind == "blocked"


def test_archive_smoke_does_not_confuse_fuel_distance():
    # Local evidence only: this test skips on a fresh clone without proprietary
    # screenshots. Portable tests above cover the contracts and failure paths.
    root = Path(__file__).resolve().parents[1]
    archive = root / "artifacts/hcr1"
    menu = root / "artifacts/training-preflight/capture-0.png"
    required = [archive / p for p in ("gas-1000.png", "paused-calibration.png", "accelerate-smoke/before.png", "accelerate-smoke/after.png", "brake-smoke/before.png", "brake-smoke/after.png")]
    if not all(p.is_file() for p in required):
        pytest.skip("local HCR1 reference screenshots are absent")
    calibration = build_archived_calibration(archive, menu_frame=menu if menu.is_file() else None)
    vision = RaceVision(calibration)
    for relative, state, distance in [
        ("gas-1000.png", "gameplay", 28),  # Fuel HUD says62m, not28m.
        ("accelerate-smoke/before.png", "gameplay", 0),
        ("accelerate-smoke/after.png", "gameplay", 6),
        ("brake-smoke/before.png", "gameplay", 11),
        ("brake-smoke/after.png", "gameplay", 20),
        ("paused-calibration.png", "paused", None),
    ]:
        with Image.open(archive / relative) as image:
            frame = np.asarray(image.convert("RGB").resize((1200, 540), Image.Resampling.BILINEAR))
        result = vision.analyze(frame)
        assert (result.state, result.distance_m) == (state, distance)
    assert calibration.missing_digits == tuple("34579")
    assert "terminal" in calibration.missing_states
    assert not calibration.ready


def test_bonus_overlay_overrides_gameplay_and_never_reports_distance(simple_calibration):
    cal, frame = simple_calibration
    cal.add_state_sample(frame, "bonus", [(210, 4, 226, 15)], source="synthetic bonus marker")
    result = RaceVision(cal).analyze(frame)
    assert result.state == "bonus" and result.distance_m is None
    planner = ResetPlanner(bonus_dismiss=(1578, 160))
    assert planner.next(result, 0).point == (1578, 160)
    with pytest.raises(ValueError, match="non-driving"):
        RaceReading("bonus", 10, 1)
    reward = ProgressReward()
    reward.reset(reading(10), 0)
    with pytest.raises(RewardUnavailable):
        reward.advance(result, 0.05)


def obscured(*, state="gameplay", state_confidence=1):
    return RaceReading(state, None, 0, state_confidence=state_confidence)


def test_state_confidence_survives_missing_distance(simple_calibration):
    cal, frame = simple_calibration
    frame[15:50, 60:180] = 0
    result = RaceVision(cal).analyze(frame)
    assert result.distance_m is None and result.confidence == 0
    assert result.state_confidence == 1


def test_sparse_progress_is_deferred_then_awarded_once():
    reward = ProgressReward(distance_scale=0.1, missing_grace_seconds=1)
    reward.reset(reading(10), 1)
    assert reward.advance(obscured(), 1.05) == 0
    assert reward.distance_m == 10 and reward.measured_at == 1
    assert reward.deferred and reward.deferred_seconds == pytest.approx(.05)
    assert reward.advance(obscured(), 1.10) == 0
    assert reward.advance(reading(16), 1.15) == pytest.approx(.6)
    assert not reward.deferred and reward.deferred_seconds == 0
    assert reward.measured_at == 1.15
    assert reward.advance(reading(16), 1.20) == 0


def test_sparse_reverse_and_jump_bound_use_elapsed_measured_time():
    reward = ProgressReward(max_speed_mps=20, quantization_slack_m=0, missing_grace_seconds=1)
    reward.reset(reading(10), 1)
    for t in (1.05, 1.10, 1.15):
        assert reward.advance(obscured(), t) == 0
    assert reward.advance(reading(7), 1.20) == -3  # Valid over200ms, invalid over50ms.
    assert reward.advance(obscured(), 1.25) == 0
    with pytest.raises(RewardUnavailable, match="physical bound"):
        reward.advance(reading(50), 1.30)
    assert reward.distance_m == 7


def test_sparse_grace_does_not_hide_unknown_state_or_bad_cadence():
    reward = ProgressReward(missing_grace_seconds=4)
    reward.reset(reading(10), 1)
    for item in (obscured(state="unknown"), obscured(state_confidence=.2)):
        with pytest.raises(RewardUnavailable, match="high-confidence"):
            reward.advance(item, 1.05)
    with pytest.raises(RewardUnavailable, match="too far"):
        reward.advance(obscured(), 1.4)
    assert reward.timestamp == 1 and not reward.deferred


@pytest.mark.parametrize("next_reading", [obscured(), reading(12)])
def test_sparse_grace_deadline_applies_even_if_distance_returns_late(next_reading):
    reward = ProgressReward(missing_grace_seconds=.15)
    reward.reset(reading(10), 1)
    assert reward.advance(obscured(), 1.10) == 0
    with pytest.raises(RewardUnavailable, match="grace"):
        reward.advance(next_reading, 1.20)
    assert reward.distance_m == 10 and reward.measured_at == 1


def test_sparse_terminal_hidden_distance_never_invents_progress():
    reward = ProgressReward(missing_grace_seconds=1, terminal_penalty=-5)
    reward.reset(reading(10), 1)
    assert reward.advance(obscured(), 1.05) == 0
    assert reward.advance(RaceReading("terminal", None, 1, "crash"), 1.10) == -5
    assert reward.distance_m == 10 and reward.finished
    with pytest.raises(RewardUnavailable):
        reward.advance(reading(12, "terminal"), 1.15)


def test_sparse_terminal_with_trusted_measurement_catches_up_once():
    reward = ProgressReward(missing_grace_seconds=1, terminal_penalty=-5)
    reward.reset(reading(10), 1)
    assert reward.advance(obscured(), 1.05) == 0
    assert reward.advance(reading(12, "terminal"), 1.10) == -3


def test_sparse_mode_keeps_low_confidence_distance_unmeasured():
    reward = ProgressReward(missing_grace_seconds=1)
    reward.reset(reading(10), 1)
    assert reward.advance(RaceReading("gameplay", 1000, .1, state_confidence=1), 1.05) == 0
    assert reward.distance_m == 10
    assert reward.advance(reading(12), 1.10) == 2


def test_default_reward_remains_strict_for_occlusion():
    reward = ProgressReward()
    reward.reset(reading(10), 1)
    with pytest.raises(RewardUnavailable, match="unreadable"):
        reward.advance(obscured(), 1.05)


@pytest.mark.parametrize("confidence", [-1, 2, float("nan")])
def test_invalid_state_confidence_rejected(confidence):
    with pytest.raises(ValueError, match="state_confidence"):
        RaceReading("gameplay", None, 0, state_confidence=confidence)


def test_reward_reset_checks_screen_confidence_separately():
    with pytest.raises(RewardUnavailable, match="high-confidence"):
        ProgressReward().reset(RaceReading("gameplay", 0, 1, state_confidence=.2), 0)
