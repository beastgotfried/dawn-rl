from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from dawn_rl.emulator_proto import Image as WireImage, ImageFormat, RGB888
from dawn_rl.emulator_stream import EmulatorStreamConfig, expected_stream_geometry, native_touch_point
from dawn_rl.live_cli import read_configuration
from dawn_rl.stream_frames import ClockSample
from scripts.prepare_trophy_session import session_profile


ROOT = Path(__file__).parents[1]


def frames(tile, rotation):
    with Image.open(ROOT / 'tests/hcr1_1711_patches.png') as sheet:
        pixels = np.array(sheet.crop((0, tile * 540, 1200, (tile + 1) * 540)))
    if rotation == 0:
        pixels = np.rot90(pixels, -1)
    height, width = pixels.shape[:2]
    fmt = ImageFormat(format=RGB888, width=width, height=height)
    fmt.rotation.rotation = rotation
    for seq in range(3):
        yield WireImage(format=fmt, image=pixels.tobytes(), seq=seq,
                        timestampUs=1_000_000_000 + seq * 16000)


@pytest.fixture
def profile(monkeypatch):
    monkeypatch.chdir(ROOT)
    clock = (ClockSample(1000 + t, 10 + t, 10 + t) for t in (0, .003, .019, .035))
    monkeypatch.setattr(ClockSample, 'now', staticmethod(lambda: next(clock)))
    return read_configuration(ROOT / 'configs/hcr-live-10hz-trophy-truck-1711.json')


@pytest.mark.parametrize('variant', ['1711', 'gru', 'memory'])
def test_landscape_profiles_keep_native_pedals_and_use_unrotated_frames(variant):
    profile = read_configuration(ROOT / f'configs/hcr-live-10hz-trophy-truck-{variant}.json')
    config = EmulatorStreamConfig(**profile['transport'])
    assert expected_stream_geometry(config) == (1200, 540, 1)
    assert config.rotate_quarter_turns == 0
    assert (config.display_width, config.display_height) == (2400, 1080)
    assert native_touch_point(config, *config.accelerate) == (199, 2140)
    assert native_touch_point(config, *config.brake_reverse) == (199, 388)
    assert profile['controls']['start'] == [1800, 880]


@pytest.mark.parametrize('rotation', [0, 1])
def test_session_cli_preserves_memory_model_and_input_mapping(profile, tmp_path, monkeypatch, rotation):
    import json
    import sys
    from contextlib import nullcontext
    from types import SimpleNamespace
    from scripts import prepare_trophy_session

    grpc = pytest.importorskip('grpc')
    selected = ROOT / 'configs/hcr-live-10hz-trophy-truck-memory.json'
    expected = read_configuration(selected)
    auth = tmp_path / 'auth'
    auth.write_text('local-test-only')
    output = tmp_path / 'session.json'
    monkeypatch.setattr(sys, 'argv', ['probe', '--config', str(selected), '--authorization-file', str(auth),
                                      '--output', str(output)])
    channel = SimpleNamespace(unary_stream=lambda *a, **k: lambda *a, **k: frames(7, rotation))
    monkeypatch.setattr(grpc, 'insecure_channel', lambda endpoint: nullcontext(channel))
    prepare_trophy_session.main()
    expected['transport'].update(expected_rotation=rotation, rotate_quarter_turns=1 - rotation)
    assert json.loads(output.read_text()) == expected


@pytest.mark.parametrize('rotation', [0, 1])
def test_stopped_source_selects_only_decoder_orientation(profile, rotation):
    original = profile['transport'].copy()
    result = session_profile(profile, frames(7, rotation))
    assert result['transport'] == dict(original, expected_rotation=rotation,
                                      rotate_quarter_turns=1 - rotation)
    assert profile['transport'] == original
    assert result['controls']['start_regular'] is None


@pytest.mark.parametrize('problem', ['rotation', 'geometry', 'short', 'unknown', 'gameplay', 'stale',
                                     'skipped', 'transition', 'unsupported'])
def test_unsafe_probe_cannot_produce_a_profile(profile, problem):
    messages = list(frames(3 if problem == 'gameplay' else 7, 1))
    if problem == 'rotation':
        messages[-1].format.rotation.rotation = 0
    elif problem == 'geometry':
        messages[0].format.width = 243
    elif problem == 'short':
        messages.pop()
    elif problem == 'unknown':
        messages[-1].image = bytes(len(messages[-1].image))
    elif problem == 'stale':
        messages[0].timestampUs -= 100000
    elif problem == 'skipped':
        messages[-1].seq += 1
    elif problem == 'transition':
        messages[-1] = list(frames(5, 1))[-1]
    elif problem == 'unsupported':
        messages[0].format.rotation.rotation = 2
    with pytest.raises(ValueError):
        session_profile(profile, messages)
