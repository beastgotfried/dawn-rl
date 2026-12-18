from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from dawn_rl.emulator_proto import Image as WireImage, ImageFormat, RGB888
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
