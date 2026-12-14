"""The barrier refinement must preserve existing perception tasks and split identity."""
from pathlib import Path

import numpy as np
import pytest
import torch

from dawn_rl.subway.perception import load_perception_checkpoint, train_perception
from test_subway_perception import _dataset


def test_refine_only_barriers_and_replay_from_pixels(tmp_path: Path):
    ds = tmp_path / 'demo.npz'
    data = _dataset(ds)
    first, refined = tmp_path / 'first.pt', tmp_path / 'refined.pt'
    train_perception(ds, output_checkpoint=first, epochs=1)
    train_perception(ds, output_checkpoint=refined, refine_barriers_from=first, epochs=2)
    base, base_meta = load_perception_checkpoint(first)
    model, meta = load_perception_checkpoint(refined)
    assert base_meta['split'] == meta['split']
    assert meta['training']['barrier_refinement'] is True
    pixels = torch.from_numpy(data['screens'][:5])
    with torch.inference_mode():
        a, b = base(pixels), model(pixels)
    for key in ('lane_logits', 'ramp_logits', 'roof_logits'):
        assert torch.equal(a[key], b[key])
    assert torch.equal(a['grid_logits'][..., [0, 3]], b['grid_logits'][..., [0, 3]])
    assert not torch.equal(a['grid_logits'][..., 1:3], b['grid_logits'][..., 1:3])
    assert torch.isfinite(b['grid_logits']).all()
    assert b['grid_logits'].shape == (5, 3, 6, 4)


def test_refinement_rejects_mismatched_training_recording(tmp_path: Path):
    ds = tmp_path / 'demo.npz'
    data = _dataset(ds)
    first = tmp_path / 'first.pt'
    train_perception(ds, output_checkpoint=first, epochs=1)
    data['screens'][0] = 100
    np.savez(ds, **data)
    with pytest.raises(ValueError, match='split'):
        train_perception(ds, output_checkpoint=tmp_path / 'new.pt', refine_barriers_from=first, epochs=1)
