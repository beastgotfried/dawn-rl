"""NumPy-only cropped visual-pose experiment. No screen gate, device, or reward IO.

Coordinates: 1200 x 540; angle positive nose-up, semantic front/rear retained.
This estimates image geometry, never contact force, balance reward, or rotation rate.
"""
from __future__ import annotations
import numpy as np

VERSION = 'offline-pose-v2-20261122'
# Fixed Hill Climber viewport search region; other layouts must abstain upstream.
SCENE = (64, 90, 600, 386)
_COS = np.cos(np.arange(20) * (2 * np.pi / 20))
_SIN = np.sin(np.arange(20) * (2 * np.pi / 20))
_AXIAL_OFFSETS = np.tile(np.linspace(.26, .50, 9), 9)
_NORMAL_OFFSETS = np.repeat(np.linspace(.13, .34, 9), 9)
_RADIUS_FACTORS = np.linspace(.105, .165, 5)
_HYPOTHESIS_SIDES = np.array([[-1, -1], [1, -1], [-1, 1], [1, 1]])
_dx, _dy, _dr = np.meshgrid(np.arange(-2, 3), np.arange(-2, 3), [-1., 0., 1.], indexing='ij')
_REFINE_OFFSETS = np.column_stack([_dx.ravel(), _dy.ravel()])
_REFINE_RADII = _dr.ravel()
del _dx, _dy, _dr


def _close(mask):
    p = np.pad(mask, 1)
    d = np.zeros_like(mask)
    for dy in range(3):
        for dx in range(3):
            d |= p[dy:dy + mask.shape[0], dx:dx + mask.shape[1]]
    p = np.pad(d, 1)
    e = np.ones_like(mask)
    for dy in range(3):
        for dx in range(3):
            e &= p[dy:dy + mask.shape[0], dx:dx + mask.shape[1]]
    return e


def _largest_component(mask):
    """Run-length union-find avoids per-pixel Python and external dependencies."""
    padded = np.pad(mask, ((0, 0), (1, 1)))
    changes = padded[:, 1:] != padded[:, :-1]
    rows, cols = np.nonzero(changes)
    parent = [0]
    areas = [0]
    runs = []
    previous = []
    current = []
    previous_y = -2
    def root(n):
        while parent[n] != n:
            parent[n] = parent[parent[n]]
            n = parent[n]
        return n
    # Every row begins/ends with the padded false pixel, so transition pairs
    # are runs. Iterate those directly instead of allocating two arrays/row.
    for row, start, stop in zip(rows[::2], cols[::2], cols[1::2]):
        y, start, stop = int(row), int(start), int(stop)
        if y != previous_y:
            previous = current if y == previous_y + 1 else []
            current = []
            previous_y = y
        matches = [root(label) for a, b, label in previous if a <= stop and b >= start]
        if matches:
            label = min(matches)
            for other in matches:
                if other != label:
                    parent[other] = label
        else:
            label = len(parent); parent.append(label); areas.append(0)
        areas[label] += stop - start
        current.append((start, stop, label)); runs.append((y, start, stop, label))
    if not runs:
        return None
    totals = [0] * len(parent)
    for i, area in enumerate(areas):
        totals[root(i)] += area
    winner = int(np.argmax(totals))
    selected = np.array([(y, a, b) for y, a, b, label in runs if root(label) == winner])
    sizes = selected[:, 2] - selected[:, 1]
    starts = np.cumsum(sizes) - sizes
    xx = np.arange(sizes.sum()) + np.repeat(selected[:, 1] - starts, sizes)
    yy = np.repeat(selected[:, 0], sizes)
    return xx, yy


def _wheel_search(mask, origin, center, axis, normal, body_length, sides):
    """Batch identical wheel searches without changing sample or tie order."""
    offsets_a = _AXIAL_OFFSETS[None, :, None] * body_length * sides[:, 0, None, None]
    offsets_n = _NORMAL_OFFSETS[None, :, None] * body_length * sides[:, 1, None, None]
    candidates = center + offsets_a * axis + offsets_n * normal
    radii_unique = _RADIUS_FACTORS * body_length
    h, w = mask.shape
    xy = (candidates - origin) / 2
    rr = radii_unique / 2
    def initial_sample(scale):
        # Preserve arithmetic and candidate/radius tie order; reuse identical
        # radius-ray products instead of recomputing them for every center.
        xx = np.rint(xy[..., 0, None, None] + (rr[:, None] * _COS * scale)).astype(np.intp)
        yy = np.rint(xy[..., 1, None, None] + (rr[:, None] * _SIN * scale)).astype(np.intp)
        valid = (xx >= 0) & (xx < w) & (yy >= 0) & (yy < h)
        yy *= w
        yy += xx
        return (np.take(mask, yy, mode='clip') & valid).mean(axis=-1)
    initial_ring = .5 * (initial_sample(.74) + initial_sample(.94))
    initial_outside = initial_sample(1.20)
    initial_score = (initial_ring - .55 * initial_outside).reshape(len(sides), -1)
    initial_indices = np.argmax(initial_score, axis=1)
    batch = np.arange(len(sides))
    # Refinement has25unique centers and3radii. The old flattened ordering
    # repeats each center three times, then repeats the radius triplet25times.
    candidates = candidates[batch, initial_indices // len(_RADIUS_FACTORS), None, :] + _REFINE_OFFSETS[::3]
    radii = np.maximum(5., radii_unique[initial_indices % len(_RADIUS_FACTORS), None] + _REFINE_RADII[:3])
    xy = (candidates - origin) / 2
    rr = radii / 2
    def refined_sample(scale):
        xx = np.rint(xy[..., 0, None, None] + (rr[:, None, :, None] * _COS * scale)).astype(np.intp)
        yy = np.rint(xy[..., 1, None, None] + (rr[:, None, :, None] * _SIN * scale)).astype(np.intp)
        valid = (xx >= 0) & (xx < w) & (yy >= 0) & (yy < h)
        yy *= w
        yy += xx
        return (np.take(mask, yy, mode='clip') & valid).mean(axis=-1).reshape(len(sides), -1)
    ring = .5 * (refined_sample(.74) + refined_sample(.94))
    outside = refined_sample(1.20)
    score = ring - .55 * outside
    indices = np.argmax(score, axis=1)
    return [{'center': candidates[i, j // 3].tolist(), 'radius_px': float(radii[i, j % 3]),
             'ring_support': float(ring[i, j]), 'outside_neutral_fraction': float(outside[i, j]),
             'score': float(score[i, j]), 'body_axial_side': int(sides[i, 0]),
             'body_normal_side': int(sides[i, 1])} for i, j in enumerate(indices)]


def _wheel_hypothesis(mask, origin, center, axis, normal, body_length, axial_sign, side):
    """Single-search compatibility helper; production batches all four sides."""
    return _wheel_search(mask, origin, center, axis, normal, body_length,
                         np.array([[axial_sign, side]]))[0]


def estimate(rgb, known_gameplay=True):
    """Estimate image-only fixed-sprite pose. known_gameplay must come from caller's gate.

    Input must already be normalized uint8 RGB at1200x540. Geometry uncertainty
    fields are heuristic pixel/degree tolerances, not calibrated confidence intervals.
    """
    out = {'pose_accepted': False, 'body_angle_deg': None, 'body_axis_endpoints': None,
           'wheel_centers': None, 'ground': None, 'rotation_rate_deg_s': None,
           'confidence_is_calibrated': False, 'version': VERSION,
           'uncertainty_disclosure': 'Heuristic tolerances, not measured error bounds or probabilities'}
    if not known_gameplay:
        return {**out, 'reason': 'Caller has not established gameplay'}
    if not isinstance(rgb, np.ndarray) or rgb.shape != (540, 1200, 3) or rgb.dtype != np.uint8:
        return {**out, 'reason': 'Expected normalized uint8 RGB1200x540'}
    x0, y0, x1, y1 = SCENE
    crop = rgb[y0:y1:2, x0:x1:2]
    r, g, b = [crop[:, :, k].astype(np.uint16) for k in range(3)]
    red = (r > 90) & (r * 5 > g * 8) & (r * 2 > b * 3)
    component = _largest_component(_close(red))
    if component is None:
        return {**out, 'reason': 'No red body component'}
    xx, yy = component
    points = np.column_stack([xx * 2 + x0, yy * 2 + y0]).astype(float)
    center = points.mean(axis=0)
    centered = points - center
    cov = centered.T @ centered / max(len(points) - 1, 1)
    values, vectors = np.linalg.eigh(cov)
    axis = vectors[:, -1]
    if axis[0] < 0: axis = -axis
    projections = centered @ axis
    bounds = np.percentile(projections, [2, 98])
    length = float(bounds[1] - bounds[0])
    ratio = float(values[-1] / max(values[0], 1))
    body_area = len(points) * 4
    out['body_component'] = {'center': center.tolist(), 'length_px': length,
                             'area_px_approx': body_area, 'pca_axis_ratio': ratio,
                             'bbox': [int(points[:,0].min()),int(points[:,1].min()),int(points[:,0].max()),int(points[:,1].max())]}
    if (xx.min() <= 1 or yy.min() <= 1 or xx.max() >= crop.shape[1]-2 or yy.max() >= crop.shape[0]-2):
        return {**out, 'reason': 'Body component clipped by supported scene region'}
    if not (900 <= body_area <= 20000 and 80 <= length <= 300 and ratio >= 3):
        return {**out, 'reason': 'Body shape outside supported fixed-sprite range'}
    neutral = (r > 60) & (r < 185) & ((np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)) < 60) & (b + 10 >= r)
    normal = np.array([-axis[1], axis[0]])
    origin = np.array([x0, y0], dtype=float)
    hypotheses = _wheel_search(neutral, origin, center, axis, normal, length, _HYPOTHESIS_SIDES)
    sides = {}
    for side in (-1, 1):
        wheels = [w for w in hypotheses if w['body_normal_side'] == side]
        strong = [w for w in wheels if w['score'] >= .62 and w['ring_support'] >= .72]
        sides[side] = {'all': wheels, 'strong': strong, 'score': sum(w['score'] for w in strong)}
    winner = max(sides, key=lambda s: sides[s]['score']); opposite = -winner
    out['wheel_hypotheses'] = hypotheses
    if not sides[winner]['strong'] or sides[winner]['score'] < sides[opposite]['score'] + .35:
        return {**out, 'reason': 'Insufficient unambiguous wheel-side evidence'}
    semantic_axis = axis * winner
    angle = float(np.degrees(np.arctan2(-semantic_axis[1], semantic_axis[0])))
    wheels = sorted(sides[winner]['strong'], key=lambda w: np.dot(w['center'], semantic_axis))
    for wheel in wheels:
        wheel['identity'] = 'front' if np.dot(np.asarray(wheel['center'])-center, semantic_axis) > 0 else 'rear'
        wheel['position_uncertainty_px_heuristic'] = max(3., length * .025)
    out.update(pose_accepted=True, body_angle_deg=angle,
               body_axis_endpoints=[(center-semantic_axis*length/2).tolist(),(center+semantic_axis*length/2).tolist()],
               wheel_centers=wheels, complete_wheel_pair=len(wheels)==2,
               angle_uncertainty_deg_heuristic=4. if len(wheels)==2 else 7.,
               semantic_direction_method='Circular wheel evidence relative to body and fixed sprite chirality',
               reason='Accepted image geometry; no contact or reward inference')
    return out
