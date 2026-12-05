"""NumPy-only cropped visual-pose experiment. No screen gate, device, or reward IO.

Coordinates: 1200 x 540; angle positive nose-up, semantic front/rear retained.
This estimates image geometry, never contact force, balance reward, or rotation rate.
"""
from __future__ import annotations
import numpy as np

try:
    import cv2 as _cv2
    _cv2.setNumThreads(1)
except ImportError:  # pragma: no cover - optional fast extra
    _cv2 = None

VERSION = 'offline-pose-v2-20261122'
# Fixed Hill Climber viewport search region; other layouts must abstain upstream.
SCENE = (64, 90, 600, 386)
GROUND_SCENE = (64, 90, 900, 440)
_GROUND_HUD_TOP_Y = 370.0
_KERNEL_3X3 = np.ones((3, 3), dtype=np.uint8)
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
    if _cv2 is not None:
        return _cv2.morphologyEx(
            mask.astype(np.uint8), _cv2.MORPH_CLOSE, _KERNEL_3X3,
            borderType=_cv2.BORDER_CONSTANT, borderValue=0,
        ).astype(bool)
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
    """Connected-component extraction using OpenCV C++ when available, else run-length union-find."""
    if _cv2 is not None:
        n, labels, stats, _ = _cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        if n <= 1:
            return None
        winner = 1 + int(np.argmax(stats[1:, _cv2.CC_STAT_AREA]))
        yy, xx = np.nonzero(labels == winner)
        return xx, yy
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
    mask_flat = mask.reshape(-1)
    xy = (candidates - origin) / 2
    rr = radii_unique / 2
    x0 = xy[..., 0, None, None]
    y0 = xy[..., 1, None, None]
    rc = rr[:, None] * _COS
    rs = rr[:, None] * _SIN

    def initial_sample(scale):
        xx = np.rint(x0 + (rc * scale)).astype(np.intp)
        yy = np.rint(y0 + (rs * scale)).astype(np.intp)
        valid = (xx >= 0) & (xx < w) & (yy >= 0) & (yy < h)
        idx = np.clip(yy * w + xx, 0, mask_flat.size - 1)
        return (mask_flat[idx] & valid).mean(axis=-1)

    initial_ring = .5 * (initial_sample(.74) + initial_sample(.94))
    initial_outside = initial_sample(1.20)
    initial_score = (initial_ring - .55 * initial_outside).reshape(len(sides), -1)
    initial_indices = np.argmax(initial_score, axis=1)
    batch = np.arange(len(sides))
    candidates = candidates[batch, initial_indices // len(_RADIUS_FACTORS), None, :] + _REFINE_OFFSETS[::3]
    radii = np.maximum(5., radii_unique[initial_indices % len(_RADIUS_FACTORS), None] + _REFINE_RADII[:3])
    xy = (candidates - origin) / 2
    rr = radii / 2
    rx0 = xy[..., 0, None, None]
    ry0 = xy[..., 1, None, None]
    rrc = rr[:, None, :, None] * _COS
    rrs = rr[:, None, :, None] * _SIN

    def refined_sample(scale):
        xx = np.rint(rx0 + (rrc * scale)).astype(np.intp)
        yy = np.rint(ry0 + (rrs * scale)).astype(np.intp)
        valid = (xx >= 0) & (xx < w) & (yy >= 0) & (yy < h)
        idx = np.clip(yy * w + xx, 0, mask_flat.size - 1)
        return (mask_flat[idx] & valid).mean(axis=-1).reshape(len(sides), -1)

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


def estimate_ground(rgb, pose):
    """Estimate image-only terrain profile, wheel clearance, and slope lookahead.

    Pure vectorized NumPy on normalized 1200x540 uint8 RGB. Reports explicit
    validity flags and None on missing terrain; never fabricates contact.
    """
    if (not isinstance(pose, dict) or pose.get('pose_accepted') is not True
            or not isinstance(rgb, np.ndarray) or rgb.shape != (540, 1200, 3)
            or rgb.dtype != np.uint8):
        return None
    body = pose.get('body_component')
    wheels = pose.get('wheel_centers')
    if not isinstance(body, dict) or not isinstance(wheels, list) or not wheels:
        return None

    x0, y0, x1, y1 = GROUND_SCENE
    crop = rgb[y0:y1:2, x0:x1:2]
    r = crop[:, :, 0].astype(np.int16)
    g = crop[:, :, 1].astype(np.int16)
    b = crop[:, :, 2].astype(np.int16)
    h, w = r.shape

    grass = (g >= 140) & (g > r + 12) & (g > b + 60) & (r >= 60) & (b <= 130)
    dirt = ((r >= 50) & (r <= 160) & (g >= 35) & (g <= 130)
            & (b >= 10) & (b <= 90) & (r > g + 6) & (g > b + 10))
    sky = (b >= 180) & (g >= 175) & (b > r + 25)
    plank = ((r >= 115) & (r <= 210) & (g >= 80) & (g <= 170)
             & (b >= 40) & (b <= 120) & (r > g + 10) & (g > b + 15))

    has_grass = grass.any(axis=0)
    first_grass = np.argmax(grass, axis=0)
    dirt_csum = np.cumsum(dirt, axis=0)
    cols = np.arange(w)
    y_lo = np.minimum(first_grass + 1, h - 1)
    y_hi = np.minimum(first_grass + 18, h - 1)
    dirt_below = (dirt_csum[y_hi, cols] - dirt_csum[y_lo, cols]) >= 2
    valid_grass = has_grass & dirt_below

    # Wooden bridge fallback: thin tan deck over sky in columns without grass+dirt,
    # strictly below the vehicle body top so driver skin or coins cannot match.
    plank_masked = plank.copy()
    plank_masked[:55, :] = False
    has_plank = plank_masked.any(axis=0) & (~valid_grass)
    first_plank = np.argmax(plank_masked, axis=0)
    sky_csum = np.cumsum(sky, axis=0)
    p_lo = np.minimum(first_plank + 3, h - 1)
    p_hi = np.minimum(first_plank + 20, h - 1)
    sky_below_plank = (sky_csum[p_hi, cols] - sky_csum[p_lo, cols]) >= 5
    bbox = body.get('bbox') or [0, 0, 0, 0]
    body_top_y = float(bbox[1])
    valid_plank = has_plank & sky_below_plank & ((y0 + first_plank * 2.0) > body_top_y + 20.0)

    valid_surface = valid_grass | valid_plank
    surface_row = np.where(valid_grass, first_grass, first_plank)
    terrain_y = np.where(valid_surface, y0 + surface_row * 2.0, np.nan)

    bx = float(body['center'][0])
    wheel_clearances: dict[str, float | None] = {}
    for wheel in wheels:
        identity = wheel.get('identity')
        if identity not in ('rear', 'front'):
            continue
        wx, wy = float(wheel['center'][0]), float(wheel['center'][1])
        wr = max(float(wheel['radius_px']), 5.0)
        col_c = int(round((wx - x0) / 2.0))
        sl = terrain_y[max(0, col_c - 6):min(w, col_c + 7)]
        sl = sl[~np.isnan(sl)]
        if len(sl) >= 3:
            gy = float(np.median(sl))
            clr: float | None = float((gy - (wy + wr)) / wr)
        else:
            row_start = max(0, min(h - 1, int(round((wy + wr - y0) / 2.0)) + 1))
            row_end = min(h, int(round((_GROUND_HUD_TOP_Y - y0) / 2.0)))
            c0, c1 = max(0, col_c - 4), min(w, col_c + 5)
            below_sky = sky[row_start:row_end, c0:c1]
            if below_sky.size >= 12 and float(below_sky.mean()) >= 0.65:
                clr = float((_GROUND_HUD_TOP_Y - (wy + wr)) / wr)
            else:
                clr = None
        wheel_clearances[identity] = clr

    def _slope_fit(xa: float, xb: float) -> float | None:
        ca = max(0, int((xa - x0) / 2.0))
        cb = min(w, int((xb - x0) / 2.0))
        if cb - ca < 10:
            return None
        ys = terrain_y[ca:cb]
        xs = x0 + np.arange(ca, cb, dtype=float) * 2.0
        mask = ~np.isnan(ys)
        if int(mask.sum()) < 10:
            return None
        xm, ym = xs[mask], ys[mask]
        xm_c = xm - xm.mean()
        denom = float(np.dot(xm_c, xm_c))
        if denom < 1e-6:
            return None
        slope = float(np.dot(xm_c, ym - ym.mean()) / denom)
        return float(np.degrees(np.arctan(-slope)))

    rear_c = wheel_clearances.get('rear')
    front_c = wheel_clearances.get('front')
    valid_clrs = [c for c in (rear_c, front_c) if c is not None]
    min_c = min(valid_clrs) if valid_clrs else None
    max_c = max(valid_clrs) if valid_clrs else None
    airborne = min_c is not None and min_c >= 0.65
    single_wheel = (rear_c is not None and front_c is not None
                    and min(rear_c, front_c) <= 0.55 and max(rear_c, front_c) >= 1.15)
    return {
        'ground_valid': min_c is not None,
        'rear_clearance_radii': rear_c,
        'front_clearance_radii': front_c,
        'min_wheel_clearance_radii': min_c,
        'max_wheel_clearance_radii': max_c,
        'airborne': bool(airborne),
        'single_wheel_contact': bool(single_wheel),
        'terrain_slope_under_deg': _slope_fit(bx - 70.0, bx + 70.0),
        'terrain_slope_ahead_deg': _slope_fit(bx + 60.0, bx + 240.0),
        'valid_terrain_fraction': float(valid_surface.mean()),
    }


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
    out['ground'] = estimate_ground(rgb, out)
    return out
