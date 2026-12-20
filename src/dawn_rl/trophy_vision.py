"""Image geometry for the orange HCR1 Trophy Truck at 1200 x 540.

Angles are directional, positive nose-up. A wheel is returned only after an
observed tire annulus passes verification; missing wheels/terrain stay missing.
No device IO, temporal state, contact force, or reward inference is performed.
OpenCV (the project's optional ``fast`` extra) is required for this verifier.
"""
from __future__ import annotations

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover - minimal dependency installation
    cv2 = None

VERSION = "trophy-vision-v1"
_SCENE = (40, 90, 650, 410)
_PAINT = ((253, 172, 17), (254, 174, 85), (253, 139, 11),
          (254, 197, 89), (210, 142, 13))
_THETA = np.arange(32) * (2 * np.pi / 32)
_UNIT = np.column_stack((np.cos(_THETA), np.sin(_THETA)))


def _blank():
    return dict(pose_accepted=False, body_angle_deg=None, body_axis_endpoints=None,
                wheel_centers=None, ground=None, rotation_rate_deg_s=None,
                complete_wheel_pair=False, confidence_is_calibrated=False,
                version=VERSION,
                uncertainty_disclosure="Heuristic tolerances, not measured error bounds or probabilities")


def _circle_seed(contour):
    """Robust boundary fit tolerates a small suspension strut touching a tire."""
    points = contour[:, 0, :].astype(float)
    if len(points) < 12:
        return None
    keep = np.ones(len(points), bool)
    for _ in range(3):
        p = points[keep]
        if len(p) < 10:
            return None
        center0 = p.mean(axis=0)
        q = p - center0
        sol = np.linalg.lstsq(np.column_stack((2*q, np.ones(len(q)))),
                              (q*q).sum(axis=1), rcond=None)[0]
        center = center0 + sol[:2]
        radius = float(np.sqrt(max(0., sol[2] + (sol[:2]**2).sum())))
        keep = np.abs(np.linalg.norm(points-center, axis=1)-radius) < max(2., radius*.08)
    return center, radius


def _verify_circle(neutral, center, radius):
    shifts = np.arange(-2., 3.)
    dx, dy, dr = np.meshgrid(shifts, shifts, shifts, indexing="ij")
    centers = center + np.column_stack((dx.ravel(), dy.ravel()))
    radii = radius + dr.ravel()
    h, w = neutral.shape

    def sample(scale):
        xy = np.rint(centers[:, None] + radii[:, None, None]*scale*_UNIT).astype(int)
        valid = ((xy[..., 0] >= 0) & (xy[..., 0] < w)
                 & (xy[..., 1] >= 0) & (xy[..., 1] < h))
        return neutral[np.clip(xy[..., 1], 0, h-1), np.clip(xy[..., 0], 0, w-1)] & valid

    ring = .5*(sample(.70).astype(float) + sample(.90))
    outside = sample(1.16).mean(axis=1)
    score = ring.mean(axis=1)-.55*outside
    k = int(np.argmax(score-.001*(dx.ravel()**2+dy.ravel()**2+dr.ravel()**2)))
    # Every quadrant needs evidence. A semicircle or a terrain-covered tire is
    # not a complete tire, even if its enclosing circle has plausible geometry.
    if ring[k].mean() < .83 or ring[k].reshape(4, 8).mean(axis=1).min() < .65 or score[k] < .67:
        return None
    return dict(center=centers[k].tolist(), radius_px=float(radii[k]),
                ring_support=float(ring[k].mean()), outside_neutral_fraction=float(outside[k]),
                score=float(score[k]))


def _wheels(crop, center, axis, length):
    r, g, b = cv2.split(crop)
    lo, hi = cv2.min(cv2.min(r, g), b), cv2.max(cv2.max(r, g), b)
    seed = ((lo >= 62) & (hi <= 100) & (hi-lo < 16)).astype(np.uint8)
    neutral = (lo >= 30) & (hi <= 115) & (hi-lo < 22)
    contours, _ = cv2.findContours(seed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    normal = np.array([-axis[1], axis[0]])
    wheels = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if not (.65 < w/max(h, 1) < 1.55 and .12*length < max(w, h) < .36*length):
            continue
        if cv2.contourArea(contour) < .22*w*h:
            continue
        fit = _circle_seed(contour)
        if fit is None:
            continue
        c, radius = fit
        delta = c-center
        axial, perpendicular = float(delta@axis), float(delta@normal)
        if not (.10*length < abs(axial) < .80*length
                and .04*length < abs(perpendicular) < .38*length
                and .065*length < radius < .18*length):
            continue
        wheel = _verify_circle(neutral, c, radius)
        if wheel is not None:
            wheel.update(body_axial_side=1 if axial > 0 else -1,
                         body_normal_side=1 if perpendicular > 0 else -1)
            wheels.append(wheel)
    return wheels


def _ground(rgb, pose):
    """Observed grass/dirt or thin bridge deck; no sky-derived clearance."""
    x0, y0, x1, y1 = 40, 110, 940, 430
    a = rgb[y0:y1:2, x0:x1:2].astype(np.int16)
    r, g, b = a.transpose(2, 0, 1)
    grass = (g >= 140) & (g > r+12) & (g > b+60) & (r >= 60) & (b <= 130)
    dirt = ((r >= 50) & (r <= 165) & (g >= 35) & (g <= 135)
            & (b >= 10) & (b <= 95) & (r > g+6) & (g > b+10))
    sky = (b >= 180) & (g >= 175) & (b > r+25)
    plank = ((r >= 115) & (r <= 210) & (g >= 80) & (g <= 170)
             & (b >= 40) & (b <= 125) & (r > g+10) & (g > b+15))
    h, w = grass.shape
    cols = np.arange(w)
    row = np.argmax(grass, axis=0)
    sums = np.cumsum(dirt, axis=0)
    valid_grass = grass.any(axis=0) & ((sums[np.minimum(row+18, h-1), cols]
                                     - sums[np.minimum(row+1, h-1), cols]) >= 2)
    # Exclude the whole vehicle envelope from bridge colour evidence. Inverted
    # orange panels, driver skin, and suspension cannot become a wooden deck.
    bx0, by0, bx1, by1 = pose['body_component']['bbox']
    for wheel in pose['wheel_centers']:
        wx, wy = wheel['center']
        radius = wheel['radius_px']
        bx0, bx1 = min(bx0, wx-radius), max(bx1, wx+radius)
        by0, by1 = min(by0, wy-radius), max(by1, wy+radius)
    ca, cb = max(0, int((bx0-x0)/2)-2), min(w, int((bx1-x0)/2)+3)
    ra, rb = max(0, int((by0-y0)/2)-2), min(h, int(np.ceil((by1-y0)/2)))
    plank[ra:rb, ca:cb] = False
    prow = np.argmax(plank, axis=0)
    ss = np.cumsum(sky, axis=0)
    valid_plank = (plank.any(axis=0) & ~valid_grass
                   & ((ss[np.minimum(prow+20, h-1), cols]
                       - ss[np.minimum(prow+3, h-1), cols]) >= 6))
    # Isolated tan pixels/coins are insufficient: require a run of deck evidence.
    neighbors = np.convolve(valid_plank.astype(int), np.ones(9, int), mode='same')
    valid_plank &= neighbors >= 7
    valid = valid_grass | valid_plank
    ys = np.where(valid, y0+2*np.where(valid_grass, row, prow), np.nan)
    xs = x0+2*np.arange(w)

    def line(xa, xb, at=None):
        take = (xs >= xa) & (xs <= xb) & np.isfinite(ys)
        xx, yy = xs[take], ys[take]
        if len(xx) < 8 or xx[-1]-xx[0] < 18:
            return None
        if at is not None and not (xx[0] <= at <= xx[-1]):
            return None
        slope, intercept = np.polyfit(xx, yy, 1)
        if np.max(np.abs(yy-(slope*xx+intercept))) > 8:
            return None
        return (float(np.degrees(np.arctan(-slope))) if at is None
                else float(slope*at+intercept))

    clearances = {'front': None, 'rear': None}
    for wheel in pose['wheel_centers']:
        wx, wy = wheel['center']
        radius = wheel['radius_px']
        gy = line(wx-radius-12, wx+radius+12, at=wx)
        if gy is not None:
            clearance = (gy-wy-radius)/radius
            # Deep apparent penetration is contradictory evidence, not contact.
            if clearance >= -.35:
                clearances[wheel['identity']] = float(clearance)
    rear, front = clearances['rear'], clearances['front']
    complete = rear is not None and front is not None
    available = [c for c in (rear, front) if c is not None]
    bx = pose['body_component']['center'][0]
    body_surface = line(bx-45, bx+45, at=bx)
    body_gap = None if body_surface is None else body_surface - pose['body_component']['bbox'][3]
    radius = max(wheel['radius_px'] for wheel in pose['wheel_centers'])
    body_clear = body_gap is not None and body_gap > 0.65 * radius
    # Inversion can put both tires above a bridge while the roof rests on it.
    # Wheel clearance alone is insufficient evidence of airborne body geometry.
    inverted = abs(pose['body_angle_deg']) > 90
    return dict(ground_valid=bool(available), rear_clearance_radii=rear,
                front_clearance_radii=front,
                min_wheel_clearance_radii=min(available) if available else None,
                max_wheel_clearance_radii=max(available) if available else None,
                roof_contact=bool(abs(pose['body_angle_deg']) >= 140 and available
                                  and body_gap is not None and -.35*radius <= body_gap <= .35*radius),
                airborne=bool(complete and min(available) >= .65 and (not inverted or body_clear)),
                single_wheel_contact=bool(complete and -.15 <= min(available) <= .55
                                          and max(available) >= 1.15),
                terrain_slope_under_deg=line(bx-70, bx+70),
                terrain_slope_ahead_deg=line(bx+60, bx+240),
                valid_terrain_fraction=float(valid.mean()),
                complete_clearance_pair=complete,
                contact_is_image_heuristic=True)


def estimate(rgb, *, known_gameplay=False):
    """Verify Trophy Truck geometry after the caller establishes gameplay.

    Incomplete wheel evidence can establish body direction, but is never filled
    with a predicted second wheel. Terrain remains independently nullable.
    """
    out = _blank()
    if known_gameplay is not True:
        return {**out, 'reason': 'Caller has not established gameplay'}
    if not isinstance(rgb, np.ndarray) or rgb.shape != (540, 1200, 3) or rgb.dtype != np.uint8:
        return {**out, 'reason': 'Expected normalized uint8 RGB1200x540'}
    if cv2 is None:
        return {**out, 'reason': 'Trophy Truck verifier requires the optional OpenCV fast extra'}
    x0, y0, x1, y1 = _SCENE
    crop = rgb[y0:y1, x0:x1]
    paint = np.zeros(crop.shape[:2], np.uint8)
    for color in _PAINT:
        paint |= cv2.inRange(crop, tuple(c-3 for c in color), tuple(min(255, c+3) for c in color))
    yy, xx = np.nonzero(paint)
    if len(xx) < 450:
        return {**out, 'reason': 'Insufficient orange Trophy Truck paint'}
    points = np.column_stack((xx, yy)).astype(float)
    center = points.mean(axis=0)
    q = points-center
    values, vectors = np.linalg.eigh(q.T@q/len(q))
    axis = vectors[:, -1]
    if axis[0] < 0:
        axis = -axis
    length = float(np.ptp(np.percentile(q@axis, [2, 98])))
    ratio = float(values[-1]/max(values[0], 1))
    bbox = [int(xx.min()+x0), int(yy.min()+y0), int(xx.max()+x0+1), int(yy.max()+y0+1)]
    origin = np.array([x0, y0])
    out['body_component'] = dict(center=(center+origin).tolist(), length_px=length,
                                  area_px_approx=len(xx), pca_axis_ratio=ratio, bbox=bbox)
    if xx.min() < 3 or yy.min() < 3 or xx.max() >= crop.shape[1]-3 or yy.max() >= crop.shape[0]-3:
        return {**out, 'reason': 'Orange body clipped by supported scene region'}
    if not (90 <= length <= 490 and ratio >= 3.5 and len(xx) <= 12000):
        return {**out, 'reason': 'Orange body shape outside Trophy Truck range'}
    wheels = _wheels(crop, center, axis, length)
    if not wheels:
        return {**out, 'reason': 'No verified visible tire annulus'}
    sides = {w['body_normal_side'] for w in wheels}
    if len(sides) != 1 or len(wheels) > 2:
        return {**out, 'reason': 'Ambiguous tire-side evidence'}
    side = next(iter(sides))
    if len(wheels) == 2:
        separation = np.linalg.norm(np.array(wheels[0]['center'])-wheels[1]['center'])
        if len({w['body_axial_side'] for w in wheels}) != 2 or not .48*length < separation < 1.1*length:
            return {**out, 'reason': 'Inconsistent visible wheel pair'}
    semantic = axis*side
    if len(wheels) == 1:
        # A compressed suspension can move a lone tire above the paint axis.
        # Reject a direction that contradicts the elongated nose of the truck.
        axial = q @ semantic
        if np.mean(axial * axial * axial) < -0.05 * values[-1]**1.5:
            return {**out, 'reason': 'Single tire contradicts paint direction'}
    # The paint distribution is tilted 5.5 degrees relative to the chassis.
    angle = float((np.degrees(np.arctan2(-semantic[1], semantic[0]))+5.5+180) % 360-180)
    corrected = np.array([np.cos(np.radians(angle)), -np.sin(np.radians(angle))])
    for wheel in wheels:
        wheel['identity'] = 'front' if (np.array(wheel['center'])-center)@semantic > 0 else 'rear'
        wheel['center'] = (np.array(wheel['center'])+origin).tolist()
        wheel['position_uncertainty_px_heuristic'] = 3.
    wheels.sort(key=lambda w: w['identity'] != 'rear')
    out.update(pose_accepted=True, body_angle_deg=angle, wheel_centers=wheels,
               body_axis_endpoints=[(center+origin-corrected*length/2).tolist(),
                                    (center+origin+corrected*length/2).tolist()],
               complete_wheel_pair=len(wheels) == 2,
               angle_uncertainty_deg_heuristic=5. if len(wheels) == 2 else 8.,
               semantic_direction_method='Verified tire side and fixed Trophy Truck sprite chirality',
               reason='Accepted image geometry; wheel contacts remain image heuristics')
    out['ground'] = _ground(rgb, out)
    return out
