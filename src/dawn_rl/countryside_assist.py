"""Experimental 10 Hz assist for the orange Trophy Truck on Countryside at 1200×540.

Distance windows apply to this course only. Assisted actions are not PPO samples.
"""
import collections
import math
from numbers import Real

import numpy as np

from dawn_rl.hcr import HCRAction

PROTOTYPE_SHA256 = '6bc8928af08b2ab85db3f99c7baaf682bf7376258ec33e41732a8712ce0b49ef'
GAS = HCRAction.ACCELERATE
BRAKE = HCRAction.BRAKE_REVERSE
COAST = HCRAction.COAST


def _finite_nonnegative(value):
    return (isinstance(value, Real) and not isinstance(value, (bool, np.bool_))
            and math.isfinite(value) and value >= 0)


def pitch(rgb):
    """Estimate nose-up degrees from the orange body, not the wheels or terrain."""

    m = _paint_moments(rgb[120:405, 60:475], .62)
    if m is None:
        return None
    angle = .5 * math.atan2(-2 * m['mu11'], m['mu20'] - m['mu02'])
    c, s = math.cos(angle), -math.sin(angle)
    # The long nose resolves the 180-degree ambiguity of the principal axis.
    skew = m['mu30'] * c**3 + 3 * m['mu21'] * c*c*s + 3 * m['mu12'] * c*s*s + m['mu03'] * s**3
    if skew < 0:
        angle += math.pi
    return (math.degrees(angle) + 5.5 + 180) % 360 - 180


def _paint_moments(body, ratio):
    import cv2
    mask = cv2.inRange(body, (250, 169, 14), (255, 175, 20))
    for color in ((254, 174, 85), (253, 139, 11), (254, 197, 89), (210, 142, 13)):
        mask |= cv2.inRange(body, tuple(n - 2 for n in color), tuple(n + 2 for n in color))
    m = cv2.moments(mask, True)
    x, y, z = (m['mu20'], m['mu02'], m['mu11'])
    if m['m00'] < 450 or math.hypot(x - y, 2 * z) < ratio * (x + y):
        return None
    return m


def extended_pitch(rgb):
    """Wider crop for clipped trucks. The previous angle must resolve direction."""
    m = _paint_moments(rgb[80:490, 64:540], .59)
    if m is None:
        return None
    return math.degrees(.5 * math.atan2(-2 * m['mu11'], m['mu20'] - m['mu02'])) + 5.5


def climb(rgb, angle):
    import cv2
    if not 15 < angle < 75:
        return None
    wheels = cv2.inRange(rgb[100:430, 64:470], (65, 65, 65), (85, 85, 85))
    _, _, boxes, centers = cv2.connectedComponentsWithStats(wheels)
    front = None
    for (_, _, w, h, area), (x, y) in zip(boxes[1:], centers[1:]):
        if 28 <= w <= 100 and 0.8 * w <= h <= 1.2 * w and (area > 0.25 * w * h) and (area < 0.55 * w * h):
            if front is None or x + 64 > front[0]:
                front = (int(x) + 64, int(y) + 100, int(max(w, h) / 2))
    if front is None:
        return None
    x, y, r = front
    if y + 2 * r > 460:
        return None
    crop = rgb[y - r:y + 2 * r, x:x + 3 * r]
    mask = cv2.inRange(crop, (115, 175, 25), (182, 245, 90))
    yy, xx = np.where(mask)
    if len(xx) < 15:
        return None
    yy = yy - r
    gap = math.sqrt(np.min(xx * xx + yy * yy)) / r
    ahead = np.count_nonzero((xx > 1.5 * r) & (yy < 0.2 * r))
    return (x, y, r, round(gap, 2), int(ahead))


def deck(rgb):
    """Return deck x bounds and optional tire heights in radii relative to its top."""
    import cv2
    plank = cv2.inRange(rgb[110:460, 64:720], (182, 150, 114), (195, 162, 127))
    cols = np.flatnonzero(np.count_nonzero(plank, axis=0) >= 2)
    if len(cols) < 70:
        return None
    chains = np.split(cols, np.flatnonzero(np.diff(cols) > 10) + 1)
    chain = max(chains, key=len)
    if len(chain) < 60 or chain[-1] - chain[0] < 76:
        return None
    xs = chain + 64
    ys = np.argmax(plank[:, chain], axis=0) + 110
    if np.percentile(np.abs(np.diff(ys)), 90) > 4:
        return None
    wheels = cv2.inRange(rgb[95:445, 64:490], (65, 65, 65), (85, 85, 85))
    _, _, stats, centers = cv2.connectedComponentsWithStats(wheels)
    tires = []
    for (_, y, w, h, area), (cx, _) in zip(stats[1:], centers[1:]):
        if 28 <= w <= 102 and 0.71 * w < h < 1.17 * w and (0.24 * w * h < area < 0.54 * w * h):
            tires.append((int(round(cx)) + 64, int(y + 95 + w / 2), float(w) / 2))
    rear = None
    front = None
    if len(tires) == 2:
        tires.sort()
        (x1, y1, r1), (x2, y2, r2) = tires
        if 2.5 < np.hypot(x1 - x2, y1 - y2) / (r1 + r2) < 3.9 and 0.8 < r1 / r2 < 1.25:

            def height(x, y, r):
                take = np.abs(xs - x) <= r + 14
                if take.sum() < 12 or xs[take].min() > x or xs[take].max() < x:
                    return None
                return round((float(np.median(ys[take])) - y - r) / r, 2)
            rear = height(x1, y1, r1)
            front = height(x2, y2, r2)
    return (int(xs[0]), int(xs[-1]), rear, front)


class CountrysideAssist:
    """Stateful prototype controller; callers retain all gameplay/input gates."""

    def __init__(self):
        self.reset()

    def reset(self):
        """Discard all pose, progress and recovery evidence after discontinuity."""
        self.last = None
        self.history = collections.deque(maxlen=8)
        self.record = None
        self.last_gain = None
        self.back_until = 0
        self.cooldown = 0
        self.drop = False
        self.deck = None
        self.trap = 0
        self.events = collections.Counter()
        self.reverse_to = 0
        self.rearm = 0
        self.attempt = 0

    def correct(self, rgb, timestamp, distance, policy):
        """Correct a frozen diagnostic action from one normalized gameplay frame.

        The caller must verify gameplay/history and frame freshness before calling.
        Missing evidence returns the policy action and invalidates recovery timers.
        This is never a PPO action source or a learned observation.
        """
        t, d = timestamp, distance
        if (not isinstance(rgb, np.ndarray) or rgb.shape != (540, 1200, 3)
                or rgb.dtype != np.uint8 or not _finite_nonnegative(t)
                or not _finite_nonnegative(d)):
            self.reset()
            return policy
        if self.last is not None:
            dt = t - self.last[0]
            if dt <= 0:
                self.reset()
                return policy
            if dt >= 0.25:
                self.reset()
        import cv2

        a = pitch(rgb)
        v = 0
        self.record = None
        if a is None and self.last and (0 < t - self.last[0] < 0.24):
            a = extended_pitch(rgb)
        if a is None or not math.isfinite(a):
            self.reset()
            return policy
        if self.last is not None:
            dt = t - self.last[0]
            if 0 < dt < 0.25:
                delta = (a - self.last[1] + 90) % 180 - 90
                a = (self.last[1] + delta + 180) % 360 - 180
                v = max(-200, min(200, delta / dt))
        self.last = (t, a)
        self.history.append((t, d))
        while self.history and t - self.history[0][0] > 0.65:
            self.history.popleft()
        speed = 12.0
        if len(self.history) >= 3:
            start, end = self.history[0], self.history[-1]
            speed = (end[1] - start[1]) / (end[0] - start[0])
        hill = climb(rgb, a)
        touch = bool(hill and 0.78 <= hill[3] < 1.22 and (hill[4] > 35))
        limit = max(37, min(70, 94 - 3.6 * speed))
        pred = a + 0.32 * max(-160, min(160, v))
        # Look beyond the hood and below the HUD for a descending grass edge.
        region = rgb[125:390:3, 380:710:3]
        grass = cv2.inRange(region, (96, 166, 19), (185, 246, 92)) > 0
        ys = grass.argmax(axis=0)
        valid = np.nonzero(grass.any(axis=0))[0]
        self.drop = bool(len(valid) > 15 and valid[-1] - valid[0] > 25
                         and np.median(ys[valid[-8:]]) - np.median(ys[valid[:8]]) > 9)
        if not self.last_gain or d > self.last_gain[0]:
            self.last_gain = (d, t)
        self.deck = deck(rgb) if self.last_gain[0] >= 1048 else None
        below = (self.deck and self.deck[2] is not None
                 and self.deck[2] < -1.0 and abs(a) < 40)
        self.trap = self.trap + 1 if below else 0
        cmd = self.act(a, v, speed, limit, pred, touch, d, policy, t)
        self.record = (round(a), round(v), round(speed, 1), int(touch), int(cmd), self.deck)
        return cmd

    def act(self, a, v, s, limit, pred, touch, d, policy, t):
        if 909 <= d < 928 and not touch:
            if pred > 48 or (a > 60 and v > 0):
                return BRAKE
            if pred < 36:
                return GAS
            return COAST
        if self.last_gain[0] >= 1055 and (self.deck or 1068 <= self.last_gain[0] <= 1098):
            age = t - self.last_gain[1]
            if self.deck:
                self.events['deck'] += 1
            if self.trap >= 3:
                self.events['below'] += 1
            if t > self.rearm and ((self.trap >= 3 and age > .5) or (age > .8 and 5 < a < 85)):
                self.attempt += 1
                self.events['reset'] += 1
                self.reverse_to = t + (0.8 if self.attempt % 2 else 1.35)
                self.rearm = t + 3.6
            if t < self.reverse_to and a > -15:
                return BRAKE
            if t < self.rearm and a < 48 and (pred < 66):
                return GAS
            if touch and a < 62 and (v < 70):
                return GAS
            if self.deck and self.deck[1] > 410 and (not touch):
                self.events['align'] += 1
                if a + 0.24 * v > 23:
                    return BRAKE
                if a + 0.24 * v > 14 and v > 0:
                    return COAST
                return GAS
            if pred > 60 or a > 69:
                return BRAKE
            if pred > 49 and v > 0:
                return COAST
            return GAS
        if d >= 985:
            age = t - self.last_gain[1]
            if age > 0.45 and t > self.cooldown and (37 < a < 90):
                self.back_until = t + 1.05
                self.cooldown = t + 3.2
            if t < self.back_until:
                if a < 5 or pred < -15:
                    self.back_until = t
                else:
                    return BRAKE
            if t < self.cooldown and a < 53 and (pred < 70):
                return GAS
            if 995 <= d < 1020:
                if pred > 34:
                    return BRAKE
                if pred < 22:
                    return GAS
                return COAST
            if 1020 <= d < 1037 and (a < 54 and pred < 71 or (touch and a < 68 and (v < 60))):
                return GAS
        elif t - self.last_gain[1] > .62 and t > self.cooldown and 40 < a < 82:
            self.back_until = t + 0.63
            self.cooldown = t + 3.0
        if t < self.back_until and a > 8:
            return BRAKE
        if self.drop and s > 15 and (-30 < a < 40) and (v < 65) and (pred < 58):
            return GAS
        if touch and a < 65 and (v < 80):
            return GAS
        if a > 62 and v > 22:
            return BRAKE
        if pred > limit:
            return BRAKE
        if pred < limit - 13:
            return GAS
        return policy
