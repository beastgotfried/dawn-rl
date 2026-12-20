"""Causal Trophy Truck approach summaries and checkpoint-owned course history."""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
import math

from .telemetry import TELEMETRY_V10_DIM

COURSE = 'hcr1:1.71.1:countryside:trophy-truck:max:normal-fuel'
SECTION_METRES = 20
MAX_SECTIONS = 4096
MEMORY_NAMES = (
    'window_seconds', 'window_speed', 'speed_loss', 'window_accel_fraction',
    'window_brake_fraction', 'window_climb_fraction', 'visual_speed', 'visual_speed_valid',
    'rollback_seconds', 'section_known', 'previous_speed', 'previous_accel_fraction',
    'previous_brake_fraction', 'previous_trouble', 'section_visits', 'pass_fraction',
    'rollback_fraction', 'trouble_fraction', 'successful_speed', 'ahead_known', 'ahead_risk',
)
MEMORY_DIM = TELEMETRY_V10_DIM + len(MEMORY_NAMES)


@dataclass(frozen=True)
class _Section:
    visits: int
    passes: int
    rollbacks: int
    trouble: int
    successful_speed: float
    last_speed: float
    last_accel: float
    last_brake: float
    last_trouble: bool

    def validate(self, races):
        if (type(self.visits) is not int or not 1 <= self.visits <= races
                or any(type(n) is not int or not 0 <= n <= self.visits
                       for n in (self.passes, self.rollbacks, self.trouble))
                or self.rollbacks > self.trouble or type(self.last_trouble) is not bool
                or any(type(x) not in (int, float) or not 0 <= x <= 1
                       for x in (self.last_speed, self.last_accel, self.last_brake, self.successful_speed))
                or self.last_accel + self.last_brake > 1.000001):
            raise ValueError('invalid section in course memory')


class CourseMemory:
    """One observation per visited 20 m section per completed training race."""

    def __init__(self):
        self.races = 0
        self._sections: dict[int, _Section] = {}

    def export(self):
        return {'version': 1, 'course': COURSE, 'races': self.races,
                'sections': {str(k): asdict(v) for k, v in self._sections.items()}}

    @classmethod
    def restore(cls, payload):
        if (not isinstance(payload, dict) or set(payload) != {'version', 'course', 'races', 'sections'}
                or type(payload['version']) is not int or payload['version'] != 1 or payload['course'] != COURSE
                or type(payload['races']) is not int or not 0 <= payload['races'] <= 2**53
                or not isinstance(payload['sections'], dict) or len(payload['sections']) > MAX_SECTIONS):
            raise ValueError('invalid course memory checkpoint')
        result = cls()
        result.races = payload['races']
        for key, fields in payload['sections'].items():
            if (not isinstance(key, str) or not key.isascii() or not key.isdecimal() or len(key) > 4
                    or str(int(key)) != key or int(key) >= MAX_SECTIONS or not isinstance(fields, dict)):
                raise ValueError('invalid course memory section')
            try:
                section = _Section(**fields)
            except TypeError as exc:
                raise ValueError('invalid course memory record') from exc
            section.validate(result.races)
            result._sections[int(key)] = section
        return result

    def recall(self, index):
        section = self._sections.get(index)
        ahead = [self._sections[k] for k in (index+1, index+2) if k in self._sections]
        if section is None:
            here = (0.,) * 10
        else:
            n = section.visits
            here = (1., section.last_speed, section.last_accel, section.last_brake, section.last_trouble,
                    min(n / 10., 1.), section.passes/n, section.rollbacks/n, section.trouble/n,
                    section.successful_speed)
        return (*here, bool(ahead), max((s.trouble/s.visits for s in ahead), default=0.))

    def with_episode(self, episode: HillHistory) -> CourseMemory:
        result = CourseMemory()
        result.races = self.races + 1
        result._sections = self._sections.copy()
        for index, approach in episode.approaches.items():
            old = self._sections.get(index)
            passed = episode.furthest >= (index + 1) * SECTION_METRES
            rollback = index in episode.rollbacks
            trouble = not passed or rollback or index in episode.stalls
            passes = (old.passes if old else 0) + passed
            avg = old.successful_speed if old else 0.
            if passed:
                avg += (approach[0] - avg) / passes
            result._sections[index] = _Section((old.visits if old else 0)+1, passes,
                (old.rollbacks if old else 0)+rollback, (old.trouble if old else 0)+trouble,
                avg, *approach, trouble)
        return result


class HillHistory:
    """Per-race scratch state. Only the trainer can publish a completed race."""

    def __init__(self, course: CourseMemory):
        self.course = course
        self.samples = deque(maxlen=128)
        self.approaches = {}
        self.rollbacks = set()
        self.stalls = set()
        self.furthest = 0.

    def observe(self, info, action):
        distance = info.get('distance_m')
        t = info.get('observation_captured_at')
        if (info.get('reward_deferred') or info.get('game_state', 'gameplay') != 'gameplay'
                or type(distance) not in (int, float) or not 0 <= distance < SECTION_METRES*MAX_SECTIONS
                or type(t) not in (int, float) or not math.isfinite(t) or t < 0):
            self.samples.clear()
            return (0.,) * len(MEMORY_NAMES)
        if self.samples and not 0 < t - self.samples[-1][0] <= .25:
            self.samples.clear()
        while self.samples and t - self.samples[0][0] > 6.:
            self.samples.popleft()
        slope = info.get('terrain_slope_under_deg')
        uphill = (info.get('ground_valid') is True and type(slope) in (float, int) and 10 <= slope <= 90)
        self.samples.append((t, distance, action, uphill))
        start = self.samples[0]
        elapsed = t - start[0]
        speed = max(0., min(1., (distance-start[1])/elapsed/20)) if elapsed else 0.
        short = next(s for s in self.samples if t - s[0] <= 1.)
        recent = max(0., min(1., (distance-short[1])/(t-short[0])/20)) if t > short[0] else speed
        n = len(self.samples)
        accel = sum(s[2] == 1 for s in self.samples)/n
        brake = sum(s[2] == 2 for s in self.samples)/n
        climb = sum(s[3] for s in self.samples)/n
        index = int(distance // SECTION_METRES)
        self.furthest = max(self.furthest, distance)
        # Save the approach, not the last action of a long stationary tail.
        if elapsed >= .5 - 1e-8:
            self.approaches.setdefault(index, (speed, accel, brake))
        reason = info.get('driving_stall_reason')
        if reason == 'uphill_rollback':
            self.rollbacks.add(index)
        elif reason or (action == 1 and (info.get('wheel_lift_throttle_penalty') or 0.) > 0
                        and info.get('single_wheel_contact') is True and (info.get('body_angle_deg') or 0.) >= 45):
            self.stalls.add(index)
        motion = info.get('visual_speed_radii_s')
        valid = type(motion) in (float, int) and math.isfinite(motion)
        visual_speed = min(1., max(-1., motion/20.)) if valid else 0.
        rollback = info.get('uphill_rollback_seconds', 0.)
        recall = self.course.recall(index)
        return (elapsed/6., speed, speed-recent, accel, brake, climb, visual_speed, valid,
                min(rollback/2., 1.), *recall)
