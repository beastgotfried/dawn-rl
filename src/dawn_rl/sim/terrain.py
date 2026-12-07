"""Procedural Countryside and hard-section terrain generators for HCR1 sim."""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
from typing import Any


REAL_TRACE_PATH = Path(__file__).resolve().parents[3] / "configs" / "sim" / "hcr1-real-680-840m.json"
REAL_757M_TRACE_PATH = Path(__file__).resolve().parents[3] / "configs" / "sim" / "hcr1-real-757m-hills.json"
_REAL_TRACE_CACHE: dict[str, Any] | None = None
_REAL_757M_TRACE_CACHE: dict[str, Any] | None = None


def _load_real_680_840_trace() -> dict[str, Any]:
    global _REAL_TRACE_CACHE
    if _REAL_TRACE_CACHE is None:
        _REAL_TRACE_CACHE = json.loads(REAL_TRACE_PATH.read_text())
    return _REAL_TRACE_CACHE


def _load_real_757m_hills_trace() -> dict[str, Any]:
    global _REAL_757M_TRACE_CACHE
    if _REAL_757M_TRACE_CACHE is None:
        _REAL_757M_TRACE_CACHE = json.loads(REAL_757M_TRACE_PATH.read_text())
    return _REAL_757M_TRACE_CACHE


CURRICULUM_MODES: tuple[str, ...] = (
    "real_hcr1_757m_hills",
    "real_hcr1_700_840",
    "real_hcr1_harder",
    "real_700_840_curriculum",
    "countryside_full",
    "hard_hills_500m",
    "air_balance_jumps",
    "double_crest_traps",
    "low_fuel_climbs",
    "steep_bowl_escape",
    "double_bump_traps",
    "escape_and_bumps",
    "mixed_curriculum",
    "steep_crest_and_trough",
    "steep_hill_climb_drills",
    "garage_blue_all_envs",
)


@dataclass
class TerrainSegment:
    """Piecewise-linear terrain heightmap with fuel can placements."""

    mode: str
    seed: int
    dx: float
    x_min: float
    heights: list[float]
    fuel_cans: list[dict[str, Any]]
    start_x: float = 0.0
    virtual_distance_offset_m: float = 0.0
    initial_fuel: float = 1.0

    @property
    def x_max(self) -> float:
        return self.x_min + self.dx * (len(self.heights) - 1)

    def height(self, x: float) -> float:
        rel = (x - self.x_min) / self.dx
        if rel <= 0.0:
            return self.heights[0]
        last = len(self.heights) - 1
        if rel >= last:
            return self.heights[last]
        idx = int(rel)
        frac = rel - idx
        return self.heights[idx] * (1.0 - frac) + self.heights[idx + 1] * frac

    def slope_rad(self, x: float) -> float:
        eps = self.dx
        h0 = self.height(x - eps)
        h1 = self.height(x + eps)
        return math.atan2(h1 - h0, 2.0 * eps)

    def slope_deg(self, x: float) -> float:
        return math.degrees(self.slope_rad(x))

    def normal(self, x: float) -> tuple[float, float]:
        ang = self.slope_rad(x)
        return (-math.sin(ang), math.cos(ang))

    def tangent(self, x: float) -> tuple[float, float]:
        ang = self.slope_rad(x)
        return (math.cos(ang), math.sin(ang))

    def slope_fit_deg(self, x0: float, x1: float, samples: int = 12) -> float:
        """Linear-regression terrain slope in degrees (+ = uphill to the right)."""
        if x1 <= x0 or samples < 2:
            return self.slope_deg(0.5 * (x0 + x1))
        step = (x1 - x0) / (samples - 1)
        xs = [x0 + i * step for i in range(samples)]
        ys = [self.height(px) for px in xs]
        mx = sum(xs) / samples
        my = sum(ys) / samples
        num = sum((px - mx) * (py - my) for px, py in zip(xs, ys))
        den = sum((px - mx) ** 2 for px in xs)
        if den <= 1e-9:
            return 0.0
        return math.degrees(math.atan(num / den))

    def reset_fuel_cans(self) -> None:
        for can in self.fuel_cans:
            can["collected"] = False

    def slice_polyline(self, x_start: float, x_end: float, stride: int = 1) -> list[list[float]]:
        i0 = max(0, int((x_start - self.x_min) / self.dx) - 1)
        i1 = min(len(self.heights) - 1, int((x_end - self.x_min) / self.dx) + 2)
        step = max(1, stride)
        pts = [[round(self.x_min + i * self.dx, 2), round(self.heights[i], 3)]
               for i in range(i0, i1 + 1, step)]
        return pts

    def to_payload(self, x_start: float | None = None, x_end: float | None = None) -> dict[str, Any]:
        xs = self.x_min if x_start is None else x_start
        xe = self.x_max if x_end is None else x_end
        return {
            "mode": self.mode,
            "seed": self.seed,
            "dx": self.dx,
            "x_min": self.x_min,
            "x_max": self.x_max,
            "virtual_distance_offset_m": self.virtual_distance_offset_m,
            "initial_fuel": self.initial_fuel,
            "points": self.slice_polyline(xs, xe, stride=2),
            "fuel_cans": [
                {"x": round(c["x"], 2), "y": round(c["y"], 3), "collected": bool(c["collected"])}
                for c in self.fuel_cans
                if xs - 5.0 <= c["x"] <= xe + 5.0
            ],
        }


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    if x <= edge0:
        return 0.0
    if x >= edge1:
        return 1.0
    t = (x - edge0) / (edge1 - edge0)
    return t * t * (3.0 - 2.0 * t)


def _generate_fuel_cans(
    heights: list[float], x_min: float, dx: float, *,
    start_x: float, base_spacing_m: float, spacing_growth_per_km: float,
    rng: random.Random,
) -> list[dict[str, Any]]:
    cans: list[dict[str, Any]] = []
    x_max = x_min + dx * (len(heights) - 1)
    cursor = start_x
    while cursor < x_max - 20.0:
        idx = max(0, min(len(heights) - 1, int((cursor - x_min) / dx)))
        cans.append({
            "x": float(cursor),
            "y": float(heights[idx] + 0.72),
            "collected": False,
        })
        km = max(0.0, cursor / 1000.0)
        spacing = base_spacing_m + spacing_growth_per_km * km + rng.uniform(-8.0, 8.0)
        cursor += max(65.0, spacing)
    return cans


def generate_terrain(
    mode: str = "hard_hills_500m",
    seed: int = 42,
    length_m: float = 1600.0,
    *,
    difficulty_scale: float = 1.0,
    curriculum_weights: dict[str, float] | None = None,
) -> TerrainSegment:
    """Generate a deterministic HCR1 terrain segment for a given curriculum mode."""
    if mode not in CURRICULUM_MODES:
        raise ValueError(f"mode must be one of {CURRICULUM_MODES}")
    rng = random.Random(seed)
    chosen_mode = mode
    if mode == "mixed_curriculum":
        weights_map = curriculum_weights or {
            "hard_hills_500m": 0.22,
            "steep_bowl_escape": 0.22,
            "double_bump_traps": 0.20,
            "air_balance_jumps": 0.14,
            "double_crest_traps": 0.10,
            "low_fuel_climbs": 0.06,
            "countryside_full": 0.06,
        }
        names = list(weights_map.keys())
        probs = [max(0.0, float(weights_map[n])) for n in names]
        chosen_mode = rng.choices(names, weights=probs, k=1)[0]
    elif mode == "real_700_840_curriculum":
        # Focused on the real 680-840m failure zone + harder adapted variants + small escape share
        weights_map = curriculum_weights or {
            "real_hcr1_700_840": 0.40,
            "real_hcr1_harder": 0.35,
            "hard_hills_500m": 0.10,
            "air_balance_jumps": 0.10,
            "steep_bowl_escape": 0.05,
        }
        names = list(weights_map.keys())
        probs = [max(0.0, float(weights_map[n])) for n in names]
        chosen_mode = rng.choices(names, weights=probs, k=1)[0]
    elif mode == "escape_and_bumps":
        weights_map = curriculum_weights or {
            "steep_bowl_escape": 0.45,
            "double_bump_traps": 0.35,
            "hard_hills_500m": 0.20,
        }
        names = list(weights_map.keys())
        probs = [max(0.0, float(weights_map[n])) for n in names]
        chosen_mode = rng.choices(names, weights=probs, k=1)[0]
    elif mode == "garage_blue_all_envs":
        weights_map = curriculum_weights or {
            "steep_crest_and_trough": 0.18,
            "steep_hill_climb_drills": 0.18,
            "steep_bowl_escape": 0.18,
            "countryside_full": 0.12,
            "hard_hills_500m": 0.10,
            "air_balance_jumps": 0.08,
            "double_crest_traps": 0.08,
            "low_fuel_climbs": 0.04,
            "real_hcr1_757m_hills": 0.04,
        }
        names = list(weights_map.keys())
        probs = [max(0.0, float(weights_map[n])) for n in names]
        chosen_mode = rng.choices(names, weights=probs, k=1)[0]

    dx = 0.5
    x_min = -26.0 if chosen_mode == "steep_bowl_escape" else -15.0
    n_pts = int((length_m - x_min) / dx) + 1
    p1 = rng.uniform(0.0, math.tau)
    p2 = rng.uniform(0.0, math.tau)
    p3 = rng.uniform(0.0, math.tau)
    p4 = rng.uniform(0.0, math.tau)
    dscale = max(0.5, min(1.8, float(difficulty_scale)))

    # Pre-sample localized hard features (ramps, steep climbs, double crests)
    features: list[tuple[float, float, float, str]] = []
    if chosen_mode == "steep_hill_climb_drills":
        # Randomized concave dip -> steep +24..+42 deg climb -> smooth or sharp crest drills
        # matching real HCR1 steep hill and sharp crest-lip geometry across diverse sizes/spacing.
        cx = 16.0
        while cx < length_m - 40.0:
            width = rng.uniform(13.5, 21.0)
            amp = rng.uniform(6.4, 10.5) * dscale
            kind = "concave_steep_climb" if rng.random() < 0.70 else "sharp_steep_crest"
            features.append((cx, width, amp, kind))
            cx += width * rng.uniform(1.8, 2.5) + rng.uniform(8.0, 16.0)
    elif chosen_mode == "steep_crest_and_trough":
        # Randomized steep +22..+40 deg climbs with sharp -24..-48 deg crest-to-drop V-troughs
        # matching real HCR1 Countryside endo hazards (including -40..-48 deg drop cliffs)
        # without unclimbable 60 deg walls.
        cx = 24.0
        while cx < length_m - 30.0:
            kind = rng.choice(["crest_drop_trough", "steep_drop_crest", "nosedive_trough", "steep_hill", "sharp_crest"])
            width = rng.uniform(11.5, 19.5)
            amp = rng.uniform(2.8, 4.7) * dscale
            features.append((cx, width, amp, kind))
            cx += rng.uniform(26.0, 42.0)
    elif chosen_mode == "hard_hills_500m":
        cx = 28.0
        while cx < length_m - 30.0:
            kind = rng.choice(["steep_hill", "sharp_crest", "deep_dip", "step_climb"])
            width = rng.uniform(11.0, 24.0)
            amp = rng.uniform(2.6, 6.2) * dscale
            features.append((cx, width, amp, kind))
            cx += rng.uniform(20.0, 38.0)
    elif chosen_mode == "air_balance_jumps":
        cx = 26.0
        while cx < length_m - 30.0:
            width = rng.uniform(9.5, 16.0)
            amp = rng.uniform(2.8, 5.4) * dscale
            features.append((cx, width, amp, "launch_ramp"))
            cx += rng.uniform(28.0, 46.0)
    elif chosen_mode == "double_crest_traps":
        cx = 26.0
        while cx < length_m - 30.0:
            width = rng.uniform(9.5, 14.5)
            amp = rng.uniform(2.0, 3.6) * dscale
            features.append((cx, width, amp, "double_crest"))
            cx += rng.uniform(26.0, 42.0)
    elif chosen_mode == "low_fuel_climbs":
        cx = 25.0
        while cx < length_m - 30.0:
            width = rng.uniform(16.0, 30.0)
            amp = rng.uniform(3.2, 6.8) * dscale
            features.append((cx, width, amp, "long_climb"))
            cx += rng.uniform(28.0, 48.0)
    elif chosen_mode == "steep_bowl_escape":
        # First bowl sits RIGHT AT SPAWN (x=0) so the car starts trapped in a deep
        # two-sided V/U valley and must learn reverse-rock-launch to climb out.
        first_w = rng.uniform(8.5, 12.0)
        first_depth = rng.uniform(6.2, 8.8) * dscale
        features.append((0.0, first_w, first_depth, "steep_bowl"))
        cx = first_w * 2.4 + rng.uniform(8.0, 15.0)
        while cx < length_m - 30.0:
            width = rng.uniform(9.0, 14.5)
            depth = rng.uniform(5.8, 9.2) * dscale
            features.append((cx, width, depth, "steep_bowl"))
            cx += width * 2.5 + rng.uniform(14.0, 26.0)
    elif chosen_mode == "double_bump_traps":
        # Two-crest bumpy ridge dropping into a tight pocket right before a steep wall
        # (matching real HCR1 ~750m failure geometry).
        cx = 16.0
        while cx < length_m - 35.0:
            width = rng.uniform(10.0, 15.0)
            amp = rng.uniform(4.2, 7.0) * dscale
            features.append((cx, width, amp, "double_bump_wall"))
            cx += width * 3.1 + rng.uniform(10.0, 18.0)

    heights: list[float] = []
    cumulative_grade = 0.0
    for i in range(n_pts):
        x = x_min + i * dx
        # Keep spawn pad flat except for steep_bowl_escape where car spawns IN the bowl trough
        if chosen_mode == "steep_bowl_escape":
            blend = 1.0
        elif chosen_mode == "double_bump_traps":
            blend = _smoothstep(4.0, 12.0, x)
        else:
            blend = _smoothstep(10.0, 24.0, x)

        if chosen_mode == "real_hcr1_757m_hills":
            # Rollback-free first-pass 740-784m HCR1 double-wall hill complex:
            # -22.7 deg trench (752m) -> +41.8 deg wall #1 (756-759m) ->
            # -27.7 deg trench (763m) -> +39.5 deg wall #2 (766-769m) ->
            # -39.6 deg drop (780-781m), tiled seamlessly for focused training.
            trace = _load_real_757m_hills_trace()
            trace_h: list[float] = list(trace["heights_m"])
            trace_len = float(len(trace_h) - 1)  # 44 m (740m..784m)
            amp_mult = rng.uniform(0.92, 1.15) * dscale
            pert_amp = 0.20
            # Start anywhere in 740..753m so every episode hits the 757m wall immediately
            start_offset_m = rng.uniform(0.0, 13.0)
            y_at_start = trace_h[int(start_offset_m)] * amp_mult

            heights = []
            for i in range(n_pts):
                x = x_min + i * dx
                if x <= 10.0:
                    y_val = 0.0
                else:
                    s_m = (x - 10.0) + start_offset_m
                    cycle = int(s_m // trace_len)
                    rem = s_m - cycle * trace_len
                    idx0 = int(rem)
                    frac = rem - idx0
                    idx1 = min(len(trace_h) - 1, idx0 + 1)
                    cycle_scale = amp_mult * (1.0 + 0.04 * min(cycle, 4))
                    local_y = (trace_h[idx0] * (1.0 - frac) + trace_h[idx1] * frac) * cycle_scale
                    cycle_delta = (trace_h[-1] - trace_h[0]) * amp_mult * cycle
                    pert = pert_amp * math.sin(0.14 * s_m + p1) * math.cos(0.05 * s_m + p2)
                    raw_y = (local_y + cycle_delta - y_at_start) + pert
                    y_val = raw_y * _smoothstep(10.0, 15.0, x)
                if heights:
                    max_dy = dx * math.tan(math.radians(58.0))
                    prev = heights[-1]
                    if y_val - prev > max_dy:
                        y_val = prev + max_dy
                    elif y_val - prev < -max_dy:
                        y_val = prev - max_dy
                heights.append(y_val)
            v_offset = float(trace["x_start_m"]) + start_offset_m - 10.0
            first_real_can = 810.5
            while first_real_can <= v_offset + 15.0:
                first_real_can += 90.0
            can_start = max(25.0, first_real_can - v_offset)
            cans = _generate_fuel_cans(
                heights, x_min, dx,
                start_x=can_start,
                base_spacing_m=90.0,
                spacing_growth_per_km=0.0,
                rng=rng,
            )
            init_fuel = rng.uniform(0.55, 0.95)
            return TerrainSegment(
                mode=chosen_mode,
                seed=seed,
                dx=dx,
                x_min=x_min,
                heights=heights,
                fuel_cans=cans,
                start_x=0.0,
                virtual_distance_offset_m=v_offset,
                initial_fuel=init_fuel,
            )

        if chosen_mode in ("real_hcr1_700_840", "real_hcr1_harder"):
            # Build exact measured 680-838m HCR1 Countryside trace starting at x=12m
            # (after a 12m flat entry ramp), then chain adapted/harder segments beyond 838m.
            trace = _load_real_680_840_trace()
            trace_h: list[float] = list(trace["heights_m"])
            trace_len = float(len(trace_h) - 1)  # 158 m (680m..838m)
            # In real_hcr1_700_840: faithful 0.95..1.10x scale; in real_hcr1_harder: 1.12..1.35x steeper
            if chosen_mode == "real_hcr1_700_840":
                amp_mult = rng.uniform(0.95, 1.10) * dscale
                pert_amp = 0.25
            else:
                amp_mult = rng.uniform(1.12, 1.35) * dscale
                pert_amp = 0.75
            # Allow randomized start offset within 680..720m so agent practices entering
            # the 715m drop and 755m wall at different speeds/phases
            start_offset_m = rng.uniform(0.0, 28.0)
            y_at_start = trace_h[int(start_offset_m)] * amp_mult

            heights = []
            # Build continuous stitched heightmap from x_min to length_m
            # Repeating segments seamlessly continue from previous endpoint elevation
            for i in range(n_pts):
                x = x_min + i * dx
                if x <= 10.0:
                    y_val = 0.0
                else:
                    s_m = (x - 10.0) + start_offset_m
                    cycle = int(s_m // trace_len)
                    rem = s_m - cycle * trace_len
                    idx0 = int(rem)
                    frac = rem - idx0
                    idx1 = min(len(trace_h) - 1, idx0 + 1)
                    # Alternate forward & slightly amplified repeats past the first 158m real pass
                    cycle_scale = amp_mult * (1.0 + 0.08 * min(cycle, 3))
                    local_y = (trace_h[idx0] * (1.0 - frac) + trace_h[idx1] * frac) * cycle_scale
                    # Continuous vertical offset per cycle
                    cycle_delta = (trace_h[-1] - trace_h[0]) * amp_mult * cycle
                    # Small smooth terrain perturbation for generalization
                    pert = pert_amp * math.sin(0.09 * s_m + p1) * math.cos(0.035 * s_m + p2)
                    raw_y = (local_y + cycle_delta - y_at_start) + pert
                    # Smooth entry blend from flat spawn pad (10m..18m)
                    y_val = raw_y * _smoothstep(10.0, 18.0, x)
                if heights:
                    max_dy = dx * math.tan(math.radians(58.0))
                    prev = heights[-1]
                    if y_val - prev > max_dy:
                        y_val = prev + max_dy
                    elif y_val - prev < -max_dy:
                        y_val = prev - max_dy
                heights.append(y_val)
            # Align fuel cans to exact real HCR1 90m Countryside spacing (721m, 811m, 901m...)
            v_offset = 680.0 + start_offset_m - 10.0
            first_real_can = 721.0
            while first_real_can <= v_offset + 15.0:
                first_real_can += 90.0
            can_start = max(20.0, first_real_can - v_offset)
            cans = _generate_fuel_cans(
                heights, x_min, dx,
                start_x=can_start,
                base_spacing_m=90.0,
                spacing_growth_per_km=0.0,
                rng=rng,
            )
            init_fuel = rng.uniform(0.65, 1.0)
            return TerrainSegment(
                mode=chosen_mode,
                seed=seed,
                dx=dx,
                x_min=x_min,
                heights=heights,
                fuel_cans=cans,
                start_x=0.0,
                virtual_distance_offset_m=v_offset,
                initial_fuel=init_fuel,
            )

        if chosen_mode == "countryside_full":
            # Progressive HCR1 Countryside difficulty ramp: gentle 0-300m, hard >500m
            prog = min(2.2, 0.35 + (max(0.0, x) / 520.0) ** 1.15) * dscale
            y = (
                2.0 * prog * math.sin(0.042 * x + p1)
                + 1.35 * prog * math.sin(0.095 * x + p2)
                + 0.72 * prog * math.sin(0.195 * x + p3)
                + 0.28 * prog * math.sin(0.36 * x + p4)
            )
            if x > 480.0:
                extra = min(1.5, (x - 480.0) / 500.0) * dscale
                y += 1.6 * extra * math.sin(0.145 * x + p2 * 0.7) * math.cos(0.032 * x + p1)
        elif chosen_mode == "steep_bowl_escape":
            # Smooth undulating high plateau cut by deep steep-sided bowls
            y = (
                0.85 * dscale * math.sin(0.045 * x + p1)
                + 0.45 * dscale * math.sin(0.11 * x + p2)
            )
            for cx, width, depth, _kind in features:
                u = (x - cx) / width
                if abs(u) > 2.8:
                    continue
                # Deep symmetric/slightly-front-steeper bowl: steep back wall (-42..-52 deg)
                # for rocking momentum AND steep front exit wall (+45..+58 deg)
                skew = 0.90 if u < 0.0 else 1.12
                bowl = -depth * math.exp(-((u * skew) ** 2) * 1.45)
                # Elevated lip on exit side forces genuine momentum climb
                lip = 0.24 * depth * math.exp(-((u - 1.25) ** 2) * 2.2)
                back_ramp = 0.22 * depth * math.exp(-((u + 1.25) ** 2) * 2.0)
                y += bowl + lip + back_ramp
        elif chosen_mode == "double_bump_traps":
            y = (
                0.9 * dscale * math.sin(0.04 * x + p1)
                + 0.35 * dscale * math.sin(0.13 * x + p2)
            )
            for cx, width, amp, _kind in features:
                u = (x - cx) / width
                if u < -1.8 or u > 3.2:
                    continue
                # Bump 1 (smaller lead-in crest)
                b1 = 0.48 * amp * math.exp(-((u + 0.65) * 2.3) ** 2)
                # Bump 2 (sharp taller second crest)
                b2 = 0.92 * amp * math.exp(-((u - 0.15) * 2.4) ** 2)
                # Tight trough pocket behind Bump 2
                pocket = -0.78 * amp * math.exp(-((u - 1.12) * 2.5) ** 2)
                # Steep exit wall rising sharply out of the pocket
                wall = 1.18 * amp * (0.5 + 0.5 * math.tanh(2.4 * (u - 1.65))) * math.exp(-max(0.0, u - 2.35) ** 2)
                y += b1 + b2 + pocket + wall
        else:
            # Base undulating ground for focused hard sections
            base_amp = 1.05 * dscale
            y = (
                1.9 * base_amp * math.sin(0.052 * x + p1)
                + 1.05 * base_amp * math.sin(0.125 * x + p2)
                + 0.45 * base_amp * math.sin(0.24 * x + p3)
            )
            if chosen_mode == "low_fuel_climbs" and x > 18.0:
                cumulative_grade += 0.055 * dx * dscale
                y += cumulative_grade
            for cx, width, amp, kind in features:
                u = (x - cx) / width
                if abs(u) > 3.6:
                    continue
                if kind == "steep_hill":
                    y += amp * math.exp(-u * u * 1.35)
                elif kind == "sharp_crest":
                    y += amp * math.exp(-u * u * 2.8) - 0.35 * amp * math.exp(-((u - 0.9) ** 2) * 3.0)
                elif kind == "deep_dip":
                    y -= 0.85 * amp * math.exp(-u * u * 1.9)
                elif kind == "concave_steep_climb":
                    # Dip right before a steep sustained +24..+40 deg climb and smooth crest
                    dip = -0.18 * amp * math.exp(-((u + 1.05) * 2.2) ** 2)
                    rise = amp * (0.5 + 0.5 * math.tanh(2.1 * u)) * math.exp(-max(0.0, u - 0.95) ** 2 * 0.55)
                    y += dip + rise
                elif kind == "sharp_steep_crest":
                    # Steep +28..+54 deg climb peaking into a sharp -22..-38 deg backside crest lip
                    # so the agent practices holding uninterrupted GAS over ultra-steep crests
                    # (sU up to +52 deg, sA <= -20 deg, body_angle up to +55 deg with |pvt| < 10 deg).
                    dip = -0.25 * amp * math.exp(-((u + 0.95) * 2.3) ** 2)
                    crest_peak = 1.05 * amp * math.exp(-((u - 0.15) * (1.95 if u < 0.15 else 2.85)) ** 2)
                    back_trough = -0.35 * amp * math.exp(-((u - 0.95) * 2.2) ** 2)
                    y += dip + crest_peak + back_trough
                elif kind == "nosedive_trough":
                    # Downhill drop straight into a steep uphill wall (tests mid-air nose-up recovery)
                    y -= 1.05 * amp * math.exp(-((u + 0.30) * 2.2) ** 2)
                    y += 0.95 * amp * math.exp(-((u - 0.80) * 1.9) ** 2)
                elif kind == "crest_drop_trough":
                    # Sharp crest -> steep -24..-36 deg downhill drop -> tight V-trough -> +24..+38 deg climb
                    crest = 0.72 * amp * math.exp(-((u + 0.95) * 2.3) ** 2)
                    trough = -1.10 * amp * math.exp(-((u - 0.05) * 2.6) ** 2)
                    wall = 0.92 * amp * math.exp(-((u - 1.05) * 1.9) ** 2)
                    y += crest + trough + wall
                elif kind == "steep_drop_crest":
                    # Rounded crest rolling into a steep -34..-48 deg downhill cliff and gentler climbable exit
                    # (matching real HCR1 650m / 718m / 780m endo drop cliffs without unclimbable 55 deg walls).
                    crest = 0.72 * amp * math.exp(-((u + 0.85) * 2.2) ** 2)
                    trough_scale = 2.5 if u < 0.10 else 1.45
                    drop = -1.20 * amp * math.exp(-((u - 0.10) * trough_scale) ** 2)
                    exit_rise = 0.55 * amp * math.exp(-((u - 1.55) * 1.3) ** 2)
                    y += crest + drop + exit_rise
                elif kind == "step_climb":
                    y += amp * (0.5 + 0.5 * math.tanh(2.1 * u)) * math.exp(-max(0.0, u - 0.8) ** 2)
                elif kind == "launch_ramp":
                    # Asymmetric ski-jump ramp followed by sloped landing
                    if u < 0.0:
                        y += amp * math.exp(-(u * 1.2) ** 2)
                    else:
                        y += amp * math.exp(-(u * 2.9) ** 2) - 0.45 * amp * math.exp(-((u - 1.1) ** 2) * 2.0)
                elif kind == "double_crest":
                    y += amp * math.exp(-((u + 0.58) * 2.5) ** 2)
                    y += 1.08 * amp * math.exp(-((u - 0.58) * 2.5) ** 2)
                elif kind == "long_climb":
                    y += amp * math.exp(-u * u * 0.9)

        # Clamp local slope magnitude to realistic HCR1 bounds (~62 deg max)
        y_val = y * blend
        if heights:
            max_dy = dx * math.tan(math.radians(62.0))
            prev = heights[-1]
            if y_val - prev > max_dy:
                y_val = prev + max_dy
            elif y_val - prev < -max_dy:
                y_val = prev - max_dy
        heights.append(y_val)

    # Set virtual distance offset and fuel settings by curriculum mode
    # Real HCR1 Countryside fuel cans are placed every 90.0m (93, 182, 272, ..., 721, 811m)
    if chosen_mode == "countryside_full":
        v_offset = 0.0
        init_fuel = 1.0
        can_start = 90.0
        can_base = 90.0
        can_growth = 0.0
    elif chosen_mode == "low_fuel_climbs":
        v_offset = 620.0
        init_fuel = rng.uniform(0.36, 0.52)
        can_start = rng.uniform(68.0, 90.0)
        can_base = 90.0
        can_growth = 0.0
    elif chosen_mode == "steep_bowl_escape":
        v_offset = 570.0
        init_fuel = 1.0
        can_start = rng.uniform(24.0, 32.0)
        can_base = 90.0
        can_growth = 0.0
    elif chosen_mode == "double_bump_traps":
        v_offset = 720.0
        init_fuel = 1.0
        can_start = rng.uniform(42.0, 56.0)
        can_base = 90.0
        can_growth = 0.0
    else:
        v_offset = 520.0
        init_fuel = 1.0
        can_start = rng.uniform(82.0, 94.0)
        can_base = 90.0
        can_growth = 0.0

    cans = _generate_fuel_cans(
        heights, x_min, dx,
        start_x=can_start,
        base_spacing_m=can_base,
        spacing_growth_per_km=can_growth,
        rng=rng,
    )
    return TerrainSegment(
        mode=chosen_mode,
        seed=seed,
        dx=dx,
        x_min=x_min,
        heights=heights,
        fuel_cans=cans,
        start_x=0.0,
        virtual_distance_offset_m=v_offset,
        initial_fuel=init_fuel,
    )
