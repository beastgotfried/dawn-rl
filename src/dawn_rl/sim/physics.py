"""2D Hill Climber rigid-body + dual spring-damper suspension physics engine."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import random
from typing import Any

from .terrain import TerrainSegment


DEFAULT_PHYSICS_CONFIG_PATH = (
    Path(__file__).resolve().parents[3] / "configs" / "sim" / "hcr1-physics.json"
)


@dataclass
class HcrPhysicsConfig:
    """Calibrated HCR1 Hill Climber physics parameters."""

    # Upgrade levels (default: Engine 7/13, Suspension 9/14, Tires 9/16, 4WD 10/10 MAX)
    engine_level: int = 7
    suspension_level: int = 9
    tires_level: int = 9
    awd_level: int = 10

    # Vehicle geometry & inertia
    chassis_mass_kg: float = 1.0
    chassis_inertia: float = 1.45
    rear_wheel_x_m: float = -1.05
    front_wheel_x_m: float = 1.10
    wheel_mount_y_m: float = -0.32
    wheel_radius_m: float = 0.44
    suspension_rest_m: float = 0.56
    suspension_min_m: float = 0.22
    suspension_max_m: float = 0.86
    head_local_x_m: float = -0.18
    head_local_y_m: float = 0.92
    head_radius_m: float = 0.30
    chassis_half_width_m: float = 1.32
    chassis_half_height_m: float = 0.40
    com_x_offset_m: float = 0.14

    # Physics constants
    gravity_mps2: float = 15.8
    physics_hz: float = 60.0
    control_hz: float = 10.0
    base_engine_accel_mps2: float = 9.8
    engine_level_accel_gain: float = 1.05
    base_max_wheel_speed_mps: float = 14.5
    engine_level_speed_gain: float = 1.15
    motor_torque_scale: float = 1.0
    reverse_accel_mps2: float = 12.5
    reverse_max_speed_mps: float = 10.0
    base_suspension_k: float = 52.0
    suspension_level_k_gain: float = 2.4
    base_suspension_damping: float = 9.2
    suspension_level_damping_gain: float = 0.55
    base_tire_grip: float = 1.05
    tires_level_grip_gain: float = 0.055
    ground_drive_pitch_torque: float = 2.35
    ground_drive_pitch_scale: float = 0.0
    ground_brake_pitch_scale: float = 0.0
    air_accel_pitch_torque: float = 6.4
    air_brake_pitch_torque: float = 6.8
    angular_damping: float = 1.15
    linear_drag: float = 0.032
    rolling_resistance: float = 0.38
    fuel_burn_per_second: float = 0.03676
    empty_fuel_grace_seconds: float = 2.2
    fuel_can_radius_m: float = 1.25

    @property
    def engine_accel_mps2(self) -> float:
        return self.base_engine_accel_mps2 + (self.engine_level - 1) * self.engine_level_accel_gain

    @property
    def max_wheel_speed_mps(self) -> float:
        return self.base_max_wheel_speed_mps + (self.engine_level - 1) * self.engine_level_speed_gain

    @property
    def suspension_k(self) -> float:
        return self.base_suspension_k + (self.suspension_level - 1) * self.suspension_level_k_gain

    @property
    def suspension_damping(self) -> float:
        return self.base_suspension_damping + (self.suspension_level - 1) * self.suspension_level_damping_gain

    @property
    def tire_grip(self) -> float:
        return self.base_tire_grip + (self.tires_level - 1) * self.tires_level_grip_gain

    @property
    def awd_front_fraction(self) -> float:
        # 4WD level 1 -> 0.15 front share, level 10 MAX -> 0.50 balanced split
        frac = max(0.0, min(1.0, (self.awd_level - 1) / 9.0))
        return 0.15 + 0.35 * frac

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def randomized(self, rng: random.Random, strength: float = 0.12) -> HcrPhysicsConfig:
        """Apply bounded physics domain randomization for sim-to-real transfer."""
        if strength <= 0.0:
            return HcrPhysicsConfig(**asdict(self))
        s = min(0.35, float(strength))

        def jitter(v: float) -> float:
            return v * (1.0 + rng.uniform(-s, s))

        data = asdict(self)
        for key in (
            "gravity_mps2",
            "base_engine_accel_mps2",
            "base_max_wheel_speed_mps",
            "motor_torque_scale",
            "base_suspension_k",
            "base_suspension_damping",
            "base_tire_grip",
            "ground_drive_pitch_torque",
            "air_accel_pitch_torque",
            "air_brake_pitch_torque",
            "chassis_inertia",
            "angular_damping",
        ):
            data[key] = jitter(float(data[key]))
        return HcrPhysicsConfig(**data)


def load_physics_config(path: str | Path | None = None) -> HcrPhysicsConfig:
    """Load calibrated physics config from JSON, falling back to defaults."""
    target = Path(path) if path is not None else DEFAULT_PHYSICS_CONFIG_PATH
    if not target.exists():
        return HcrPhysicsConfig()
    raw = json.loads(target.read_text())
    veh = raw.get("vehicle", {})
    upg = veh.get("upgrades", {})
    phy = raw.get("physics", {})
    return HcrPhysicsConfig(
        engine_level=int(upg.get("engine", 7)),
        suspension_level=int(upg.get("suspension", 9)),
        tires_level=int(upg.get("tires", 9)),
        awd_level=int(upg.get("awd", 10)),
        chassis_mass_kg=float(veh.get("chassis_mass_kg", 1.0)),
        chassis_inertia=float(veh.get("chassis_inertia", 1.45)),
        rear_wheel_x_m=float(veh.get("rear_wheel_x_m", -1.05)),
        front_wheel_x_m=float(veh.get("front_wheel_x_m", 1.10)),
        wheel_mount_y_m=float(veh.get("wheel_mount_y_m", -0.32)),
        wheel_radius_m=float(veh.get("wheel_radius_m", 0.44)),
        suspension_rest_m=float(veh.get("suspension_rest_m", 0.56)),
        suspension_min_m=float(veh.get("suspension_min_m", 0.22)),
        suspension_max_m=float(veh.get("suspension_max_m", 0.86)),
        head_local_x_m=float(veh.get("head_local_x_m", -0.18)),
        head_local_y_m=float(veh.get("head_local_y_m", 0.92)),
        head_radius_m=float(veh.get("head_radius_m", 0.30)),
        chassis_half_width_m=float(veh.get("chassis_half_width_m", 1.32)),
        chassis_half_height_m=float(veh.get("chassis_half_height_m", 0.40)),
        com_x_offset_m=float(veh.get("com_x_offset_m", 0.14)),
        gravity_mps2=float(phy.get("gravity_mps2", 15.8)),
        physics_hz=float(phy.get("physics_hz", 60.0)),
        control_hz=float(phy.get("control_hz", 10.0)),
        base_engine_accel_mps2=float(phy.get("base_engine_accel_mps2", 9.8)),
        engine_level_accel_gain=float(phy.get("engine_level_accel_gain", 1.05)),
        base_max_wheel_speed_mps=float(phy.get("base_max_wheel_speed_mps", 14.5)),
        engine_level_speed_gain=float(phy.get("engine_level_speed_gain", 1.15)),
        motor_torque_scale=float(phy.get("motor_torque_scale", 1.0)),
        reverse_accel_mps2=float(phy.get("reverse_accel_mps2", 12.5)),
        reverse_max_speed_mps=float(phy.get("reverse_max_speed_mps", 10.0)),
        base_suspension_k=float(phy.get("base_suspension_k", 52.0)),
        suspension_level_k_gain=float(phy.get("suspension_level_k_gain", 2.4)),
        base_suspension_damping=float(phy.get("base_suspension_damping", 9.2)),
        suspension_level_damping_gain=float(phy.get("suspension_level_damping_gain", 0.55)),
        base_tire_grip=float(phy.get("base_tire_grip", 1.05)),
        tires_level_grip_gain=float(phy.get("tires_level_grip_gain", 0.055)),
        ground_drive_pitch_torque=float(phy.get("ground_drive_pitch_torque", 2.35)),
        ground_drive_pitch_scale=float(phy.get("ground_drive_pitch_scale", 0.0)),
        ground_brake_pitch_scale=float(phy.get("ground_brake_pitch_scale", 0.0)),
        air_accel_pitch_torque=float(phy.get("air_accel_pitch_torque", 6.4)),
        air_brake_pitch_torque=float(phy.get("air_brake_pitch_torque", 6.8)),
        angular_damping=float(phy.get("angular_damping", 1.15)),
        linear_drag=float(phy.get("linear_drag", 0.032)),
        rolling_resistance=float(phy.get("rolling_resistance", 0.38)),
        fuel_burn_per_second=float(phy.get("fuel_burn_per_second", 0.03676)),
        empty_fuel_grace_seconds=float(phy.get("empty_fuel_grace_seconds", 2.2)),
        fuel_can_radius_m=float(phy.get("fuel_can_radius_m", 1.25)),
    )


@dataclass
class VehicleState:
    x: float = 0.0
    y: float = 1.2
    vx: float = 0.0
    vy: float = 0.0
    theta: float = 0.0
    omega: float = 0.0
    wheel_angle: float = 0.0
    rpm_norm: float = 0.1
    fuel: float = 1.0
    time_s: float = 0.0
    rear_ext: float = 0.56
    front_ext: float = 0.56
    rear_grounded: bool = False
    front_grounded: bool = False
    rear_clearance_radii: float = 0.0
    front_clearance_radii: float = 0.0
    empty_fuel_seconds: float = 0.0
    terminated: bool = False
    termination_cause: str | None = None
    refuels_collected: int = 0
    max_x: float = 0.0


def _wrap_deg(angle_deg: float) -> float:
    return (angle_deg + 180.0) % 360.0 - 180.0


class HcrVehicleSim:
    """Deterministic 2D HCR1 Hill Climber vehicle simulator."""

    def __init__(self, terrain: TerrainSegment, config: HcrPhysicsConfig | None = None) -> None:
        self.terrain = terrain
        self.config = config if config is not None else HcrPhysicsConfig()
        self.state = VehicleState()
        self.reset()

    def reset(self) -> VehicleState:
        self.terrain.reset_fuel_cans()
        sx = self.terrain.start_x
        ground_y = self.terrain.height(sx)
        slope = self.terrain.slope_rad(sx)
        cfg = self.config
        spawn_h = ground_y + cfg.wheel_radius_m + cfg.suspension_rest_m - cfg.wheel_mount_y_m
        self.state = VehicleState(
            x=sx,
            y=spawn_h,
            vx=0.0,
            vy=0.0,
            theta=slope,
            omega=0.0,
            wheel_angle=0.0,
            rpm_norm=0.1,
            fuel=float(self.terrain.initial_fuel),
            time_s=0.0,
            rear_ext=cfg.suspension_rest_m,
            front_ext=cfg.suspension_rest_m,
            rear_grounded=True,
            front_grounded=True,
            rear_clearance_radii=0.0,
            front_clearance_radii=0.0,
            empty_fuel_seconds=0.0,
            terminated=False,
            termination_cause=None,
            refuels_collected=0,
            max_x=sx,
        )
        return self.state

    def _local_to_world(self, lx: float, ly: float) -> tuple[float, float]:
        s = self.state
        ct = math.cos(s.theta)
        st = math.sin(s.theta)
        return (s.x + lx * ct - ly * st, s.y + lx * st + ly * ct)

    def _wheel_world(self, mount_x: float, ext: float) -> tuple[float, float]:
        return self._local_to_world(mount_x, self.config.wheel_mount_y_m - ext)

    def step_physics(self, action: int, dt: float = 1.0 / 60.0) -> dict[str, Any]:
        """Advance vehicle physics by dt seconds (using 2 internal substeps)."""
        substeps = 2
        h = dt / substeps
        refuel_this_step = False
        for _ in range(substeps):
            if self.state.terminated:
                break
            if self._substep(action, h):
                refuel_this_step = True
        return self.measurement_dict(refuel_detected=refuel_this_step)

    def _substep(self, action: int, dt: float) -> bool:
        s = self.state
        cfg = self.config
        m = cfg.chassis_mass_kg
        inertia = cfg.chassis_inertia

        fx = 0.0
        fy = -m * cfg.gravity_mps2
        tau = 0.0

        has_fuel = s.fuel > 0.0
        eff_action = action if has_fuel else 0

        ct = math.cos(s.theta)
        st = math.sin(s.theta)
        # Chassis downward unit vector
        down_x, down_y = (st, -ct)

        # Evaluate rear and front wheels
        wheel_specs = (
            ("rear", cfg.rear_wheel_x_m, 1.0 - cfg.awd_front_fraction),
            ("front", cfg.front_wheel_x_m, cfg.awd_front_fraction),
        )
        grounded_count = 0
        clearances: dict[str, float] = {}
        wheel_grounded: dict[str, bool] = {}

        for name, mount_x, drive_share in wheel_specs:
            mx, my = self._local_to_world(mount_x, cfg.wheel_mount_y_m)
            # Maximum extended wheel center position
            max_wx = mx + down_x * cfg.suspension_max_m
            max_wy = my + down_y * cfg.suspension_max_m
            ground_y = self.terrain.height(max_wx)
            nx, ny = self.terrain.normal(max_wx)
            tx, ty = self.terrain.tangent(max_wx)

            # Vertical gap from bottom of max-extended wheel to terrain
            bottom_y = max_wy - cfg.wheel_radius_m
            penetration = ground_y - bottom_y

            if penetration > 0.0:
                grounded_count += 1
                wheel_grounded[name] = True
                # Compress suspension up to travel limit
                ext = max(cfg.suspension_min_m, cfg.suspension_max_m - penetration)
                compression = max(0.0, cfg.suspension_rest_m - ext)
                extra_bump = max(0.0, cfg.suspension_min_m - (cfg.suspension_max_m - penetration))

                wx = mx + down_x * ext
                wy = my + down_y * ext
                rx, ry = wx - s.x, wy - s.y
                # Velocity of wheel contact point
                vwx = s.vx - s.omega * ry
                vwy = s.vy + s.omega * rx

                v_norm = vwx * nx + vwy * ny
                v_tang = vwx * tx + vwy * ty

                # Spring + damper normal force (+ stiff bump stop at bottom-out)
                fn = cfg.suspension_k * compression + (cfg.suspension_k * 3.8) * extra_bump - cfg.suspension_damping * v_norm
                fn = max(0.0, fn)

                fx += fn * nx
                fy += fn * ny
                tau += rx * (fn * ny) - ry * (fn * nx)

                # Tangential drive / brake / rolling force
                ft = 0.0
                if eff_action == 1:  # accelerate
                    speed_ratio = max(0.0, min(1.0, 1.0 - v_tang / max(1.0, cfg.max_wheel_speed_mps)))
                    # Strong low-end hill-climb torque, tapering smoothly near top speed
                    drive = cfg.engine_accel_mps2 * (0.28 + 0.72 * speed_ratio) * (0.55 + 0.90 * drive_share)
                    ft = drive * m
                elif eff_action == 2:  # brake / reverse
                    if v_tang > 0.4:
                        ft = -cfg.reverse_accel_mps2 * 1.25 * m * 0.65
                    else:
                        rev_ratio = max(0.0, min(1.0, 1.0 + v_tang / max(1.0, cfg.reverse_max_speed_mps)))
                        ft = -cfg.reverse_accel_mps2 * (0.3 + 0.7 * rev_ratio) * (0.55 + 0.90 * drive_share) * m
                else:  # coast
                    ft = -cfg.rolling_resistance * v_tang * m

                # Coulomb friction cap
                max_grip = cfg.tire_grip * max(fn, 0.25 * m * cfg.gravity_mps2)
                ft = max(-max_grip, min(max_grip, ft))

                fx += ft * tx
                fy += ft * ty
                tau += rx * (ft * ty) - ry * (ft * tx)

                # Ground wheelie / pitch reaction torque from engine or braking
                if eff_action == 1:
                    tau += cfg.ground_drive_pitch_torque * drive_share * 0.65
                elif eff_action == 2:
                    tau -= cfg.ground_drive_pitch_torque * 0.55

                if name == "rear":
                    s.rear_ext = ext
                else:
                    s.front_ext = ext
                clearances[name] = max(0.0, (wy - cfg.wheel_radius_m - ground_y) / cfg.wheel_radius_m)
            else:
                wheel_grounded[name] = False
                # Unloaded wheel relaxes smoothly toward rest extension
                cur_ext = s.rear_ext if name == "rear" else s.front_ext
                new_ext = cur_ext + (cfg.suspension_rest_m - cur_ext) * min(1.0, 14.0 * dt)
                if name == "rear":
                    s.rear_ext = new_ext
                else:
                    s.front_ext = new_ext
                wx = mx + down_x * new_ext
                wy = my + down_y * new_ext
                gy = self.terrain.height(wx)
                clearances[name] = max(0.0, (wy - cfg.wheel_radius_m - gy) / cfg.wheel_radius_m)

        # Mid-air pitch control (core HCR1 air-balance mechanic)
        if grounded_count == 0:
            if eff_action == 1:
                tau += cfg.air_accel_pitch_torque * inertia
            elif eff_action == 2:
                tau -= cfg.air_brake_pitch_torque * inertia
        elif grounded_count == 1:
            # Partial air pitch authority during wheelies / nose-rides
            if eff_action == 1:
                tau += 0.45 * cfg.air_accel_pitch_torque * inertia
            elif eff_action == 2:
                tau -= 0.45 * cfg.air_brake_pitch_torque * inertia

        # Chassis belly / bumper collision against sharp crests
        for bx_l, by_l in ((-cfg.chassis_half_width_m, -cfg.chassis_half_height_m),
                           (cfg.chassis_half_width_m, -cfg.chassis_half_height_m)):
            bx, by = self._local_to_world(bx_l, by_l)
            gy = self.terrain.height(bx)
            if by < gy:
                pen = gy - by
                nx, ny = self.terrain.normal(bx)
                rx, ry = bx - s.x, by - s.y
                vb_n = (s.vx - s.omega * ry) * nx + (s.vy + s.omega * rx) * ny
                fn = max(0.0, 140.0 * pen - 16.0 * vb_n)
                fx += fn * nx
                fy += fn * ny
                tau += rx * (fn * ny) - ry * (fn * nx)

        # Drag and angular damping
        fx -= cfg.linear_drag * s.vx * abs(s.vx) * 0.25 + 0.06 * s.vx
        fy -= cfg.linear_drag * s.vy * abs(s.vy) * 0.15
        tau -= cfg.angular_damping * s.omega * inertia

        # Semi-implicit Euler integration
        s.vx += (fx / m) * dt
        s.vy += (fy / m) * dt
        s.omega += (tau / inertia) * dt
        s.omega = max(-9.5, min(9.5, s.omega))
        s.x += s.vx * dt
        s.y += s.vy * dt
        s.theta += s.omega * dt
        # Keep theta wrapped in (-pi, pi]
        s.theta = (s.theta + math.pi) % math.tau - math.pi

        # Prevent backing behind left world boundary
        if s.x < self.terrain.x_min + 4.0:
            s.x = self.terrain.x_min + 4.0
            s.vx = max(0.0, s.vx)

        # Wheel spin & RPM gauge approximation
        s.wheel_angle += (s.vx / max(0.2, cfg.wheel_radius_m)) * dt
        target_rpm = 0.14
        if eff_action == 1:
            target_rpm = min(1.0, 0.55 + 0.45 * abs(s.vx) / max(1.0, cfg.max_wheel_speed_mps))
        elif eff_action == 2:
            target_rpm = min(0.85, 0.35 + 0.35 * abs(s.vx) / max(1.0, cfg.reverse_max_speed_mps))
        s.rpm_norm += (target_rpm - s.rpm_norm) * min(1.0, 8.0 * dt)

        # Fuel burn & can pickup
        burn_mult = 1.06 if eff_action == 1 else (0.94 if eff_action == 2 else 0.88)
        s.fuel = max(0.0, s.fuel - cfg.fuel_burn_per_second * burn_mult * dt)

        refuel_detected = False
        for can in self.terrain.fuel_cans:
            if can["collected"]:
                continue
            dx_c = s.x - can["x"]
            dy_c = s.y - can["y"]
            if dx_c * dx_c + dy_c * dy_c <= cfg.fuel_can_radius_m * cfg.fuel_can_radius_m:
                can["collected"] = True
                s.fuel = 1.0
                s.empty_fuel_seconds = 0.0
                s.refuels_collected += 1
                refuel_detected = True
                break

        s.time_s += dt
        s.rear_grounded = wheel_grounded["rear"]
        s.front_grounded = wheel_grounded["front"]
        s.rear_clearance_radii = clearances["rear"]
        s.front_clearance_radii = clearances["front"]
        if s.x > s.max_x:
            s.max_x = s.x

        # Terminal checks: 1) Driver head/neck impact (flip), 2) Out of fuel
        hx, hy = self._local_to_world(cfg.head_local_x_m, cfg.head_local_y_m)
        head_ground_y = self.terrain.height(hx)
        body_deg = _wrap_deg(math.degrees(s.theta))
        if hy - cfg.head_radius_m <= head_ground_y:
            s.terminated = True
            s.termination_cause = "flip"
        elif abs(body_deg) > 138.0 and (s.y - cfg.chassis_half_height_m <= self.terrain.height(s.x) + 0.12):
            s.terminated = True
            s.termination_cause = "flip"
        elif s.fuel <= 0.0:
            s.empty_fuel_seconds += dt
            if (abs(s.vx) < 0.8 and grounded_count > 0) or s.empty_fuel_seconds >= 2.2:
                s.terminated = True
                s.termination_cause = "fuel_out"

        return refuel_detected

    def measurement_dict(self, *, refuel_detected: bool = False) -> dict[str, Any]:
        """Return exact HCR1-compatible pose, ground, fuel, and distance fields."""
        s = self.state
        rear_c = s.rear_clearance_radii
        front_c = s.front_clearance_radii
        min_c = min(rear_c, front_c)
        max_c = max(rear_c, front_c)
        airborne = (not s.rear_grounded and not s.front_grounded) or min_c >= 0.65
        single_wheel = (s.rear_grounded != s.front_grounded) or (min_c <= 0.55 and max_c >= 1.15)
        slope_under = self.terrain.slope_fit_deg(s.x - 1.5, s.x + 1.5)
        slope_ahead = self.terrain.slope_fit_deg(s.x + 1.4, s.x + 5.2)
        body_deg = _wrap_deg(math.degrees(s.theta))
        ground = {
            "ground_valid": True,
            "rear_clearance_radii": rear_c,
            "front_clearance_radii": front_c,
            "min_wheel_clearance_radii": min_c,
            "max_wheel_clearance_radii": max_c,
            "airborne": bool(airborne),
            "single_wheel_contact": bool(single_wheel),
            "terrain_slope_under_deg": slope_under,
            "terrain_slope_ahead_deg": slope_ahead,
            "valid_terrain_fraction": 1.0,
        }
        return {
            "distance_m": float(s.x - self.terrain.start_x),
            "virtual_distance_m": float(self.terrain.virtual_distance_offset_m + (s.x - self.terrain.start_x)),
            "fuel_fraction": float(s.fuel),
            "body_angle_deg": float(body_deg),
            "rpm_norm": float(s.rpm_norm),
            "speed_mps": float(s.vx),
            "omega_deg_s": float(math.degrees(s.omega)),
            "refuel_detected": bool(refuel_detected),
            "terminated": bool(s.terminated),
            "termination_cause": s.termination_cause,
            "outcome_observation_captured_at": float(s.time_s),
            "ground": ground,
        }

    def render_snapshot(self) -> dict[str, Any]:
        """Compact JSON snapshot for the interactive web canvas."""
        s = self.state
        cfg = self.config
        rw = self._wheel_world(cfg.rear_wheel_x_m, s.rear_ext)
        fw = self._wheel_world(cfg.front_wheel_x_m, s.front_ext)
        hd = self._local_to_world(cfg.head_local_x_m, cfg.head_local_y_m)
        return {
            "x": round(s.x, 3),
            "y": round(s.y, 3),
            "vx": round(s.vx, 3),
            "vy": round(s.vy, 3),
            "theta": round(s.theta, 4),
            "body_angle_deg": round(_wrap_deg(math.degrees(s.theta)), 2),
            "omega": round(s.omega, 3),
            "wheel_angle": round(s.wheel_angle, 3),
            "rpm_norm": round(s.rpm_norm, 3),
            "fuel": round(s.fuel, 4),
            "time_s": round(s.time_s, 3),
            "distance_m": round(s.x - self.terrain.start_x, 2),
            "virtual_distance_m": round(self.terrain.virtual_distance_offset_m + (s.x - self.terrain.start_x), 2),
            "max_distance_m": round(s.max_x - self.terrain.start_x, 2),
            "rear_wheel": [round(rw[0], 3), round(rw[1], 3)],
            "front_wheel": [round(fw[0], 3), round(fw[1], 3)],
            "wheel_radius": cfg.wheel_radius_m,
            "head": [round(hd[0], 3), round(hd[1], 3)],
            "head_radius": cfg.head_radius_m,
            "rear_grounded": s.rear_grounded,
            "front_grounded": s.front_grounded,
            "terminated": s.terminated,
            "termination_cause": s.termination_cause,
            "refuels_collected": s.refuels_collected,
            "terrain_mode": self.terrain.mode,
            "terrain_seed": self.terrain.seed,
            "terrain": self.terrain.to_payload(s.x - 16.0, s.x + 36.0),
        }
