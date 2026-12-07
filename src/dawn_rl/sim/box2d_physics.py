"""Real Box2D rigid-body HCR1 Hill Climber vehicle simulator.

Combines real HCR1 APK v1.73.3 Box2D parameters (gravity=-10, 60 Hz, Jeep
chassis proportions, driverHead radius=0.33, wheel joint spring/damper) with
Box2D rigid wheel bodies, b2WheelJoint suspension/motors, b2ChainShape terrain,
and a ragdoll driver torso+head with exact b2ContactListener collision sensing.
"""
from __future__ import annotations

import math
from typing import Any

import Box2D
from Box2D import (
    b2ChainShape,
    b2CircleShape,
    b2ContactListener,
    b2DistanceJointDef,
    b2FixtureDef,
    b2PolygonShape,
    b2RevoluteJointDef,
    b2Vec2,
    b2WheelJointDef,
    b2World,
)

from .physics import HcrPhysicsConfig, VehicleState, _wrap_deg
from .terrain import TerrainSegment


CAT_GROUND = 0x0001
CAT_CHASSIS = 0x0002
CAT_WHEEL = 0x0004
CAT_DRIVER = 0x0008


class _HcrContactListener(b2ContactListener):
    """Track per-wheel ground contacts and driver head-to-ground impact."""

    def __init__(self) -> None:
        super().__init__()
        self.rear_contacts = 0
        self.front_contacts = 0
        self.head_hit_ground = False

    def _classify(self, contact) -> tuple[str | None, str | None]:
        a = contact.fixtureA.body.userData
        b = contact.fixtureB.body.userData
        return (a if isinstance(a, str) else None, b if isinstance(b, str) else None)

    def BeginContact(self, contact) -> None:
        a, b = self._classify(contact)
        pair = {a, b}
        if "ground" in pair:
            if "rear_wheel" in pair:
                self.rear_contacts += 1
            elif "front_wheel" in pair:
                self.front_contacts += 1
            elif "head" in pair:
                self.head_hit_ground = True

    def EndContact(self, contact) -> None:
        a, b = self._classify(contact)
        pair = {a, b}
        if "ground" in pair:
            if "rear_wheel" in pair:
                self.rear_contacts = max(0, self.rear_contacts - 1)
            elif "front_wheel" in pair:
                self.front_contacts = max(0, self.front_contacts - 1)


class Box2DHcrVehicleSim:
    """Real Box2D HCR1 vehicle simulation with rotating wheels, suspension, and ragdoll driver."""

    engine_name = "box2d"

    def __init__(self, terrain: TerrainSegment, config: HcrPhysicsConfig | None = None) -> None:
        self.terrain = terrain
        self.config = config if config is not None else HcrPhysicsConfig()
        self.world: b2World | None = None
        self.listener: _HcrContactListener | None = None
        self.chassis = None
        self.rear_wheel = None
        self.front_wheel = None
        self.rear_joint = None
        self.front_joint = None
        self.torso = None
        self.head = None
        self.state = VehicleState()
        self.reset()

    def reset(self, *, initial_speed_mps: float = 0.0) -> VehicleState:
        self.terrain.reset_fuel_cans()
        cfg = self.config
        self.listener = _HcrContactListener()
        self.world = b2World(gravity=(0.0, -cfg.gravity_mps2), doSleep=False)
        self.world.contactListener = self.listener

        # 1) Static terrain as a continuous b2ChainShape (APK countryside friction=0.60)
        verts = [
            (float(self.terrain.x_min + i * self.terrain.dx), float(h))
            for i, h in enumerate(self.terrain.heights)
        ]
        ground_body = self.world.CreateStaticBody(position=(0.0, 0.0))
        ground_body.userData = "ground"
        ground_body.CreateFixture(
            b2FixtureDef(
                shape=b2ChainShape(vertices_chain=verts),
                friction=0.60,
                restitution=0.05,
                categoryBits=CAT_GROUND,
                maskBits=CAT_CHASSIS | CAT_WHEEL | CAT_DRIVER,
            )
        )
        # Left boundary wall so the car cannot back off the world edge
        wall_x = self.terrain.x_min + 2.0
        wall_body = self.world.CreateStaticBody(position=(wall_x, 0.0))
        wall_body.userData = "wall"
        wall_body.CreateFixture(
            b2FixtureDef(
                shape=b2PolygonShape(box=(0.5, 200.0)),
                friction=0.2,
                restitution=0.0,
                categoryBits=CAT_GROUND,
                maskBits=CAT_CHASSIS | CAT_WHEEL,
            )
        )

        # 2) Jeep chassis body (real HCR1 chassis_jeep proportions)
        sx = float(self.terrain.start_x)
        gy = float(self.terrain.height(sx))
        slope = float(self.terrain.slope_rad(sx))
        mount_y = -0.58
        spawn_y = gy + cfg.wheel_radius_m - mount_y + 0.06

        self.chassis = self.world.CreateDynamicBody(
            position=(sx, spawn_y),
            angle=slope,
            angularDamping=max(0.15, 0.85 * cfg.angular_damping),
            linearDamping=0.06,
        )
        self.chassis.userData = "chassis"
        # Lower hull + front hood + rear fender (real HCR1 chassis_jeep mass ~6.2 kg)
        # Scale density with chassis_inertia so domain randomization actually affects inertia.
        inertia_scale = max(0.7, min(1.4, cfg.chassis_inertia / 1.013))
        hull_verts = [
            (-1.54, -0.36),
            (1.52, -0.36),
            (1.52, 0.14),
            (0.42, 0.34),
            (-1.42, 0.34),
            (-1.54, 0.12),
        ]
        self.chassis.CreateFixture(
            b2FixtureDef(
                shape=b2PolygonShape(vertices=hull_verts),
                density=2.2 * inertia_scale,
                friction=0.45,
                restitution=0.02,
                categoryBits=CAT_CHASSIS,
                maskBits=CAT_GROUND,
            )
        )
        # Ballast sets center-of-mass longitudinal bias (default +0.14 forward for
        # classic Red Jeep; rearward for tuned Garage Hill Climber).
        self.chassis.CreateFixture(
            b2FixtureDef(
                shape=b2PolygonShape(box=(1.15, 0.14, (cfg.com_x_offset_m, -0.30), 0.0)),
                density=3.2 * inertia_scale,
                friction=0.4,
                restitution=0.01,
                categoryBits=CAT_CHASSIS,
                maskBits=CAT_GROUND,
            )
        )

        # 3) Rear and front dynamic wheel bodies + b2WheelJoint suspension/motors
        # APK gravel friction=0.60 combined with wheel friction ~1.16 -> sqrt(0.60*1.16)=0.83
        wheel_friction = max(0.55, cfg.base_tire_grip + cfg.tires_level_grip_gain * (cfg.tires_level - 1))
        k_scale = max(0.7, min(1.4, cfg.base_suspension_k / 36.0))
        d_scale = max(0.7, min(1.4, cfg.base_suspension_damping / 5.4))
        susp_freq = (3.0 + 0.14 * (cfg.suspension_level - 1)) * math.sqrt(k_scale)
        # APK base wheel_springDampingRatio = 0.22 -> ~0.36 at Suspension 9 (matches real bounce)
        susp_damp = min(0.75, (0.22 + 0.018 * (cfg.suspension_level - 1)) * d_scale)

        ct, st = math.cos(slope), math.sin(slope)

        def make_wheel(local_x: float, local_y: float, tag: str):
            wx = sx + local_x * ct - local_y * st
            wy = spawn_y + local_x * st + local_y * ct
            wbody = self.world.CreateDynamicBody(
                position=(wx, wy),
                angle=0.0,
                angularDamping=1.1,
                linearDamping=0.02,
            )
            wbody.userData = tag
            wbody.CreateFixture(
                b2FixtureDef(
                    shape=b2CircleShape(radius=cfg.wheel_radius_m),
                    density=1.10,
                    friction=wheel_friction,
                    restitution=0.08,
                    categoryBits=CAT_WHEEL,
                    maskBits=CAT_GROUND,
                )
            )
            jdef = b2WheelJointDef()
            jdef.Initialize(self.chassis, wbody, wbody.worldCenter, b2Vec2(-st, ct))
            jdef.frequencyHz = susp_freq
            jdef.dampingRatio = susp_damp
            jdef.enableMotor = False
            jdef.motorSpeed = 0.0
            jdef.maxMotorTorque = 0.0
            joint = self.world.CreateJoint(jdef)
            return wbody, joint

        self.rear_wheel, self.rear_joint = make_wheel(cfg.rear_wheel_x_m, mount_y, "rear_wheel")
        self.front_wheel, self.front_joint = make_wheel(cfg.front_wheel_x_m, mount_y, "front_wheel")

        # 4) Ragdoll driver torso + head (matching HCR1 modifier_props.json + alexzh3 joints)
        def to_world(lx: float, ly: float) -> tuple[float, float]:
            return (sx + lx * ct - ly * st, spawn_y + lx * st + ly * ct)

        torso_pos = to_world(cfg.head_local_x_m, 0.42)
        self.torso = self.world.CreateDynamicBody(position=torso_pos, angle=slope, angularDamping=1.5)
        self.torso.userData = "torso"
        self.torso.CreateFixture(
            b2FixtureDef(
                shape=b2PolygonShape(box=(0.18, 0.28)),
                density=0.08,
                friction=0.1,
                restitution=0.05,
                categoryBits=CAT_DRIVER,
                maskBits=CAT_GROUND,
            )
        )
        # Seat hinge + spring stabilizer
        seat_anchor = to_world(cfg.head_local_x_m, 0.14)
        rj_tc = b2RevoluteJointDef()
        rj_tc.Initialize(self.chassis, self.torso, seat_anchor)
        rj_tc.enableLimit = True
        rj_tc.lowerAngle = -0.45
        rj_tc.upperAngle = 0.45
        self.world.CreateJoint(rj_tc)

        dj_tc = b2DistanceJointDef()
        dj_tc.Initialize(
            self.chassis, self.torso,
            to_world(cfg.head_local_x_m + 0.65, 0.18),
            to_world(cfg.head_local_x_m, 0.64),
        )
        dj_tc.frequencyHz = 5.0
        dj_tc.dampingRatio = 0.30
        self.world.CreateJoint(dj_tc)

        head_pos = to_world(cfg.head_local_x_m, cfg.head_local_y_m)
        self.head = self.world.CreateDynamicBody(position=head_pos, angle=slope, angularDamping=2.0)
        self.head.userData = "head"
        self.head.CreateFixture(
            b2FixtureDef(
                shape=b2CircleShape(radius=cfg.head_radius_m),
                density=0.04,
                friction=0.2,
                restitution=0.05,
                categoryBits=CAT_DRIVER,
                maskBits=CAT_GROUND,
            )
        )
        neck_anchor = to_world(cfg.head_local_x_m, 0.68)
        rj_ht = b2RevoluteJointDef()
        rj_ht.Initialize(self.torso, self.head, neck_anchor)
        rj_ht.enableLimit = True
        rj_ht.lowerAngle = -0.35
        rj_ht.upperAngle = 0.35
        self.world.CreateJoint(rj_ht)

        dj_ht = b2DistanceJointDef()
        dj_ht.Initialize(
            self.torso, self.head,
            to_world(cfg.head_local_x_m, 0.25),
            head_pos,
        )
        dj_ht.frequencyHz = 6.0
        dj_ht.dampingRatio = 0.35
        self.world.CreateJoint(dj_ht)

        self.state = VehicleState(
            x=sx,
            y=spawn_y,
            vx=0.0,
            vy=0.0,
            theta=slope,
            omega=0.0,
            wheel_angle=0.0,
            rpm_norm=0.1,
            fuel=float(self.terrain.initial_fuel),
            time_s=0.0,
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
        # Settle gently onto wheels for 3 ticks, then apply optional mid-race entry velocity
        for _ in range(3):
            self.world.Step(1.0 / 60.0, 8, 3)
        if initial_speed_mps > 0.0:
            v0 = float(initial_speed_mps)
            tx, ty = math.cos(slope), math.sin(slope)
            for body in (self.chassis, self.rear_wheel, self.front_wheel, self.torso, self.head):
                body.linearVelocity = (v0 * tx, v0 * ty)
            w0 = -v0 / max(0.2, cfg.wheel_radius_m)
            self.rear_wheel.angularVelocity = w0
            self.front_wheel.angularVelocity = w0
        self._sync_state(dt=0.0, eff_action=0)
        self.state.time_s = 0.0
        self.state.max_x = self.state.x
        return self.state

    def set_wheelie_pose(
        self,
        *,
        x_hill: float,
        angle_deg: float,
        omega_deg_s: float,
        speed_mps: float,
    ) -> VehicleState:
        """Place the vehicle on a steep uphill in a recoverable wheelie or pitch-up kick pose."""
        cfg = self.config
        self.terrain.start_x = float(x_hill)
        self.reset(initial_speed_mps=0.0)
        th = math.radians(float(angle_deg))
        ct, st = math.cos(th), math.sin(th)
        slope_r = float(self.terrain.slope_rad(x_hill))
        mount_y = -0.58
        rwx = float(x_hill) + cfg.rear_wheel_x_m * math.cos(slope_r)
        rwy = float(self.terrain.height(rwx)) + cfg.wheel_radius_m + 0.08
        cx = rwx - (cfg.rear_wheel_x_m * ct - mount_y * st)
        cy = rwy - (cfg.rear_wheel_x_m * st + mount_y * ct)
        vx = float(speed_mps) * math.cos(slope_r)
        vy = float(speed_mps) * math.sin(slope_r)
        om = math.radians(float(omega_deg_s))
        self.chassis.position = (cx, cy)
        self.chassis.angle = th
        self.chassis.linearVelocity = (vx, vy)
        self.chassis.angularVelocity = om
        for body, lx, ly in (
            (self.rear_wheel, cfg.rear_wheel_x_m, mount_y),
            (self.front_wheel, cfg.front_wheel_x_m, mount_y),
            (self.torso, cfg.head_local_x_m, 0.42),
            (self.head, cfg.head_local_x_m, cfg.head_local_y_m),
        ):
            rx = lx * ct - ly * st
            ry = lx * st + ly * ct
            body.position = (cx + rx, cy + ry)
            body.angle = th
            body.linearVelocity = (vx - om * ry, vy + om * rx)
            body.angularVelocity = om
        w0 = -float(speed_mps) / max(0.2, cfg.wheel_radius_m)
        self.rear_wheel.angularVelocity = w0
        self.front_wheel.angularVelocity = w0
        self.listener.rear_contacts = 0
        self.listener.front_contacts = 0
        self.listener.head_hit_ground = False
        self.state.terminated = False
        self.state.termination_cause = None
        self._sync_state(dt=0.0, eff_action=1)
        self.state.time_s = 0.0
        self.state.max_x = self.state.x
        return self.state

    def set_planted_pose(
        self,
        *,
        x_hill: float,
        speed_mps: float,
    ) -> VehicleState:
        """Place the vehicle planted on both wheels on a terrain slope with given speed."""
        self.terrain.start_x = float(x_hill)
        return self.reset(initial_speed_mps=float(speed_mps))

    def step_physics(self, action: int, dt: float = 1.0 / 60.0) -> dict[str, Any]:
        """Advance Box2D world by dt seconds (default 1/60s, 8 vel / 3 pos iters)."""
        s = self.state
        if s.terminated:
            return self.measurement_dict(refuel_detected=False)

        cfg = self.config
        has_fuel = s.fuel > 0.0
        eff_action = action if has_fuel else 0

        rear_g = self.listener.rear_contacts > 0
        front_g = self.listener.front_contacts > 0
        grounded_count = int(rear_g) + int(front_g)

        # Engine torque & wheel speed targets (negative omega = forward roll in y-up Box2D)
        # Box2D b2WheelJoint naturally produces equal-and-opposite wheelie reaction torque on
        # the chassis, so grounded driving needs no extra artificial pitch torque.
        max_wheel_omega = cfg.max_wheel_speed_mps / max(0.2, cfg.wheel_radius_m)
        rev_wheel_omega = cfg.reverse_max_speed_mps / max(0.2, cfg.wheel_radius_m)
        total_motor_torque = (
            (32.0 + 3.6 * (cfg.engine_level - 1) * (cfg.base_engine_accel_mps2 / 7.6))
            * cfg.motor_torque_scale
        )
        front_share = cfg.awd_front_fraction
        rear_share = 1.0 - front_share

        if eff_action == 1:  # Accelerate (gas)
            self.rear_joint.motorEnabled = True
            self.front_joint.motorEnabled = True
            self.rear_joint.motorSpeed = -max_wheel_omega
            self.front_joint.motorSpeed = -max_wheel_omega
            self.rear_joint.maxMotorTorque = total_motor_torque * (0.45 + 0.85 * rear_share)
            self.front_joint.maxMotorTorque = total_motor_torque * (0.45 + 0.85 * front_share)
            # Mid-air & optional grounded wheelie pitch torque (zero for classic Red Jeep default)
            slope_deg = math.degrees(self.terrain.slope_rad(float(self.chassis.position.x)))
            rel_pitch_deg = _wrap_deg(math.degrees(float(self.chassis.angle)) - slope_deg)
            if grounded_count == 0:
                self.chassis.ApplyTorque(0.58 * cfg.air_accel_pitch_torque * self.chassis.inertia, True)
            elif rear_g and not front_g:
                # Real Android steep uphill wheel-lift (sl>=20 deg) stays controllable at small
                # lift angles, then accelerates rapidly into a backflip once rel_pitch opens
                # past ~18 deg; keep a modest floor below 18 deg and full torque above 18 deg.
                rw_uphill_scale = (
                    max(0.12, 1.0 - 0.0625 * (slope_deg - 10.0))
                    if (slope_deg > 10.0 and rel_pitch_deg < 18.0)
                    else 1.0
                )
                pitch_t = (
                    0.10 * cfg.air_accel_pitch_torque
                    + 1.35 * rw_uphill_scale * cfg.ground_drive_pitch_scale * cfg.ground_drive_pitch_torque
                )
                self.chassis.ApplyTorque(pitch_t * self.chassis.inertia, True)
            elif front_g and not rear_g:
                # Front-wheel-only endo/nosedive: no rear-wheelie reaction torque;
                # front wheel motor already adds natural Box2D reaction torque.
                self.chassis.ApplyTorque(0.12 * cfg.air_accel_pitch_torque * self.chassis.inertia, True)
            elif cfg.ground_drive_pitch_scale > 0.0:
                # Real Android steep planted uphill (sl>=20 deg) stays planted at 35..42 deg
                # under full GAS without artificial flip; Box2D motor reaction torque + rearward
                # CoM already supply the real planted uphill pitch.
                uphill_scale = (
                    max(0.0, 1.0 - (slope_deg - 6.0) / 14.0)
                    if (slope_deg > 6.0 and rel_pitch_deg < 14.0)
                    else 1.0
                )
                self.chassis.ApplyTorque(
                    cfg.ground_drive_pitch_scale * uphill_scale * cfg.ground_drive_pitch_torque * self.chassis.inertia,
                    True,
                )
        elif eff_action == 2:  # Brake / reverse (0.85x forward torque, matching HCR1)
            self.rear_joint.motorEnabled = True
            self.front_joint.motorEnabled = True
            self.rear_joint.motorSpeed = rev_wheel_omega
            self.front_joint.motorSpeed = rev_wheel_omega
            self.rear_joint.maxMotorTorque = total_motor_torque * 0.85 * (0.45 + 0.85 * rear_share)
            self.front_joint.maxMotorTorque = total_motor_torque * 0.85 * (0.45 + 0.85 * front_share)
            if grounded_count == 0:
                self.chassis.ApplyTorque(-0.62 * cfg.air_brake_pitch_torque * self.chassis.inertia, True)
            elif rear_g and not front_g:
                # Real Android rear-wheel-only braking while moving forward over flat/crest/downhill
                # slams the nose down hard (-200..-410 deg/s in live runs); keep steep-uphill and
                # low-speed wheelie arrest unchanged so uphill wheelie braking stays smooth.
                vx_now = float(self.chassis.linearVelocity.x)
                slope_now = math.degrees(self.terrain.slope_rad(float(self.chassis.position.x)))
                fwd_slam = min(1.0, max(0.0, (vx_now - 2.0) / 8.0)) if slope_now <= 6.0 else 0.0
                pitch_t = (
                    (0.12 + 0.72 * fwd_slam) * cfg.air_brake_pitch_torque
                    + cfg.ground_brake_pitch_scale * cfg.ground_drive_pitch_torque
                )
                self.chassis.ApplyTorque(-pitch_t * self.chassis.inertia, True)
            elif front_g and not rear_g:
                # Front-wheel-only braking while moving forward nose-down vaults the
                # lifted rear forward (endo pitch-down, matching live Android).
                vx_now = float(self.chassis.linearVelocity.x)
                ang_now = float(self.chassis.angle)
                if vx_now > 1.5 and ang_now < -0.15:
                    pitch_t = (
                        1.15 * cfg.air_brake_pitch_torque
                        + 1.50 * cfg.ground_brake_pitch_scale * cfg.ground_drive_pitch_torque
                    )
                else:
                    pitch_t = (
                        0.12 * cfg.air_brake_pitch_torque
                        + cfg.ground_brake_pitch_scale * cfg.ground_drive_pitch_torque
                    )
                self.chassis.ApplyTorque(-pitch_t * self.chassis.inertia, True)
            elif cfg.ground_brake_pitch_scale > 0.0:
                self.chassis.ApplyTorque(
                    -cfg.ground_brake_pitch_scale * cfg.ground_drive_pitch_torque * self.chassis.inertia,
                    True,
                )
        else:  # Coast
            self.rear_joint.motorEnabled = False
            self.front_joint.motorEnabled = False
            self.rear_joint.maxMotorTorque = 0.0
            self.front_joint.maxMotorTorque = 0.0

        # Mild quadratic aero drag + realistic tire rolling resistance when grounded
        vx, vy = self.chassis.linearVelocity
        if abs(vx) > 0.1 or abs(vy) > 0.1:
            drag_x = -cfg.linear_drag * vx * abs(vx) * 0.45
            drag_y = -cfg.linear_drag * vy * abs(vy) * 0.20
            if grounded_count > 0 and abs(vx) > 0.1 and cfg.rolling_resistance > 0.0:
                roll_scale = 0.5 * grounded_count
                drag_x -= cfg.rolling_resistance * self.chassis.mass * (1.0 if vx > 0.0 else -1.0) * roll_scale
            self.chassis.ApplyForceToCenter((drag_x, drag_y), True)

        self.world.Step(dt, 8, 3)

        # Constant real HCR1 fuel burn rate (~0.0252/s = 39.6s tank, independent of action)
        s.fuel = max(0.0, s.fuel - cfg.fuel_burn_per_second * dt)

        cx, cy = float(self.chassis.position.x), float(self.chassis.position.y)
        refuel_detected = False
        for can in self.terrain.fuel_cans:
            if can["collected"]:
                continue
            dx_c = cx - can["x"]
            dy_c = cy - can["y"]
            if dx_c * dx_c + dy_c * dy_c <= cfg.fuel_can_radius_m * cfg.fuel_can_radius_m:
                can["collected"] = True
                pre_fuel = s.fuel
                s.fuel = 1.0
                s.empty_fuel_seconds = 0.0
                s.refuels_collected += 1
                # Match RefuelTracker minimum increase (fuel <= 0.941 before pickup)
                refuel_detected = pre_fuel <= 0.941
                break

        self._sync_state(dt=dt, eff_action=eff_action)

        # Terminal checks: 1) Driver head touched ground (flip / neck snap), 2) Out of fuel
        body_deg = _wrap_deg(math.degrees(s.theta))
        if self.listener.head_hit_ground:
            s.terminated = True
            s.termination_cause = "flip"
        elif (self.head.position.y - cfg.head_radius_m) <= self.terrain.height(self.head.position.x) - 0.02:
            s.terminated = True
            s.termination_cause = "flip"
        elif abs(body_deg) > 142.0 and (cy - 0.36 <= self.terrain.height(cx) + 0.15):
            s.terminated = True
            s.termination_cause = "flip"
        elif s.fuel <= 0.0:
            s.empty_fuel_seconds += dt
            if (abs(s.vx) < 0.8 and (s.rear_grounded or s.front_grounded) and s.empty_fuel_seconds >= 1.0) or s.empty_fuel_seconds >= cfg.empty_fuel_grace_seconds:
                s.terminated = True
                s.termination_cause = "fuel_out"

        return self.measurement_dict(refuel_detected=refuel_detected)

    def _sync_state(self, *, dt: float, eff_action: int) -> None:
        s = self.state
        cfg = self.config
        s.x = float(self.chassis.position.x)
        s.y = float(self.chassis.position.y)
        s.vx = float(self.chassis.linearVelocity.x)
        s.vy = float(self.chassis.linearVelocity.y)
        s.theta = (float(self.chassis.angle) + math.pi) % math.tau - math.pi
        s.omega = float(self.chassis.angularVelocity)
        s.wheel_angle = float(-self.rear_wheel.angle)

        rwx, rwy = float(self.rear_wheel.position.x), float(self.rear_wheel.position.y)
        fwx, fwy = float(self.front_wheel.position.x), float(self.front_wheel.position.y)
        r_gy = self.terrain.height(rwx)
        f_gy = self.terrain.height(fwx)
        s.rear_grounded = self.listener.rear_contacts > 0
        s.front_grounded = self.listener.front_contacts > 0
        raw_rear_c = (rwy - cfg.wheel_radius_m - r_gy) / cfg.wheel_radius_m
        raw_front_c = (fwy - cfg.wheel_radius_m - f_gy) / cfg.wheel_radius_m
        s.rear_clearance_radii = max(-0.15, raw_rear_c)
        s.front_clearance_radii = max(-0.15, raw_front_c)

        # Smooth RPM gauge from wheel angular velocity
        wheel_omega = 0.5 * (abs(float(self.rear_wheel.angularVelocity)) + abs(float(self.front_wheel.angularVelocity)))
        max_w = cfg.max_wheel_speed_mps / max(0.2, cfg.wheel_radius_m)
        target_rpm = min(1.0, 0.12 + 0.88 * (wheel_omega / max(1.0, max_w)))
        if eff_action == 1:
            target_rpm = max(target_rpm, 0.48)
        s.rpm_norm += (target_rpm - s.rpm_norm) * min(1.0, 10.0 * max(dt, 1.0 / 60.0))

        s.time_s += dt
        if s.x > s.max_x:
            s.max_x = s.x

    def measurement_dict(self, *, refuel_detected: bool = False) -> dict[str, Any]:
        s = self.state
        rear_c = s.rear_clearance_radii
        front_c = s.front_clearance_radii
        min_c = min(rear_c, front_c)
        max_c = max(rear_c, front_c)
        # Match pose_vision.py:194-196 thresholds exactly (no 1mm bounce false triggers)
        airborne = (not s.rear_grounded and not s.front_grounded) and min_c >= 0.65
        single_wheel = (min_c <= 0.55 and max_c >= 1.15)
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
            "rear_wheel_omega": float(self.rear_wheel.angularVelocity),
            "front_wheel_omega": float(self.front_wheel.angularVelocity),
            "refuel_detected": bool(refuel_detected),
            "terminated": bool(s.terminated),
            "termination_cause": s.termination_cause,
            "outcome_observation_captured_at": float(s.time_s),
            "ground": ground,
        }

    def render_snapshot(self) -> dict[str, Any]:
        s = self.state
        cfg = self.config
        rw = (float(self.rear_wheel.position.x), float(self.rear_wheel.position.y))
        fw = (float(self.front_wheel.position.x), float(self.front_wheel.position.y))
        hd = (float(self.head.position.x), float(self.head.position.y))
        tr = (float(self.torso.position.x), float(self.torso.position.y))
        return {
            "engine": self.engine_name,
            "x": round(s.x, 3),
            "y": round(s.y, 3),
            "vx": round(s.vx, 3),
            "vy": round(s.vy, 3),
            "theta": round(s.theta, 4),
            "body_angle_deg": round(_wrap_deg(math.degrees(s.theta)), 2),
            "omega": round(s.omega, 3),
            "wheel_angle": round(float(-self.rear_wheel.angle), 3),
            "rear_wheel_angle": round(float(-self.rear_wheel.angle), 3),
            "front_wheel_angle": round(float(-self.front_wheel.angle), 3),
            "rpm_norm": round(s.rpm_norm, 3),
            "fuel": round(s.fuel, 4),
            "time_s": round(s.time_s, 3),
            "distance_m": round(s.x - self.terrain.start_x, 2),
            "virtual_distance_m": round(self.terrain.virtual_distance_offset_m + (s.x - self.terrain.start_x), 2),
            "max_distance_m": round(s.max_x - self.terrain.start_x, 2),
            "rear_wheel": [round(rw[0], 3), round(rw[1], 3)],
            "front_wheel": [round(fw[0], 3), round(fw[1], 3)],
            "wheel_radius": cfg.wheel_radius_m,
            "torso": [round(tr[0], 3), round(tr[1], 3)],
            "torso_angle": round(float(self.torso.angle), 4),
            "head": [round(hd[0], 3), round(hd[1], 3)],
            "head_angle": round(float(self.head.angle), 4),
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
