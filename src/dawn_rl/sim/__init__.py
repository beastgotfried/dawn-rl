"""Synthetic HCR1 physics simulator and frozen-CNN decision-layer RL pipeline."""

from .box2d_physics import Box2DHcrVehicleSim
from .physics import HcrPhysicsConfig, HcrVehicleSim, VehicleState, load_physics_config
from .terrain import CURRICULUM_MODES, TerrainSegment, generate_terrain
from .env import SyntheticHcrEnv

__all__ = [
    "Box2DHcrVehicleSim",
    "CURRICULUM_MODES",
    "HcrPhysicsConfig",
    "HcrVehicleSim",
    "SyntheticHcrEnv",
    "TerrainSegment",
    "VehicleState",
    "generate_terrain",
    "load_physics_config",
]
