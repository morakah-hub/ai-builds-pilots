"""AWRAS-X 1v1 Arcade Laser-Tag Dogfight Arena."""
from .airframe import AWRAS_X_PARAMS, BlasterConfig, Bolt, DogfightArena, make_awras_x_params
from .env import DogfightArenaEnv, OBS_DIM
from .opponents import make_opponent

__all__ = [
    "AWRAS_X_PARAMS",
    "BlasterConfig",
    "Bolt",
    "DogfightArena",
    "DogfightArenaEnv",
    "OBS_DIM",
    "make_awras_x_params",
    "make_opponent",
]
