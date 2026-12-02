"""Example dynamical systems for experiments and demos."""

from koopman_response.systems.chaotic_map import ChaoticMap1D
from koopman_response.systems.chaotic_map_2d import NoisyChaoticMap2D
from koopman_response.systems.double_well import DoubleWell2D
from koopman_response.systems.lorenz63 import NoisyLorenz63
from koopman_response.systems.lorenz96 import NoisyLorenz96

__all__ = [
    "ChaoticMap1D",
    "NoisyChaoticMap2D",
    "DoubleWell2D",
    "NoisyLorenz63",
    "NoisyLorenz96",
]
