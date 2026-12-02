"""Top-level package for KoopmanResponse."""

from koopman_response.algorithms.dictionaries import (
    ChebyshevDictionary,
    Dictionary,
    FourierDictionary,
    UlamDictionary,
)
from koopman_response.algorithms.edmd import EDMD
from koopman_response.algorithms.kdmd import KernelDMD
from koopman_response.algorithms.kernels import (
    GaussianKernel,
    Kernel,
    PolynomialKernel,
    WeightedGaussianKernel,
)
from koopman_response.algorithms.regularization import TSVDRegularizer
from koopman_response.algorithms.spectrum import (
    KoopmanSpectrumEDMD,
    KoopmanSpectrumKDMD,
)
from koopman_response.algorithms.system_identification import koopman_lifted_drift
from koopman_response.systems.chaotic_map import ChaoticMap1D
from koopman_response.systems.chaotic_map_2d import NoisyChaoticMap2D
from koopman_response.systems.double_well import DoubleWell2D
from koopman_response.systems.lorenz63 import NoisyLorenz63
from koopman_response.systems.lorenz96 import NoisyLorenz96

__all__ = [
    "ChebyshevDictionary",
    "Dictionary",
    "FourierDictionary",
    "UlamDictionary",
    "EDMD",
    "Kernel",
    "GaussianKernel",
    "WeightedGaussianKernel",
    "PolynomialKernel",
    "KernelDMD",
    "TSVDRegularizer",
    "KoopmanSpectrumEDMD",
    "KoopmanSpectrumKDMD",
    "koopman_lifted_drift",
    "ChaoticMap1D",
    "NoisyChaoticMap2D",
    "DoubleWell2D",
    "NoisyLorenz63",
    "NoisyLorenz96",
]
