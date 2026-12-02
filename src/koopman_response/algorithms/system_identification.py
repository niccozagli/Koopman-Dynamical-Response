from __future__ import annotations

import numpy as np


def koopman_lifted_drift(
    discrete_eigenvalues: np.ndarray,
    right_eigvecs: np.ndarray,
    observable_values: np.ndarray,
    dt_eff: float,
    reliable_mask: np.ndarray,
    rcond: float = 1e-10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Estimate drift by applying the Koopman generator to a lifted observable.

    Given Koopman eigenfunction values Phi, generator eigenvalues lambda, and
    an observable g represented as Phi @ modes, this computes

        Lg ~= Phi @ diag(lambda) @ modes.

    For coordinate observables of an SDE, Lg is the drift. Rows marked
    unreliable are excluded from the mode fit and returned as NaN.
    """
    if dt_eff <= 0:
        raise ValueError("dt_eff must be positive")
    if rcond < 0:
        raise ValueError("rcond must be non-negative")

    discrete_eigenvalues = np.asarray(discrete_eigenvalues, dtype=np.complex128)
    right_eigvecs = np.asarray(right_eigvecs, dtype=np.complex128)
    observable_values = np.asarray(observable_values)
    reliable_mask = np.asarray(reliable_mask, dtype=bool)

    if discrete_eigenvalues.ndim != 1:
        raise ValueError("discrete_eigenvalues must be 1D")
    if right_eigvecs.ndim != 2:
        raise ValueError("right_eigvecs must be 2D")
    if right_eigvecs.shape[1] != discrete_eigenvalues.shape[0]:
        raise ValueError("right_eigvecs columns must match discrete_eigenvalues")
    if observable_values.ndim == 1:
        observable_was_1d = True
        observable_values = observable_values[:, None]
    elif observable_values.ndim == 2:
        observable_was_1d = False
    else:
        raise ValueError("observable_values must be 1D or 2D")
    if observable_values.shape[0] != right_eigvecs.shape[0]:
        raise ValueError("observable_values rows must match right_eigvecs rows")
    if reliable_mask.shape != (right_eigvecs.shape[0],):
        raise ValueError("reliable_mask must have shape (n_points,)")
    if not np.any(reliable_mask):
        raise ValueError("At least one reliable point is required")

    generator_eigenvalues = np.log(discrete_eigenvalues) / dt_eff
    modes, *_ = np.linalg.lstsq(
        right_eigvecs[reliable_mask],
        observable_values[reliable_mask],
        rcond=rcond,
    )

    drift = np.full(
        observable_values.shape,
        np.nan + 0.0j,
        dtype=np.result_type(right_eigvecs, generator_eigenvalues, modes),
    )
    drift[reliable_mask] = (
        right_eigvecs[reliable_mask] * generator_eigenvalues[None, :]
    ) @ modes

    if observable_was_1d:
        return drift[:, 0], generator_eigenvalues, modes[:, 0]
    return drift, generator_eigenvalues, modes
