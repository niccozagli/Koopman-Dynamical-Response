"""Two-dimensional stochastic double-well system."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

try:
    from numba import njit

    _NUMBA_AVAILABLE = True
except Exception:  # pragma: no cover - optional dependency
    _NUMBA_AVAILABLE = False

    def njit(*_args, **_kwargs):  # type: ignore
        def _wrap(func):
            return func

        return _wrap


@njit(cache=True)
def _integrate_double_well_trajectory(
    sigma: float,
    dt: float,
    alpha: float,
    n_steps: int,
    thin: int,
    x0: np.ndarray,
    seed: int,
) -> np.ndarray:
    if seed >= 0:
        np.random.seed(seed)

    n_saves = n_steps // thin + 1
    if n_steps % thin != 0:
        n_saves += 1

    traj = np.zeros((n_saves, 2), dtype=np.float64)
    x = x0[0]
    y = x0[1]
    traj[0, 0] = x
    traj[0, 1] = y

    sqrt_dt = np.sqrt(dt)
    save_index = 1
    for step in range(1, n_steps + 1):
        drift_x = -4.0 * x * (x * x - 1.0) + alpha * y
        drift_y = -2.0 * y + alpha * (x - x * x * x)

        x = x + dt * drift_x + sigma * sqrt_dt * np.random.normal(0.0, 1.0)
        y = y + dt * drift_y + sigma * sqrt_dt * np.random.normal(0.0, 1.0)

        if step % thin == 0 or step == n_steps:
            traj[save_index, 0] = x
            traj[save_index, 1] = y
            save_index += 1

    return traj


@dataclass
class DoubleWell2D:
    """
    Two-dimensional overdamped Langevin dynamics in a double-well potential.

    The potential is

        V(x, y) = (x^2 - 1)^2 + y^2

    and the Euler-Maruyama update is

        z_{k+1} = z_k + dt * b(z_k) + sigma * sqrt(dt) * xi_k.

    where

        b(x, y) = -grad V(x, y) + alpha * (y, x - x^3).
    """

    sigma: float = 0.7
    dt: float = 1e-3
    alpha: float = 0.0

    def potential(self, data: np.ndarray) -> np.ndarray:
        """
        Evaluate V(x, y) = (x^2 - 1)^2 + y^2.

        Accepts a single point with shape (2,) or a batch with shape (n, 2).
        """
        arr = np.asarray(data, dtype=float)
        if arr.shape[-1] != 2:
            raise ValueError("data must have shape (2,) or (n_samples, 2)")
        x = arr[..., 0]
        y = arr[..., 1]
        return (x * x - 1.0) ** 2 + y * y

    def drift(self, data: np.ndarray) -> np.ndarray:
        """
        Evaluate the deterministic drift -grad V + alpha * (y, x - x^3).

        Accepts a single point with shape (2,) or a batch with shape (n, 2).
        """
        arr = np.asarray(data, dtype=float)
        if arr.shape[-1] != 2:
            raise ValueError("data must have shape (2,) or (n_samples, 2)")

        drift = np.empty_like(arr, dtype=float)
        x = arr[..., 0]
        y = arr[..., 1]
        drift[..., 0] = -4.0 * x * (x * x - 1.0) + self.alpha * y
        drift[..., 1] = -2.0 * y + self.alpha * (x - x * x * x)
        return drift

    def trajectory(
        self,
        x0: np.ndarray,
        T: float = 250.0,
        seed: int | None = None,
        thin: int = 1,
    ) -> np.ndarray:
        """
        Integrate one trajectory up to time T.

        The integrator always uses the instance dt internally. The returned
        trajectory contains the initial condition, every `thin`-th Euler step,
        and the final state when T/dt is not divisible by `thin`.
        """
        if not _NUMBA_AVAILABLE:
            raise ImportError("numba is required for trajectory")
        if self.dt <= 0:
            raise ValueError("dt must be positive")
        if self.sigma < 0:
            raise ValueError("sigma must be non-negative")
        if T < 0:
            raise ValueError("T must be non-negative")
        if thin <= 0:
            raise ValueError("thin must be a positive integer")

        x0_arr = np.asarray(x0, dtype=float)
        if x0_arr.shape != (2,):
            raise ValueError("x0 must have shape (2,)")

        n_steps = int(np.round(float(T) / self.dt))
        if not np.isclose(n_steps * self.dt, T, rtol=1e-12, atol=1e-12):
            raise ValueError("T must be an integer multiple of dt")

        seed_value = -1 if seed is None else int(seed)
        return _integrate_double_well_trajectory(
            sigma=float(self.sigma),
            dt=float(self.dt),
            alpha=float(self.alpha),
            n_steps=n_steps,
            thin=int(thin),
            x0=x0_arr,
            seed=seed_value,
        )
