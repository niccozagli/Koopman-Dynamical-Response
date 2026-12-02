import numpy as np

from koopman_response import DoubleWell2D as TopLevelDoubleWell2D
from koopman_response.systems import DoubleWell2D


def test_double_well_potential_matches_formula():
    system = DoubleWell2D()
    points = np.array([[1.0, 0.0], [-1.0, 2.0], [0.0, 0.0]])

    actual = system.potential(points)

    np.testing.assert_allclose(actual, np.array([0.0, 4.0, 1.0]))
    np.testing.assert_allclose(system.potential(np.array([2.0, 3.0])), 18.0)


def test_double_well_drift_matches_negative_potential_gradient():
    system = DoubleWell2D()
    points = np.array([[1.0, 0.0], [0.0, 1.0], [2.0, -1.0]])

    actual = system.drift(points)

    np.testing.assert_allclose(
        actual,
        np.array(
            [
                [0.0, 0.0],
                [0.0, -2.0],
                [-24.0, 2.0],
            ]
        ),
    )


def test_double_well_drift_includes_alpha_coupling():
    system = DoubleWell2D(alpha=0.5)
    points = np.array([[1.0, 0.0], [0.0, 1.0], [2.0, -1.0]])

    actual = system.drift(points)

    np.testing.assert_allclose(
        actual,
        np.array(
            [
                [0.0, 0.0],
                [0.5, -2.0],
                [-24.5, -1.0],
            ]
        ),
    )


def test_double_well_deterministic_one_step_matches_euler_update():
    dt = 0.1
    system = DoubleWell2D(sigma=0.0, dt=dt, alpha=0.5)
    x0 = np.array([0.5, -1.0])

    trajectory = system.trajectory(x0=x0, T=dt, seed=0, thin=1)

    expected_next = x0 + dt * system.drift(x0)
    np.testing.assert_allclose(trajectory[0], x0)
    np.testing.assert_allclose(trajectory[1], expected_next)


def test_double_well_trajectory_shape_and_initial_condition():
    system = DoubleWell2D(sigma=0.0, dt=0.01)
    x0 = np.array([-1.0, 0.25])

    trajectory = system.trajectory(x0=x0, T=0.05, seed=0, thin=2)

    assert trajectory.shape == (4, 2)
    np.testing.assert_allclose(trajectory[0], x0)


def test_double_well_is_exported_from_public_packages():
    assert TopLevelDoubleWell2D is DoubleWell2D
