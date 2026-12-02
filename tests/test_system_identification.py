import numpy as np
import pytest

from koopman_response import koopman_lifted_drift as top_level_koopman_lifted_drift
from koopman_response.algorithms import koopman_lifted_drift


def test_koopman_lifted_drift_recovers_generator_action():
    generator_eigs = np.array([-1.0, -2.0])
    dt_eff = 0.1
    discrete_eigs = np.exp(generator_eigs * dt_eff)
    eigenfunction_values = np.array(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 1.0],
        ],
        dtype=np.complex128,
    )
    modes = np.array(
        [
            [2.0, 0.0],
            [0.0, 3.0],
        ]
    )
    observable_values = eigenfunction_values @ modes
    reliable_mask = np.array([True, True, True])

    drift, actual_generator_eigs, actual_modes = koopman_lifted_drift(
        discrete_eigs,
        eigenfunction_values,
        observable_values,
        dt_eff=dt_eff,
        reliable_mask=reliable_mask,
    )

    expected_drift = (eigenfunction_values * generator_eigs[None, :]) @ modes
    np.testing.assert_allclose(actual_generator_eigs, generator_eigs)
    np.testing.assert_allclose(actual_modes, modes, atol=1e-14)
    np.testing.assert_allclose(drift, expected_drift, atol=1e-14)


def test_koopman_lifted_drift_masks_unreliable_points_with_nan():
    generator_eigs = np.array([-1.0, -2.0])
    discrete_eigs = np.exp(generator_eigs)
    eigenfunction_values = np.array(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 1.0],
        ]
    )
    observable_values = np.array(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 1.0],
        ]
    )
    reliable_mask = np.array([True, True, False])

    drift, _, _ = koopman_lifted_drift(
        discrete_eigs,
        eigenfunction_values,
        observable_values,
        dt_eff=1.0,
        reliable_mask=reliable_mask,
    )

    assert np.isnan(drift[2]).all()
    assert np.isfinite(drift[:2]).all()


def test_koopman_lifted_drift_rejects_no_reliable_points():
    with pytest.raises(ValueError, match="At least one reliable point"):
        koopman_lifted_drift(
            np.array([1.0]),
            np.ones((2, 1)),
            np.ones((2, 1)),
            dt_eff=1.0,
            reliable_mask=np.array([False, False]),
        )


def test_koopman_lifted_drift_is_exported_from_public_packages():
    assert top_level_koopman_lifted_drift is koopman_lifted_drift
