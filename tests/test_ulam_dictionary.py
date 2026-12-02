import numpy as np
import pytest

from koopman_response import UlamDictionary as TopLevelUlamDictionary
from koopman_response.algorithms import UlamDictionary as PublicUlamDictionary
from koopman_response.algorithms.dictionaries import UlamDictionary
from koopman_response.algorithms.edmd import EDMD


def test_ulam_dictionary_assigns_1d_bins_and_out_of_bounds_zero():
    dictionary = UlamDictionary(bins=4, dim=1, bounds=[(0.0, 1.0)])
    data = np.array(
        [
            [0.0],
            [0.249],
            [0.25],
            [0.5],
            [0.999],
            [1.0],
            [-0.1],
            [1.1],
        ]
    )

    actual = dictionary.evaluate_batch(data)
    expected = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ]
    )

    np.testing.assert_allclose(actual, expected)
    np.testing.assert_allclose(dictionary.evaluate(np.array([1.0])), expected[5])


def test_ulam_dictionary_uses_numpy_flattening_for_multidimensional_cells():
    dictionary = UlamDictionary(bins=[2, 3], dim=2, bounds=[(0.0, 1.0), (0.0, 3.0)])

    actual = dictionary.evaluate_batch(np.array([[0.25, 1.5], [0.75, 2.5]]))
    expected = np.zeros((2, 6))
    expected[0, np.ravel_multi_index((0, 1), (2, 3))] = 1.0
    expected[1, np.ravel_multi_index((1, 2), (2, 3))] = 1.0

    np.testing.assert_allclose(actual, expected)


def test_ulam_dictionary_exposes_cell_indices():
    dictionary = UlamDictionary(bins=[2, 3], dim=2, bounds=[(0.0, 1.0), (0.0, 3.0)])

    actual = dictionary.cell_indices(np.array([[0.25, 1.5], [0.75, 2.5], [1.2, 0.0]]))

    np.testing.assert_array_equal(
        actual,
        np.array(
            [
                np.ravel_multi_index((0, 1), (2, 3)),
                np.ravel_multi_index((1, 2), (2, 3)),
                -1,
            ]
        ),
    )


def test_ulam_dictionary_cell_centers_match_flattening_order():
    dictionary = UlamDictionary(bins=[2, 3], dim=2, bounds=[(0.0, 1.0), (0.0, 3.0)])

    actual = dictionary.cell_centers()

    np.testing.assert_allclose(
        actual,
        np.array(
            [
                [0.25, 0.5],
                [0.25, 1.5],
                [0.25, 2.5],
                [0.75, 0.5],
                [0.75, 1.5],
                [0.75, 2.5],
            ]
        ),
    )


def test_ulam_dictionary_boundary_and_interior_cell_masks():
    one_dim = UlamDictionary(bins=4, dim=1, bounds=[(0.0, 1.0)])
    np.testing.assert_array_equal(
        one_dim.boundary_cell_mask(),
        np.array([True, False, False, True]),
    )
    np.testing.assert_array_equal(
        one_dim.interior_cell_mask(),
        np.array([False, True, True, False]),
    )

    two_dim = UlamDictionary(bins=[4, 5], dim=2, bounds=[(0.0, 1.0), (0.0, 1.0)])
    interior_mask = two_dim.interior_cell_mask()
    boundary_mask = two_dim.boundary_cell_mask()

    assert int(np.count_nonzero(interior_mask)) == 6
    assert int(np.count_nonzero(boundary_mask)) == 14
    assert interior_mask[np.ravel_multi_index((1, 1), (4, 5))]
    assert interior_mask[np.ravel_multi_index((2, 3), (4, 5))]
    assert boundary_mask[np.ravel_multi_index((0, 2), (4, 5))]
    assert boundary_mask[np.ravel_multi_index((2, 4), (4, 5))]


def test_ulam_dictionary_fit_infers_bounds():
    dictionary = UlamDictionary(bins=[2, 2], dim=2)
    dictionary.fit(np.array([[0.0, 1.0], [2.0, 5.0], [1.0, 3.0]]))

    np.testing.assert_allclose(dictionary.bounds, np.array([[0.0, 2.0], [1.0, 5.0]]))
    expected = np.zeros(4)
    expected[np.ravel_multi_index((1, 1), (2, 2))] = 1.0
    np.testing.assert_allclose(dictionary.evaluate(np.array([1.5, 4.0])), expected)


def test_ulam_dictionary_rejects_zero_width_fitted_dimension():
    dictionary = UlamDictionary(bins=[2, 2], dim=2)

    with pytest.raises(ValueError, match="lower < upper"):
        dictionary.fit(np.array([[1.0, 2.0], [1.0, 3.0]]))


def test_ulam_dictionary_rejects_non_integer_bins():
    with pytest.raises(ValueError, match="positive integers"):
        UlamDictionary(bins=[2.5, 3], dim=2)


def test_ulam_dictionary_is_exported_from_public_packages():
    assert PublicUlamDictionary is UlamDictionary
    assert TopLevelUlamDictionary is UlamDictionary


def test_edmd_with_ulam_dictionary_matches_empirical_transition_probabilities():
    dictionary = UlamDictionary(bins=3, dim=1, bounds=[(0.0, 3.0)])
    edmd = EDMD(dictionary=dictionary)
    X = np.array([[0.2], [0.3], [1.2], [1.4], [1.6], [2.2]])
    Y = np.array([[1.2], [1.4], [2.2], [2.4], [0.2], [2.6]])

    G, A = edmd.fit_snapshots(X, Y, show_progress=False)
    K = edmd.solve_koopman(use_pinv=True)

    np.testing.assert_allclose(G, np.diag([2 / 6, 3 / 6, 1 / 6]))
    np.testing.assert_allclose(
        A,
        np.array(
            [
                [0.0, 2 / 6, 0.0],
                [1 / 6, 0.0, 2 / 6],
                [0.0, 0.0, 1 / 6],
            ]
        ),
    )
    np.testing.assert_allclose(
        K,
        np.array(
            [
                [0.0, 1.0, 0.0],
                [1 / 3, 0.0, 2 / 3],
                [0.0, 0.0, 1.0],
            ]
        ),
    )


def test_ulam_snapshot_matrices_match_dense_indicator_evaluation():
    dictionary = UlamDictionary(bins=3, dim=1, bounds=[(0.0, 3.0)])
    X = np.array([[0.2], [0.3], [1.2], [3.2]])
    Y = np.array([[1.2], [1.4], [2.2], [0.2]])

    G, A = dictionary.snapshot_matrices(X, Y)
    Phi_X = dictionary.evaluate_batch(X)
    Phi_Y = dictionary.evaluate_batch(Y)

    np.testing.assert_allclose(G, Phi_X.T @ Phi_X / X.shape[0])
    np.testing.assert_allclose(A, Phi_X.T @ Phi_Y / X.shape[0])


def test_edmd_ulam_pinv_solve_returns_zero_rows_for_empty_source_cells():
    dictionary = UlamDictionary(bins=3, dim=1, bounds=[(0.0, 3.0)])
    edmd = EDMD(dictionary=dictionary)
    X = np.array([[0.2], [0.3]])
    Y = np.array([[1.2], [1.4]])

    edmd.fit_snapshots(X, Y, show_progress=False)
    K = edmd.solve_koopman(use_pinv=True)

    np.testing.assert_allclose(
        K,
        np.array(
            [
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
            ]
        ),
    )
