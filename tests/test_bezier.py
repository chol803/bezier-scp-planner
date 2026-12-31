import numpy as np
import pytest

from bezier_scp import bezier

TAU = np.linspace(0.0, 1.0, 21)


@pytest.fixture
def points():
    return np.random.default_rng(1).normal(size=(7, 3))


def curve(points, tau=TAU):
    return bezier.bernstein_basis(len(points) - 1, tau) @ points


def test_basis_is_a_partition_of_unity():
    basis = bezier.bernstein_basis(6, TAU)
    assert np.all(basis >= 0.0)
    np.testing.assert_allclose(basis.sum(axis=1), 1.0)


def test_derivative_matches_finite_difference(points):
    h = 1e-6
    inner = TAU[1:-1]
    numeric = (curve(points, inner + h) - curve(points, inner - h)) / (2 * h)
    np.testing.assert_allclose(
        curve(bezier.derivative_matrix(6) @ points, inner), numeric, atol=1e-6
    )


def test_elevation_keeps_the_curve(points):
    elevated = bezier.elevation_matrix(6) @ points
    np.testing.assert_allclose(curve(elevated), curve(points), atol=1e-12)


@pytest.mark.parametrize("degree", [3, 4, 12, 20])
def test_gram_matrix_matches_quadrature(degree):
    nodes, weights = np.polynomial.legendre.leggauss(degree + 1)
    basis = bezier.bernstein_basis(degree, 0.5 * (nodes + 1.0))
    np.testing.assert_allclose(
        bezier.gram_matrix(degree), basis.T @ (0.5 * weights[:, None] * basis), atol=1e-14
    )


def test_subdivision_traces_the_same_curve(points):
    splits = [0.2, 0.55, 0.8]
    edges = [0.0, *splits, 1.0]
    matrices = bezier.subdivision_matrices(6, splits)
    assert len(matrices) == 4
    for matrix, start, end in zip(matrices, edges[:-1], edges[1:], strict=True):
        np.testing.assert_allclose(
            curve(matrix @ points), curve(points, start + (end - start) * TAU), atol=1e-12
        )
