"""Linear algebra of Bézier curves.

A degree-N curve is ``p(tau) = b(tau) @ P`` with ``tau`` in [0, 1], where ``P`` stacks
the N + 1 control points as rows. Every operation the planner needs (differentiation,
degree elevation, inner products, subdivision) is a constant matrix acting on ``P``.
"""

from __future__ import annotations

from math import comb

import numpy as np
from numpy.typing import ArrayLike, NDArray


def bernstein_basis(degree: int, tau: ArrayLike) -> NDArray:
    """Bernstein polynomials evaluated at ``tau``, shape ``(len(tau), degree + 1)`` (Eq. 2)."""
    tau = np.atleast_1d(np.asarray(tau, dtype=float))[:, None]
    i = np.arange(degree + 1)
    binomials = np.array([comb(degree, k) for k in i], dtype=float)
    return binomials * tau**i * (1.0 - tau) ** (degree - i)


def derivative_matrix(degree: int) -> NDArray:
    """Matrix D such that ``D @ P`` are the control points of dp/dtau (Eq. 6)."""
    return degree * (np.eye(degree, degree + 1, k=1) - np.eye(degree, degree + 1))


def elevation_matrix(degree: int) -> NDArray:
    """Matrix E that rewrites a curve of ``degree`` as a curve of ``degree + 1`` (Eq. 7)."""
    ratio = np.arange(degree + 2) / (degree + 1)
    matrix = np.zeros((degree + 2, degree + 1))
    rows = np.arange(degree + 1)
    matrix[rows, rows] = 1.0 - ratio[:-1]
    matrix[rows + 1, rows] = ratio[1:]
    return matrix


def same_degree_derivative(degree: int) -> NDArray:
    """Matrix E D: derivative followed by elevation, so the degree is preserved (Eq. 8)."""
    return elevation_matrix(degree - 1) @ derivative_matrix(degree)


def gram_matrix(degree: int) -> NDArray:
    """Inner products of the Bernstein polynomials over [0, 1] in closed form (Eq. 16)."""
    return np.array(
        [
            [
                comb(degree, i) * comb(degree, j) / ((2 * degree + 1) * comb(2 * degree, i + j))
                for j in range(degree + 1)
            ]
            for i in range(degree + 1)
        ]
    )


def _split_pair(degree: int, tau: float) -> tuple[NDArray, NDArray]:
    """De Casteljau subdivision at ``tau`` written as (left, right) matrices (Eqs. 24-25)."""
    left = np.zeros((degree + 1, degree + 1))
    for k in range(degree + 1):
        left[k, : k + 1] = bernstein_basis(k, tau)[0]
    right = np.zeros_like(left)
    for k in range(degree + 1):
        right[k, k:] = bernstein_basis(degree - k, tau)[0]
    return left, right


def subdivision_matrices(degree: int, splits: ArrayLike) -> list[NDArray]:
    """Matrices M_i such that ``M_i @ P`` are the control points of segment i.

    ``splits`` holds the increasing interior parameters where the curve is cut;
    K - 1 splits give K segments.
    """
    remaining = np.eye(degree + 1)
    previous = 0.0
    matrices = []
    for tau in np.asarray(splits, dtype=float):
        left, right = _split_pair(degree, (tau - previous) / (1.0 - previous))
        matrices.append(left @ remaining)
        remaining = right @ remaining
        previous = tau
    matrices.append(remaining)
    return matrices
