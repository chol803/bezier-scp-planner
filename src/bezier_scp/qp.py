"""Quadratic program solved at every SCP iteration.

The decision vector is ``x = P.T.ravel()``: all x coordinates of the control points,
then all y, then all z.
"""

from __future__ import annotations

import numpy as np
import osqp
from numpy.typing import NDArray
from scipy import sparse

from .bezier import derivative_matrix, gram_matrix, same_degree_derivative
from .dynamics import cw_matrices
from .problem import Problem


class TrajectoryQP:
    """Minimum control effort subject to boundary, thrust and separating-plane constraints."""

    def __init__(self, problem: Problem, degree: int, osqp_options: dict | None = None) -> None:
        self.degree = degree
        self.options = {"eps_abs": 1e-5, "eps_rel": 1e-5, "verbose": False} | (osqp_options or {})
        self.control_map = control_acceleration_map(problem, degree)

        gram = np.kron(np.eye(3), gram_matrix(degree))
        self.hessian = problem.duration * self.control_map.T @ gram @ self.control_map

        self._a_eq, self._b_eq = _boundary_conditions(problem, degree)
        size = 3 * (degree + 1)
        self._a_thrust = np.zeros((0, size))
        self._b_thrust = np.zeros(0)
        if problem.max_acceleration is not None:
            # Convex hull property: bounding the control points bounds the whole curve.
            self._a_thrust = np.vstack([self.control_map, -self.control_map])
            self._b_thrust = np.full(2 * size, -problem.max_acceleration)

    def cost(self, points: NDArray) -> float:
        """Integral of the squared control acceleration (Eq. 19)."""
        x = points.T.ravel()
        return float(x @ self.hessian @ x)

    def solve(self, a_planes: NDArray | None = None, b_planes: NDArray | None = None):
        """Return the optimal control points, or None if OSQP finds no solution.

        The separating planes are given as ``a_planes @ x >= b_planes``.
        """
        if a_planes is None or b_planes is None:
            a_planes, b_planes = np.zeros((0, self._a_eq.shape[1])), np.zeros(0)
        lower = np.concatenate([self._b_eq, b_planes, self._b_thrust])
        upper = np.concatenate([self._b_eq, np.full(len(lower) - len(self._b_eq), np.inf)])

        solver = osqp.OSQP()
        solver.setup(
            P=sparse.csc_matrix(self.hessian),
            q=np.zeros(len(self.hessian)),
            A=sparse.csc_matrix(np.vstack([self._a_eq, a_planes, self._a_thrust])),
            l=lower,
            u=upper,
            **self.options,
        )
        result = solver.solve(raise_error=False)
        if result.info.status != "solved":
            return None
        return result.x.reshape(3, self.degree + 1).T


def control_acceleration_map(problem: Problem, degree: int) -> NDArray:
    """Matrix from ``x`` to the control points of ``u = a - A_p p - A_v v``."""
    velocity = same_degree_derivative(degree) / problem.duration
    acceleration = velocity @ velocity
    a_position, a_velocity = cw_matrices(problem.mean_motion)
    return (
        np.kron(np.eye(3), acceleration)
        - np.kron(a_position, np.eye(degree + 1))
        - np.kron(a_velocity, velocity)
    )


def _boundary_conditions(problem: Problem, degree: int) -> tuple[NDArray, NDArray]:
    """End positions and velocities as linear equalities (Eqs. 21-23)."""
    identity = np.eye(degree + 1)
    derivative = derivative_matrix(degree)
    rows = np.vstack([identity[0], identity[-1], derivative[0], derivative[-1]])
    values = np.vstack(
        [
            problem.start,
            problem.goal,
            problem.start_velocity * problem.duration,
            problem.goal_velocity * problem.duration,
        ]
    )
    return np.kron(np.eye(3), rows), values.T.ravel()
