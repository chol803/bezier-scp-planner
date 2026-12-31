"""Planned trajectory and planning result."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .bezier import bernstein_basis, same_degree_derivative
from .dynamics import cw_matrices
from .problem import Sphere


@dataclass(frozen=True)
class Trajectory:
    """Bézier trajectory in physical time."""

    control_points: NDArray
    duration: float
    mean_motion: float = 0.0

    @property
    def degree(self) -> int:
        return len(self.control_points) - 1

    def _evaluate(self, t: ArrayLike, order: int) -> NDArray:
        points = self.control_points
        for _ in range(order):
            points = same_degree_derivative(self.degree) @ points / self.duration
        return bernstein_basis(self.degree, np.asarray(t, dtype=float) / self.duration) @ points

    def position(self, t: ArrayLike) -> NDArray:
        """Position [m] at times ``t`` [s], shape ``(len(t), 3)``."""
        return self._evaluate(t, 0)

    def velocity(self, t: ArrayLike) -> NDArray:
        """Velocity [m/s] at times ``t`` [s]."""
        return self._evaluate(t, 1)

    def acceleration(self, t: ArrayLike) -> NDArray:
        """Total acceleration [m/s^2] at times ``t`` [s]."""
        return self._evaluate(t, 2)

    def control(self, t: ArrayLike) -> NDArray:
        """Acceleration the thrusters must supply [m/s^2] at times ``t`` [s]."""
        a_position, a_velocity = cw_matrices(self.mean_motion)
        natural = self.position(t) @ a_position.T + self.velocity(t) @ a_velocity.T
        return self.acceleration(t) - natural

    def clearance(self, obstacles: Sequence[Sphere], samples: int = 800) -> float:
        """Smallest distance to any obstacle surface [m]; negative means collision."""
        if not obstacles:
            return float("inf")
        points = self.position(np.linspace(0.0, self.duration, samples))
        return min(
            float(np.linalg.norm(points - o.center, axis=1).min() - o.radius) for o in obstacles
        )


class Status(str, Enum):
    """How the SCP loop ended."""

    CONVERGED = "converged"
    MAX_ITERATIONS = "max_iterations"
    INFEASIBLE = "infeasible"


@dataclass(frozen=True)
class PlanResult:
    """Output of :func:`bezier_scp.plan`.

    Attributes:
        trajectory: The last curve the QP returned, or the best one with ``return_best``.
        status: How the SCP loop ended.
        iterations: Number of QPs solved with separating planes.
        cost: Integral of the squared control acceleration.
        clearance: Smallest sampled distance to an obstacle surface [m].
        safety_margin: Margin requested in the configuration [m].
        solve_time: Wall-clock planning time [s].
        splits: Curve parameters at which the segments meet.
        history: The obstacle-free guess followed by the curve of every iteration.
    """

    trajectory: Trajectory
    status: Status
    iterations: int
    cost: float
    clearance: float
    safety_margin: float
    solve_time: float
    splits: NDArray
    history: list[Trajectory] = field(repr=False)

    @property
    def success(self) -> bool:
        """True if the sampled trajectory keeps the safety margin from every obstacle.

        This is independent of ``status``: the loop often reaches a collision-free curve
        before the control points stop moving.
        """
        return self.clearance >= self.safety_margin
