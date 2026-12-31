"""Problem description and planner options."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _vector3(value: ArrayLike, name: str) -> NDArray:
    vector = np.asarray(value, dtype=float)
    if vector.shape != (3,) or not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} must be a finite 3-vector, got {value!r}")
    return vector


@dataclass(frozen=True)
class Sphere:
    """Spherical keep-out zone [m]."""

    center: ArrayLike
    radius: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "center", _vector3(self.center, "center"))
        if not self.radius > 0.0:
            raise ValueError("radius must be positive")


@dataclass(frozen=True)
class Problem:
    """Fixed-time transfer between two states around spherical obstacles.

    Attributes:
        start, goal: End positions [m].
        duration: Transfer time [s].
        obstacles: Spheres the trajectory must stay out of.
        start_velocity, goal_velocity: End velocities [m/s].
        mean_motion: Mean motion of the target orbit [rad/s]. Zero means no orbital
            dynamics, which turns the cost into plain minimum acceleration.
        max_acceleration: Bound on each component of the control acceleration [m/s^2].
    """

    start: ArrayLike
    goal: ArrayLike
    duration: float
    obstacles: Sequence[Sphere] = ()
    start_velocity: ArrayLike = (0.0, 0.0, 0.0)
    goal_velocity: ArrayLike = (0.0, 0.0, 0.0)
    mean_motion: float = 0.0
    max_acceleration: float | None = None

    def __post_init__(self) -> None:
        for name in ("start", "goal", "start_velocity", "goal_velocity"):
            object.__setattr__(self, name, _vector3(getattr(self, name), name))
        object.__setattr__(self, "obstacles", tuple(self.obstacles))
        if not self.duration > 0.0:
            raise ValueError("duration must be positive")
        if self.max_acceleration is not None and not self.max_acceleration > 0.0:
            raise ValueError("max_acceleration must be positive")


@dataclass(frozen=True)
class PlannerConfig:
    """Planner options. The defaults are the setting recommended in the paper.

    Attributes:
        degree: Bézier degree N.
        segments: Number of segments K used for the separating planes.
        split: ``"arc_length"`` cuts the obstacle-free curve into pieces of equal length,
            ``"uniform"`` cuts the parameter interval evenly.
        safety_margin: Extra distance kept from every obstacle [m].
        max_iterations: Limit on the number of SCP iterations.
        tolerance: SCP stops when the control points move less than this [m].
        return_best: Return the cheapest collision-free iterate instead of the last one.
            Off by default to match the paper; recommended for practical use.
        osqp: Extra keyword arguments for ``osqp.OSQP.setup``.
    """

    degree: int = 4
    segments: int = 5
    split: Literal["arc_length", "uniform"] = "arc_length"
    safety_margin: float = 0.0
    max_iterations: int = 10
    tolerance: float = 1e-4
    return_best: bool = False
    osqp: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.degree < 3:
            raise ValueError("degree must be at least 3 to meet the boundary conditions")
        if self.segments < 1:
            raise ValueError("segments must be at least 1")
        if self.split not in ("arc_length", "uniform"):
            raise ValueError("split must be 'arc_length' or 'uniform'")
        if self.max_iterations < 1:
            raise ValueError("max_iterations must be at least 1")
