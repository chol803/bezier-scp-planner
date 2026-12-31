"""Collision-free trajectory planning with Bézier curves and sequential convex programming."""

from .dynamics import mean_motion
from .planner import plan
from .problem import PlannerConfig, Problem, Sphere
from .trajectory import PlanResult, Status, Trajectory

__version__ = "1.0.0"

__all__ = [
    "PlanResult",
    "PlannerConfig",
    "Problem",
    "Sphere",
    "Status",
    "Trajectory",
    "mean_motion",
    "plan",
]
