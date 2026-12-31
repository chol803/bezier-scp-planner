"""Sequential convex programming (SCP) with separating planes."""

from __future__ import annotations

import time

import numpy as np
from numpy.typing import NDArray

from .bezier import bernstein_basis, subdivision_matrices
from .problem import PlannerConfig, Problem, Sphere
from .qp import TrajectoryQP
from .trajectory import PlanResult, Status, Trajectory


def plan(problem: Problem, config: PlannerConfig | None = None) -> PlanResult:
    """Plan a collision-free, minimum control effort trajectory.

    The obstacle-free optimum is the first guess. Each iteration cuts the current curve
    into segments, places a separating plane between an obstacle and the segment that
    passes closest to it, and solves the resulting convex QP.

    Raises:
        ValueError: If the problem has no solution even without obstacles.
    """
    config = config or PlannerConfig()
    started = time.perf_counter()

    qp = TrajectoryQP(problem, config.degree, config.osqp)
    points = qp.solve()
    if points is None:
        raise ValueError("infeasible without obstacles: check the duration and max_acceleration")

    if config.split == "arc_length":
        splits = arc_length_splits(points, config.segments)
    else:
        splits = np.arange(1, config.segments) / config.segments
    segments = subdivision_matrices(config.degree, splits)

    history = [points]
    iterations = 0
    status = Status.MAX_ITERATIONS if problem.obstacles else Status.CONVERGED
    for _ in range(config.max_iterations if problem.obstacles else 0):
        pairs = match_obstacles(points, segments, splits, problem.obstacles)
        a_planes, b_planes = separating_planes(
            points, segments, problem.obstacles, pairs, config.safety_margin
        )
        updated = qp.solve(a_planes, b_planes)
        if updated is None:
            status = Status.INFEASIBLE
            break
        step = np.linalg.norm(updated - points)
        points = updated
        history.append(points)
        iterations += 1
        if step < config.tolerance:
            status = Status.CONVERGED
            break

    curves = [Trajectory(p, problem.duration, problem.mean_motion) for p in history]
    chosen = curves[-1]
    if config.return_best:
        free = [c for c in curves if c.clearance(problem.obstacles) >= config.safety_margin]
        chosen = min(free, key=lambda c: qp.cost(c.control_points), default=chosen)
    solve_time = time.perf_counter() - started
    return PlanResult(
        trajectory=chosen,
        status=status,
        iterations=iterations,
        cost=qp.cost(chosen.control_points),
        clearance=chosen.clearance(problem.obstacles),
        safety_margin=config.safety_margin,
        solve_time=solve_time,
        splits=splits,
        history=curves,
    )


def arc_length_splits(points: NDArray, segments: int, samples: int = 2000) -> NDArray:
    """Interior parameters that cut the curve into ``segments`` pieces of equal length."""
    tau = np.linspace(0.0, 1.0, samples)
    curve = bernstein_basis(len(points) - 1, tau) @ points
    length = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))])
    return np.interp(length[-1] * np.arange(1, segments) / segments, length, tau)


def match_obstacles(
    points: NDArray,
    segments: list[NDArray],
    splits: NDArray,
    obstacles: tuple[Sphere, ...],
    samples: int = 1000,
) -> list[tuple[int, int]]:
    """Pair segments with obstacles as ``(segment, obstacle)``.

    An obstacle belongs to the segment that contains the curve point closest to it. If
    several obstacles share a segment, only the nearest one is kept, because a single
    segment can rarely satisfy several opposing planes.
    """
    tau = np.linspace(0.0, 1.0, samples)
    curve = bernstein_basis(len(points) - 1, tau) @ points
    best: dict[int, tuple[float, int]] = {}
    for index, obstacle in enumerate(obstacles):
        closest = tau[np.argmin(np.linalg.norm(curve - obstacle.center, axis=1))]
        segment = int(np.searchsorted(splits, closest))
        centroid = (segments[segment] @ points).mean(axis=0)
        gap = float(np.linalg.norm(centroid - obstacle.center) - obstacle.radius)
        if segment not in best or gap < best[segment][0]:
            best[segment] = (gap, index)
    return [(segment, best[segment][1]) for segment in sorted(best)]


def separating_planes(
    points: NDArray,
    segments: list[NDArray],
    obstacles: tuple[Sphere, ...],
    pairs: list[tuple[int, int]],
    margin: float = 0.0,
) -> tuple[NDArray, NDArray]:
    """Linearised collision constraints ``A x >= b`` (Eqs. 28-29).

    The plane normal points from the obstacle centre to the centroid of the segment's
    control points. Every control point of the segment must lie beyond the plane that
    touches the obstacle, so by the convex hull property the whole segment does too.
    """
    rows, bounds = [], []
    for segment, index in pairs:
        matrix, obstacle = segments[segment], obstacles[index]
        normal = (matrix @ points).mean(axis=0) - obstacle.center
        distance = np.linalg.norm(normal)
        normal = normal / distance if distance > 1e-9 else np.array([1.0, 0.0, 0.0])
        rows.append(np.kron(normal, matrix))
        bounds.append(np.full(len(matrix), normal @ obstacle.center + obstacle.radius + margin))
    return np.vstack(rows), np.concatenate(bounds)
