"""Satellite rendezvous scenario used in the paper."""

from __future__ import annotations

import numpy as np

from .dynamics import mean_motion
from .problem import Problem, Sphere

ORBIT_RADIUS = 7.0e6
"""Radius of the target's circular orbit [m]."""

START = np.array([0.0, -100.0, 0.0])
GOAL = np.zeros(3)


def rendezvous(
    obstacles: list[Sphere] | tuple[Sphere, ...] = (), max_acceleration: float | None = 0.1 / 2.5
) -> Problem:
    """V-bar approach from 100 m behind the target in 600 s, starting and ending at rest.

    The default acceleration bound is a 0.1 N thruster on a 2.5 kg chaser.
    """
    return Problem(
        start=START,
        goal=GOAL,
        duration=600.0,
        obstacles=obstacles,
        mean_motion=mean_motion(ORBIT_RADIUS),
        max_acceleration=max_acceleration,
    )


def random_obstacles(
    rng: np.random.Generator,
    count: int,
    radius: float = 10.0,
    radius_jitter: float = 0.0,
    end_buffer: float = 18.0,
    min_gap: float = 2.0,
    max_tries: int = 5000,
) -> list[Sphere]:
    """Sample obstacles around the approach corridor (Table 2 of the paper).

    Centres lie within 25 m of the straight line and at least ``end_buffer`` from both
    ends, and surfaces are at least ``min_gap`` apart.
    """
    obstacles: list[Sphere] = []
    for _ in range(max_tries):
        if len(obstacles) == count:
            return obstacles
        x, y, z = (rng.uniform(-25.0, 25.0), rng.uniform(-90.0, -10.0), rng.uniform(-25.0, 25.0))
        center = np.array([x, y, z])
        far_from_ends = min(np.linalg.norm(center - START), np.linalg.norm(center - GOAL))
        if far_from_ends < end_buffer or np.hypot(x, z) > 25.0:
            continue
        radius_i = radius + rng.uniform(-radius_jitter, radius_jitter)
        gaps = [np.linalg.norm(center - o.center) - radius_i - o.radius for o in obstacles]
        if all(gap >= min_gap for gap in gaps):
            obstacles.append(Sphere(center, radius_i))
    if len(obstacles) == count:
        return obstacles
    raise RuntimeError(f"could not place {count} obstacles in {max_tries} tries")
