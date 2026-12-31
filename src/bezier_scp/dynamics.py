"""Clohessy-Wiltshire (CW) relative motion.

In the LVLH frame (x radial, y in-track, z cross-track) the natural acceleration of a
spacecraft near a target on a circular orbit is ``A_p @ p + A_v @ v``. With a mean
motion of zero both matrices vanish and the model is a double integrator.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

MU_EARTH = 398600.0e9
"""Gravitational parameter of the Earth [m^3/s^2]."""


def mean_motion(orbit_radius: float, mu: float = MU_EARTH) -> float:
    """Mean motion [rad/s] of a circular orbit with the given radius [m]."""
    return float(np.sqrt(mu / orbit_radius**3))


def cw_matrices(n: float) -> tuple[NDArray, NDArray]:
    """Position and velocity matrices ``(A_p, A_v)`` for mean motion ``n``."""
    a_position = np.diag([3.0 * n**2, 0.0, -(n**2)])
    a_velocity = np.array([[0.0, 2.0 * n, 0.0], [-2.0 * n, 0.0, 0.0], [0.0, 0.0, 0.0]])
    return a_position, a_velocity
