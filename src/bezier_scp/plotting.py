"""Matplotlib figures of a planning result (install with the ``plot`` extra)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from .problem import Problem, Sphere
from .trajectory import PlanResult

BLUE, ORANGE, GREEN, RED, GRAY = "#1f6fb4", "#e08214", "#2a9d5c", "#d1495b", "#8a929a"


def draw_sphere(ax: Axes, sphere: Sphere) -> None:
    """Draw an obstacle on a 3D axis."""
    u, v = np.mgrid[0 : 2 * np.pi : 40j, 0 : np.pi : 20j]
    unit = np.stack([np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), np.cos(v)])
    x, y, z = sphere.center[:, None, None] + sphere.radius * unit
    ax.plot_surface(x, y, z, color=RED, alpha=0.32, linewidth=0, shade=True)


def draw_trajectory(ax: Axes, problem: Problem, result: PlanResult, iteration: int = -1) -> None:
    """Draw one SCP iterate, the obstacle-free guess and the obstacles on a 3D axis.

    The in-track axis is drawn horizontally.
    """
    t = np.linspace(0.0, problem.duration, 300)
    guess, curve = result.history[0].position(t), result.history[iteration].position(t)
    for obstacle in problem.obstacles:
        draw_sphere(ax, obstacle)
    ax.plot(*guess.T, "--", color=GRAY, lw=1.5, label="Obstacle-free guess")
    ax.plot(*curve.T, color=BLUE, lw=3, label="Trajectory")
    ax.scatter(*problem.start, color="black", s=42, label="Start")
    ax.scatter(*problem.goal, color="black", s=52, marker="s", label="Goal")
    extent = np.array([[-32.0, 32.0], [-106.0, 6.0], [-32.0, 32.0]])
    ax.set(xlim=extent[0], ylim=extent[1], zlim=extent[2])
    ax.set_box_aspect(np.ptp(extent, axis=1), zoom=1.12)
    ax.set_xlabel("Radial x [m]")
    ax.set_ylabel("In-track y [m]", labelpad=14)
    ax.set_zlabel("Cross-track z [m]")
    ax.set_xticks([-20, 0, 20])
    ax.set_zticks([-20, 0, 20])
    ax.view_init(elev=26, azim=-28)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((0.97, 0.975, 0.98, 1.0))


def plot_trajectory(problem: Problem, result: PlanResult) -> Figure:
    """3D view of the planned trajectory."""
    figure = plt.figure(figsize=(9, 5.4))
    ax = figure.add_subplot(projection="3d")
    draw_trajectory(ax, problem, result)
    ax.legend(loc="upper left", frameon=False)
    return figure


def plot_profiles(problem: Problem, result: PlanResult) -> Figure:
    """Position, velocity, control acceleration and clearance over time."""
    t = np.linspace(0.0, problem.duration, 400)
    curve = result.trajectory
    figure, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True, layout="constrained")

    for ax, values, label in (
        (axes[0, 0], curve.position(t), "Position [m]"),
        (axes[0, 1], curve.velocity(t), "Velocity [m/s]"),
    ):
        for column, name, color in zip(values.T, "xyz", (ORANGE, BLUE, GREEN), strict=True):
            ax.plot(t, column, color=color, lw=2, label=name)
        ax.set_ylabel(label)
        ax.legend(frameon=False, ncols=3)

    axes[1, 0].plot(t, 1e3 * np.linalg.norm(curve.control(t), axis=1), color=BLUE, lw=2)
    axes[1, 0].set_ylabel("Control acceleration [mm/s²]")
    axes[1, 0].set_ylim(bottom=0.0)

    position = curve.position(t)
    for index, obstacle in enumerate(problem.obstacles, start=1):
        distance = np.linalg.norm(position - obstacle.center, axis=1) - obstacle.radius
        axes[1, 1].plot(t, distance, lw=2, label=f"Obstacle {index}")
    axes[1, 1].axhline(0.0, color=RED, lw=1.5, ls="--")
    axes[1, 1].set_ylabel("Clearance [m]")
    if problem.obstacles:
        axes[1, 1].legend(frameon=False)

    for ax in axes.flat:
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[1]:
        ax.set_xlabel("Time [s]")
    return figure
