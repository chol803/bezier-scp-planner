"""Animate how the trajectory moves out of the obstacles over the SCP iterations."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from bezier_scp import PlannerConfig, Sphere, plan
from bezier_scp.plotting import BLUE, GRAY, RED, draw_sphere
from bezier_scp.scenarios import rendezvous

OBSTACLES = [
    Sphere((2.0, -79.0, 0.0), 10.0),
    Sphere((0.0, -52.0, 0.0), 11.0),
    Sphere((-3.0, -24.0, 0.0), 11.0),
]
EXTENT = np.array([[-46.0, 18.0], [-106.0, 6.0], [-16.0, 16.0]])
SETTLED = 0.1  # stop once an iteration moves the trajectory by less than this [m]
FIRST_MS, STEP_MS, LAST_MS = 1200, 700, 2200


def draw(ax, obstacles, guess, path) -> None:
    """One iterate, red where it is inside an obstacle, and the obstacle-free guess."""
    inside = np.zeros(len(path), dtype=bool)
    for obstacle in obstacles:
        draw_sphere(ax, obstacle)
        inside |= np.linalg.norm(path - obstacle.center, axis=1) < obstacle.radius
    ax.plot(*guess.T, "--", color=GRAY, lw=1.5, zorder=4)
    ax.plot(*path.T, color=BLUE, lw=3.2, zorder=6)
    ax.plot(*np.where(inside[:, None], path, np.nan).T, color=RED, lw=4.4, zorder=7)
    ax.plot(*path[:1].T, "o", color="black", ms=7, zorder=8)
    ax.plot(*path[-1:].T, "s", color="black", ms=7, zorder=8)
    ax.set(xlim=EXTENT[0], ylim=EXTENT[1], zlim=EXTENT[2])
    ax.set_box_aspect(np.ptp(EXTENT, axis=1), zoom=1.03)
    ax.set_xticks([-40, -20, 0])
    ax.set_zticks([-10, 10])
    ax.tick_params(labelsize=8, pad=0)
    ax.set_xlabel("Radial x [m]", fontsize=9)
    ax.set_ylabel("In-track y [m]", fontsize=9, labelpad=10)
    ax.set_zlabel("Cross-track z [m]", fontsize=9)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((0.97, 0.975, 0.98, 1.0))
    ax.view_init(elev=52, azim=-28)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="?", default=Path("scp.gif"))
    args = parser.parse_args()

    problem = rendezvous(OBSTACLES)
    result = plan(problem, PlannerConfig(max_iterations=15))
    times = np.linspace(0.0, problem.duration, 400)
    paths = [curve.position(times) for curve in result.history]
    moved = [np.linalg.norm(b - a, axis=1).max() for a, b in zip(paths, paths[1:], strict=False)]
    last = next((i for i, step in enumerate(moved, 1) if step < SETTLED), len(moved))

    figure = plt.figure(figsize=(8, 5), dpi=160)
    ax = figure.add_axes((-0.03, -0.03, 1.06, 1.0), projection="3d", computed_zorder=False)
    label = figure.text(0.04, 0.95, "", fontsize=13, va="center")
    frames = []
    for iteration in range(last + 1):
        ax.clear()
        draw(ax, problem.obstacles, paths[0], paths[iteration])
        clearance = result.history[iteration].clearance(problem.obstacles)
        label.set_text(f"SCP iteration {iteration}    clearance {clearance:+.2f} m")
        figure.canvas.draw()
        frames.append(Image.fromarray(np.asarray(figure.canvas.buffer_rgba())[..., :3]))

    options = {"quality": 90}
    if args.output.suffix == ".gif":
        frames = [frame.quantize(255, dither=Image.Dither.NONE) for frame in frames]
        options = {}
    durations = [FIRST_MS] + [STEP_MS] * (last - 1) + [LAST_MS]
    frames[0].save(
        args.output, save_all=True, append_images=frames[1:], duration=durations, loop=0, **options
    )
    print(f"settled after {last} iterations, wrote {args.output}")


if __name__ == "__main__":
    main()
