"""Animate how the trajectory moves out of the obstacles over the SCP iterations."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from quickstart import CONFIG, OBSTACLES

from bezier_scp import plan
from bezier_scp.plotting import draw_trajectory
from bezier_scp.scenarios import rendezvous


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="?", default=Path("scp.gif"))
    args = parser.parse_args()

    problem = rendezvous(OBSTACLES)
    result = plan(problem, CONFIG)
    figure = plt.figure(figsize=(8, 4.8))
    figure.subplots_adjust(left=0.0, right=1.0, bottom=0.0, top=1.0)
    ax = figure.add_subplot(projection="3d")
    last = len(result.history) - 1

    def draw(frame: int) -> None:
        iteration = min(frame, last)
        ax.clear()
        draw_trajectory(ax, problem, result, iteration)
        clearance = result.history[iteration].clearance(problem.obstacles)
        ax.text2D(
            0.03,
            0.93,
            f"SCP iteration {iteration}    clearance {clearance:+.2f} m",
            transform=ax.transAxes,
            fontsize=13,
        )

    animation = FuncAnimation(figure, draw, frames=last + 4)
    animation.save(args.output, writer=PillowWriter(fps=2), dpi=100)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
