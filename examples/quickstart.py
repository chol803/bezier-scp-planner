"""Plan one satellite rendezvous around three obstacles and plot the result."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from bezier_scp import PlannerConfig, Sphere, plan
from bezier_scp.plotting import plot_profiles, plot_trajectory
from bezier_scp.scenarios import rendezvous

OBSTACLES = [
    Sphere((4.0, -76.0, 2.0), 10.0),
    Sphere((-9.0, -53.0, 2.0), 8.0),
    Sphere((-6.0, -29.0, 0.0), 12.0),
]
CONFIG = PlannerConfig(max_iterations=15)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", type=Path, help="write the figures to this folder")
    args = parser.parse_args()

    problem = rendezvous(OBSTACLES)
    result = plan(problem, CONFIG)

    print(f"status      {result.status.value} after {result.iterations} iterations")
    print(f"success     {result.success}")
    print(f"clearance   {result.clearance:.2f} m")
    print(f"cost        {result.cost:.3e} m^2/s^3")
    print(f"solve time  {1e3 * result.solve_time:.1f} ms")

    figures = {
        "trajectory": plot_trajectory(problem, result),
        "profiles": plot_profiles(problem, result),
    }
    if args.save:
        args.save.mkdir(parents=True, exist_ok=True)
        for name, figure in figures.items():
            figure.savefig(args.save / f"{name}.png", dpi=150, bbox_inches="tight")
    else:
        plt.show()


if __name__ == "__main__":
    main()
