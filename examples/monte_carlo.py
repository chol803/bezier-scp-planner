"""Success rate and planning time over random obstacle layouts."""

import argparse

import numpy as np

from bezier_scp import PlannerConfig, plan
from bezier_scp.scenarios import random_obstacles, rendezvous


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=200)
    parser.add_argument("--obstacles", type=int, default=3)
    parser.add_argument("--degree", type=int, default=4)
    parser.add_argument("--segments", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--best", action="store_true", help="keep the best SCP iterate")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    config = PlannerConfig(degree=args.degree, segments=args.segments, return_best=args.best)
    problems = [
        rendezvous(random_obstacles(rng, args.obstacles), max_acceleration=None)
        for _ in range(args.trials)
    ]
    results = [plan(problem, config) for problem in problems]
    success = np.array([r.success for r in results])
    blocked = np.array(
        [r.history[0].clearance(p.obstacles) < 0.0 for p, r in zip(problems, results, strict=True)]
    )

    times = 1e3 * np.array([r.solve_time for r in results])
    print(f"trials        {args.trials} ({args.obstacles} obstacles, seed {args.seed})")
    print(f"success rate  {100 * success.mean():.1f} %")
    if blocked.any():
        print(
            f"  of the {blocked.sum()} layouts that block the obstacle-free guess: "
            f"{100 * success[blocked].mean():.1f} %"
        )
    print(f"solve time    {np.median(times):.1f} ms median, {np.percentile(times, 95):.1f} ms p95")


if __name__ == "__main__":
    main()
