# bezier-scp-planner

[![Paper](https://img.shields.io/badge/JKSAS-10.5139%2FJKSAS.2026.54.9.965-1f6fb4)](https://doi.org/10.5139/JKSAS.2026.54.9.965)
[![Python](https://img.shields.io/badge/python-3.10%2B-1f6fb4)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-2a9d5c)](LICENSE)

Plan smooth, collision-free 3D trajectories in milliseconds. The trajectory is a single
Bézier curve, so its cost and constraints are exact matrix expressions of a few control
points. Obstacles are avoided by solving a short sequence of convex quadratic programs.

<p align="center">
  <img src="docs/images/scp.gif" width="640" alt="The trajectory moving out of three obstacles over the SCP iterations">
</p>

This is the reference implementation of
[*Formulation of Bézier Curve-Based Convex Trajectory Optimization and Sequential Convex
Programming for Collision Avoidance*](https://doi.org/10.5139/JKSAS.2026.54.9.965)
(JKSAS, 2026).

## Install

```bash
git clone https://github.com/chol803/bezier-scp-planner.git
cd bezier-scp-planner
pip install -e ".[plot]"
```

The planner needs only NumPy, SciPy and [OSQP](https://osqp.org). The `plot` extra adds
Matplotlib for the examples.

## Use

```python
from bezier_scp import PlannerConfig, Problem, Sphere, plan

problem = Problem(
    start=(0, 0, 0),
    goal=(10, 0, 0),
    duration=5.0,
    obstacles=[Sphere(center=(5, 0.3, 0), radius=1.5)],
    max_acceleration=4.0,
)
result = plan(problem, PlannerConfig(return_best=True))

result.success  # True
result.clearance  # distance to the nearest obstacle [m]
result.trajectory.position(2.5)  # also velocity, acceleration and control
```

Set `mean_motion` to plan relative motion between satellites: the cost then accounts for
the Clohessy-Wiltshire dynamics. `bezier_scp.scenarios.rendezvous` builds the rendezvous
problem of the paper.

| Example | What it shows |
|---|---|
| `python examples/quickstart.py` | One rendezvous around three obstacles, with plots |
| `python examples/monte_carlo.py --trials 1000` | Success rate over random obstacle layouts |
| `python examples/animate_scp.py` | The animation above |

## How it works

1. **Exact cost.** With the control points stacked in $P$, the derivative matrix $D$, the
   elevation matrix $E$ and the Gram matrix $G$ of the Bernstein polynomials give the control
   effort in closed form, without numerical integration:

   $$J = \int_0^T \lVert u(t) \rVert^2 dt = x^\top H x, \qquad x = \mathrm{vec}(P)$$

2. **Subdivision.** De Casteljau's algorithm cuts the curve into $K$ segments. The control
   points of segment $i$ are $M_i P$ with a constant matrix $M_i$.

3. **Separating planes.** For an obstacle with centre $c$ and radius $r$, the normal
   $\hat n$ points from $c$ to the centroid of the segment's control points. Requiring

   $$\hat n^\top (M_i P)_k \ge \hat n^\top c + r \qquad \text{for every control point } k$$

   keeps the whole segment outside the sphere, because a Bézier curve stays inside the
   convex hull of its control points. Thrust limits are imposed the same way.

4. **Iterate.** The planes depend on the current curve, so the QP is solved again with
   updated planes until the control points stop moving.

<p align="center">
  <img src="docs/images/profiles.png" width="720" alt="Position, velocity, control acceleration and clearance over time">
</p>

## Results

1000 random layouts per row with the default settings ($N=4$, $K=5$). Reproduce a row with
`python examples/monte_carlo.py --trials 1000 --obstacles 3 [--best]`.

| Obstacles | Success (paper) | Success (this code) | With `return_best=True` |
|:-:|:-:|:-:|:-:|
| 1 | 97.2 % | 97.1 % | 99.4 % |
| 3 | 90.6 % | 90.6 % | 98.8 % |
| 5 | 82.8 % | 82.8 % | 96.5 % |

In many layouts the obstacle-free guess is already collision-free. Counting only the 365 of
1000 three-obstacle layouts that block it, the success rate is 74.5 %, or 96.7 % with
`return_best=True`. The planning time was about 10 ms on one CPU core.

## Options

| `PlannerConfig` | Default | Meaning |
|---|:-:|---|
| `degree` | 4 | Bézier degree $N$ |
| `segments` | 5 | Number of segments $K$; more segments fit tighter gaps |
| `split` | `"arc_length"` | Cut at equal arc length or, with `"uniform"`, at equal parameter steps |
| `safety_margin` | 0 | Extra distance kept from obstacles [m] |
| `max_iterations` | 10 | Limit on the SCP iterations |
| `return_best` | `False` | Return the cheapest collision-free iterate instead of the last one |

## Limitations

- The planes change with the curve, so the iterations can alternate between two sides of an
  obstacle instead of converging. `return_best=True` handles most of these cases.
- Each segment avoids only its nearest obstacle, so a trajectory is not guaranteed to be
  collision-free. Always check `result.success`, which tests 800 points on the curve.
- Obstacles are static spheres and the duration is fixed.

## Citation

```bibtex
@article{choi2026bezier,
  author  = {Choi, JiWoong and Lee, Suwon},
  title   = {Formulation of {B\'ezier} Curve-Based Convex Trajectory Optimization and
             Sequential Convex Programming for Collision Avoidance},
  journal = {Journal of the Korean Society for Aeronautical and Space Sciences},
  volume  = {54},
  number  = {9},
  pages   = {965--978},
  year    = {2026},
  doi     = {10.5139/JKSAS.2026.54.9.965}
}
```

## License

[MIT](LICENSE)
