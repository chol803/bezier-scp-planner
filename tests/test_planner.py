import numpy as np
import pytest

from bezier_scp import PlannerConfig, Problem, Sphere, Status, plan
from bezier_scp.scenarios import random_obstacles, rendezvous

OBSTACLES = [
    Sphere((4.0, -76.0, 2.0), 10.0),
    Sphere((-9.0, -53.0, 2.0), 8.0),
    Sphere((-6.0, -29.0, 0.0), 12.0),
]


def test_minimum_acceleration_has_the_known_solution():
    """Without dynamics or obstacles the rest-to-rest optimum is 3 s^2 - 2 s^3."""
    problem = Problem(start=(0, 0, 0), goal=(1, 2, 3), duration=2.0)
    result = plan(problem, PlannerConfig(osqp={"eps_abs": 1e-9, "eps_rel": 1e-9}))
    s = np.linspace(0.0, 1.0, 50)
    expected = np.outer(3 * s**2 - 2 * s**3, [1, 2, 3])
    np.testing.assert_allclose(result.trajectory.position(2.0 * s), expected, atol=1e-6)
    assert result.cost == pytest.approx(12 * 14 / 2.0**3, rel=1e-6)
    assert result.success


def test_rendezvous_avoids_obstacles_and_meets_the_boundary_conditions():
    problem = rendezvous(OBSTACLES)
    result = plan(problem, PlannerConfig(max_iterations=15))
    assert result.history[0].clearance(problem.obstacles) < 0.0
    assert result.success
    ends = [0.0, problem.duration]
    np.testing.assert_allclose(
        result.trajectory.position(ends), [problem.start, problem.goal], atol=1e-2
    )
    np.testing.assert_allclose(result.trajectory.velocity(ends), 0.0, atol=1e-3)


def test_acceleration_limit_holds_along_the_whole_curve():
    free = plan(rendezvous(max_acceleration=None))
    t = np.linspace(0.0, 600.0, 500)
    limit = 0.95 * np.abs(free.trajectory.control(t)).max()
    bounded = plan(rendezvous(max_acceleration=limit), PlannerConfig(degree=8))
    assert np.abs(bounded.trajectory.control(t)).max() <= limit + 1e-5


def test_safety_margin_is_respected():
    result = plan(rendezvous(OBSTACLES), PlannerConfig(max_iterations=15, safety_margin=1.0))
    assert result.success
    assert result.clearance >= 1.0


def test_success_rate_matches_the_paper():
    """The paper reports 90.6 % over 1000 layouts with three obstacles."""
    rng = np.random.default_rng(0)
    results = [
        plan(rendezvous(random_obstacles(rng, 3), max_acceleration=None)) for _ in range(150)
    ]
    assert np.mean([r.success for r in results]) > 0.85


def test_best_iterate_is_the_cheapest_collision_free_one():
    problem = rendezvous(OBSTACLES)
    last = plan(problem)
    best = plan(problem, PlannerConfig(return_best=True))
    assert best.success
    assert best.cost <= last.cost
    assert any(best.trajectory is iterate for iterate in best.history)


def test_blocked_segment_is_reported():
    """An obstacle on the goal leaves no feasible plane."""
    result = plan(rendezvous([Sphere((0.0, 0.0, 0.0), 10.0)]))
    assert result.status is Status.INFEASIBLE
    assert not result.success


@pytest.mark.parametrize(
    "arguments",
    [{"start": (0, 0)}, {"duration": 0.0}, {"max_acceleration": -1.0}],
)
def test_invalid_problem_is_rejected(arguments):
    with pytest.raises(ValueError):
        Problem(**({"start": (0, 0, 0), "goal": (1, 0, 0), "duration": 1.0} | arguments))
