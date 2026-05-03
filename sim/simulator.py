"""
Closed-loop MPC simulator and legacy waypoint-sweep collision checker.

The MPC simulator runs the solver in a receding-horizon loop:
    1.  Solve for optimal controls given current state + obstacles.
    2.  Apply the first control to advance the vehicle.
    3.  Check for collisions and goal arrival.
    4.  Repeat until success, collision, or step limit.

The legacy `check_collisions` function is preserved for backward
compatibility with the circle-vs-rectangle demo.
"""

import time
import numpy as np
from dataclasses import dataclass, field

from geometry.transforms import vehicle_corners
from geometry.distances import (
    polygon_intersects_polygon,
    circle_collides_polygon,
    circumscribing_radius,
)


# ======================================================================
# Vehicle config (shared by both old and new code)
# ======================================================================

@dataclass
class VehicleConfig:
    length: float = 4.0
    width: float = 1.7
    wheelbase: float = 2.5
    rear_overhang: float = 0.8

    @property
    def circ_radius(self) -> float:
        return circumscribing_radius(self.length, self.width)

    @property
    def circ_centre_offset(self) -> float:
        return self.length / 2.0 - self.rear_overhang


# ======================================================================
# MPC simulation results
# ======================================================================

@dataclass
class SimResult:
    """Result of one closed-loop MPC episode."""
    trajectory: np.ndarray = field(default_factory=lambda: np.empty((0, 5)))
    controls: np.ndarray = field(default_factory=lambda: np.empty((0, 2)))
    solve_times: list[float] = field(default_factory=list)
    converged_flags: list[bool] = field(default_factory=list)
    collision: bool = False
    success: bool = False
    n_steps: int = 0

    @property
    def avg_solve_time(self) -> float:
        return float(np.mean(self.solve_times)) if self.solve_times else 0.0

    @property
    def max_solve_time(self) -> float:
        return float(np.max(self.solve_times)) if self.solve_times else 0.0


@dataclass
class ScenarioResult:
    """Aggregate results for a multi-start scenario."""
    name: str = ""
    results: list[SimResult] = field(default_factory=list)

    @property
    def n_episodes(self) -> int:
        return len(self.results)

    @property
    def n_success(self) -> int:
        return sum(r.success for r in self.results)

    @property
    def success_rate(self) -> float:
        return self.n_success / max(self.n_episodes, 1)

    @property
    def sct(self) -> float:
        """Success weighted by completion time (paper metric)."""
        if not self.results:
            return 0.0
        times = [r.n_steps for r in self.results]
        min_t = min(times)
        total = 0.0
        for r in self.results:
            if r.success:
                total += min_t / max(r.n_steps, 1)
        return total / self.n_episodes


# ======================================================================
# Closed-loop MPC episode runner
# ======================================================================

def _check_rect_collision(state: np.ndarray, obstacles: list[np.ndarray],
                          cfg: VehicleConfig) -> bool:
    """Post-hoc rectangle collision check at a single pose."""
    px, py, v, theta, delta = state
    corners = vehicle_corners(px, py, theta,
                              cfg.length, cfg.width,
                              cfg.wheelbase, cfg.rear_overhang)
    for obs in obstacles:
        if polygon_intersects_polygon(corners, obs):
            return True
    return False


def _at_goal(state: np.ndarray, goal: np.ndarray,
             pos_tol: float = 0.2, ang_tol_deg: float = 10.0) -> bool:
    """Check if state is within tolerance of the goal (paper criterion)."""
    pos_err = np.linalg.norm(state[:2] - goal[:2])
    ang_err = abs(_wrap_angle(state[3] - goal[3]))
    return pos_err < pos_tol and ang_err < np.deg2rad(ang_tol_deg)


def _wrap_angle(a: float) -> float:
    return (a + np.pi) % (2 * np.pi) - np.pi


def run_episode(solver, dynamics, scenario: dict,
                x0: np.ndarray, cfg: VehicleConfig,
                max_steps: int = 3000) -> SimResult:
    """Run one closed-loop MPC episode.

    Parameters
    ----------
    solver    : MPCSolver instance
    dynamics  : BicycleKinematics instance (numpy rollout)
    scenario  : dict with 'obstacles' and 'goal'
    x0        : (5,) initial state
    cfg       : VehicleConfig
    max_steps : maximum simulation steps

    Returns
    -------
    SimResult
    """
    obstacles = scenario["obstacles"]
    goal = scenario["goal"]

    res = SimResult()
    states = [x0.copy()]
    controls = []
    x = x0.copy()

    solver.reset_warm_start()

    for step in range(max_steps):
        # Solve MPC
        u_opt, x_pred, info = solver.solve(x, goal, obstacles)
        res.solve_times.append(info.solve_time)
        res.converged_flags.append(info.converged)

        # Apply first control
        u0 = u_opt[0]
        x = dynamics(x, u0)
        states.append(x.copy())
        controls.append(u0.copy())

        # Collision check
        if _check_rect_collision(x, obstacles, cfg):
            res.collision = True
            break

        # Goal check
        if _at_goal(x, goal):
            res.success = True
            break

    res.trajectory = np.array(states)
    res.controls = np.array(controls) if controls else np.empty((0, 2))
    res.n_steps = len(controls)
    return res


def run_scenario(solver, dynamics, scenario: dict,
                 cfg: VehicleConfig,
                 max_steps: int = 200) -> ScenarioResult:
    """Run all start positions for a scenario."""
    starts = scenario.get("starts", [scenario["start"]])
    sr = ScenarioResult(name=scenario["name"])

    for i, x0 in enumerate(starts):
        print(f"  Episode {i+1}/{len(starts)}", end="", flush=True)
        r = run_episode(solver, dynamics, scenario, x0, cfg, max_steps)
        tag = "✅" if r.success else ("💥" if r.collision else "⏱")
        print(f"  {tag}  steps={r.n_steps}  "
              f"solve_avg={r.avg_solve_time:.3f}s  "
              f"solve_max={r.max_solve_time:.3f}s")
        sr.results.append(r)

    return sr


# ======================================================================
# Legacy: waypoint-sweep collision checker
# ======================================================================

@dataclass
class CollisionResult:
    """Per-step collision flags for a trajectory (legacy)."""
    rect_collisions: list[bool] = field(default_factory=list)
    circ_collisions: list[bool] = field(default_factory=list)

    @property
    def any_rect(self) -> bool:
        return any(self.rect_collisions)

    @property
    def any_circ(self) -> bool:
        return any(self.circ_collisions)


def _circ_centre(px, py, theta, cfg: VehicleConfig):
    off = cfg.circ_centre_offset
    return np.array([px + off * np.cos(theta),
                     py + off * np.sin(theta)])


def check_collisions(waypoints: np.ndarray,
                     obstacles: list[np.ndarray],
                     cfg: VehicleConfig) -> CollisionResult:
    """Legacy per-waypoint rectangle + circle collision sweep."""
    result = CollisionResult()
    for wp in waypoints:
        px, py, theta = wp
        corners = vehicle_corners(px, py, theta,
                                  cfg.length, cfg.width,
                                  cfg.wheelbase, cfg.rear_overhang)
        cc = _circ_centre(px, py, theta, cfg)
        cr = cfg.circ_radius

        rect_hit = any(polygon_intersects_polygon(corners, obs)
                       for obs in obstacles)
        circ_hit = any(circle_collides_polygon(cc, cr, obs)
                       for obs in obstacles)

        result.rect_collisions.append(rect_hit)
        result.circ_collisions.append(circ_hit)
    return result
