"""
Closed-loop MPC simulator and legacy waypoint-sweep collision checker.

MPC receding-horizon loop:
    1.  Solve for optimal controls (solver.solve).
    2.  Apply first control to advance the vehicle one step.
    3.  Check rectangle collision (post-hoc, SAT-based).
    4.  Check goal arrival (paper criterion: pos ≤ 0.2 m, heading ≤ 10°).
    5.  Repeat until success, collision, or max_steps.

Legacy check_collisions sweeps waypoints with both rectangle and
circumscribing-circle checks to demonstrate circle conservatism.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field

from geometry.transforms import vehicle_corners
from geometry.distances import (
    polygon_intersects_polygon,
    circle_collides_polygon,
    circumscribing_radius,
)


# ======================================================================
# Vehicle configuration
# ======================================================================

@dataclass
class VehicleConfig:
    """Physical dimensions of the ego vehicle (paper Section V-A)."""
    length:        float = 4.0
    width:         float = 1.7
    wheelbase:     float = 2.5
    rear_overhang: float = 0.8

    @property
    def circ_radius(self) -> float:
        """Half-diagonal of the bounding box (circumscribing circle radius)."""
        return circumscribing_radius(self.length, self.width)

    @property
    def circ_centre_offset(self) -> float:
        """Longitudinal offset from rear axle to bounding-box centre."""
        return self.length / 2.0 - self.rear_overhang


# ======================================================================
# Result data classes
# ======================================================================

@dataclass
class SimResult:
    """Result of one closed-loop MPC episode."""
    trajectory:      np.ndarray       = field(default_factory=lambda: np.empty((0, 5)))
    controls:        np.ndarray       = field(default_factory=lambda: np.empty((0, 2)))
    solve_times:     list[float]      = field(default_factory=list)
    converged_flags: list[bool]       = field(default_factory=list)
    collision:       bool             = False
    success:         bool             = False
    n_steps:         int              = 0

    @property
    def avg_solve_time(self) -> float:
        return float(np.mean(self.solve_times)) if self.solve_times else 0.0

    @property
    def max_solve_time(self) -> float:
        return float(np.max(self.solve_times)) if self.solve_times else 0.0


@dataclass
class ScenarioResult:
    """Aggregate results across all start positions of one scenario."""
    name:    str            = ""
    dt:      float          = 0.2   # integration step [s] — needed for SCT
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
        """Success Weighted by Completion Time (paper eq. 27).

        SCT = (1/N) Σ_i  S_i · T_min / max(C_i, T_min)

        where C_i = n_steps_i * dt  [seconds]
        and   T_min = min completion time across all episodes [seconds].

        Using seconds (not raw step counts) is essential because the
        paper defines T_i and C_i as wall-clock completion times.
        """
        if not self.results:
            return 0.0
        comp_times = [r.n_steps * self.dt for r in self.results]
        t_min = min(comp_times) if comp_times else 1e-9
        total = sum(
            t_min / max(ct, 1e-9)
            for r, ct in zip(self.results, comp_times)
            if r.success
        )
        return total / self.n_episodes


# ======================================================================
# Episode helpers
# ======================================================================

def _wrap_angle(a: float) -> float:
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def _check_rect_collision(
    state: np.ndarray,
    obstacles: list,
    cfg: VehicleConfig,
) -> bool:
    """SAT rectangle collision check at a single pose (post-hoc)."""
    px, py, _v, theta, _delta = state
    corners = vehicle_corners(
        px, py, theta,
        cfg.length, cfg.width,
        cfg.wheelbase, cfg.rear_overhang,
    )
    for obs in obstacles:
        if isinstance(obs, dict) and obs.get("type") == "circle":
            if circle_collides_polygon(obs["center"], obs["radius"], corners):
                return True
        elif polygon_intersects_polygon(corners, obs):
            return True
    return False


def _at_goal(
    state: np.ndarray,
    goal: np.ndarray,
    pos_tol: float = 0.2,
    ang_tol_deg: float = 10.0,
) -> bool:
    """Paper success criterion: ‖pos‖ ≤ 0.2 m and |Δθ| ≤ 10°."""
    pos_err = float(np.linalg.norm(state[:2] - goal[:2]))
    ang_err = abs(_wrap_angle(float(state[3]) - float(goal[3])))
    return pos_err < pos_tol and ang_err < np.deg2rad(ang_tol_deg)


# ======================================================================
# Closed-loop episode runner
# ======================================================================

def run_episode(
    solver,
    dynamics,
    scenario: dict,
    x0: np.ndarray,
    cfg: VehicleConfig,
    max_steps: int = 200,
) -> SimResult:
    """Run one closed-loop MPC episode from initial state *x0*.

    Parameters
    ----------
    solver    : MPCSolver
    dynamics  : BicycleKinematics
    scenario  : dict with ``'obstacles'`` and ``'goal'``
    x0        : (5,) initial state
    cfg       : VehicleConfig
    max_steps : episode step limit

    Returns
    -------
    SimResult
    """
    obstacles = scenario["obstacles"]
    goal      = scenario["goal"]

    res      = SimResult()
    states   = [x0.copy()]
    controls = []
    x        = x0.copy()

    solver.reset_warm_start()

    for _ in range(max_steps):
        u_opt, _x_pred, info = solver.solve(x, goal, obstacles)
        res.solve_times.append(info.solve_time)
        res.converged_flags.append(info.converged)

        u0 = np.array(u_opt[0]).flatten()
        x  = dynamics(x, u0)
        states.append(x.copy())
        controls.append(u0.copy())

        if _check_rect_collision(x, obstacles, cfg):
            res.collision = True
            break

        if _at_goal(x, goal):
            res.success = True
            break

    res.trajectory = np.array(states)
    res.controls   = np.array(controls) if controls else np.empty((0, 2))
    res.n_steps    = len(controls)
    return res


def run_scenario(
    solver,
    dynamics,
    scenario: dict,
    cfg: VehicleConfig,
    max_steps: int = 200,
    dt: float = 0.2,
) -> ScenarioResult:
    """Run all start positions for one scenario.

    Parameters
    ----------
    dt : integration step [s] — stored in ScenarioResult for SCT computation
    """
    starts = scenario.get("starts", [scenario["start"]])
    sr     = ScenarioResult(name=scenario["name"], dt=dt)

    for i, x0 in enumerate(starts):
        print(f"  Episode {i + 1}/{len(starts)}", end="", flush=True)
        r   = run_episode(solver, dynamics, scenario, x0, cfg, max_steps)
        tag = "✅" if r.success else ("💥" if r.collision else "⏱")
        print(f"  {tag}  steps={r.n_steps}  "
              f"avg={r.avg_solve_time * 1e3:.1f} ms  "
              f"max={r.max_solve_time * 1e3:.1f} ms")
        sr.results.append(r)

    return sr


# ======================================================================
# Legacy waypoint-sweep collision checker (demo mode only)
# ======================================================================

@dataclass
class CollisionResult:
    """Per-waypoint rectangle and circumscribing-circle collision flags."""
    rect_collisions: list[bool] = field(default_factory=list)
    circ_collisions: list[bool] = field(default_factory=list)

    @property
    def any_rect(self) -> bool:
        return any(self.rect_collisions)

    @property
    def any_circ(self) -> bool:
        return any(self.circ_collisions)


def _circ_centre(
    px: float, py: float, theta: float, cfg: VehicleConfig
) -> np.ndarray:
    off = cfg.circ_centre_offset
    return np.array([px + off * np.cos(theta), py + off * np.sin(theta)])


def check_collisions(
    waypoints: np.ndarray,
    obstacles: list,
    cfg: VehicleConfig,
) -> CollisionResult:
    """Per-waypoint rectangle + circumscribing-circle collision sweep.

    Used only in demo mode to illustrate circle-approximation conservatism.

    Parameters
    ----------
    waypoints : (M, 3) array of [px, py, theta]
    obstacles : list of polygon arrays or circle dicts
    cfg       : VehicleConfig
    """
    result = CollisionResult()
    for wp in waypoints:
        px, py, theta = float(wp[0]), float(wp[1]), float(wp[2])
        corners = vehicle_corners(
            px, py, theta,
            cfg.length, cfg.width,
            cfg.wheelbase, cfg.rear_overhang,
        )
        cc = _circ_centre(px, py, theta, cfg)
        cr = cfg.circ_radius

        rect_hit = any(
            circle_collides_polygon(obs["center"], obs["radius"], corners)
            if isinstance(obs, dict) and obs.get("type") == "circle"
            else polygon_intersects_polygon(corners, obs)
            for obs in obstacles
        )
        circ_hit = any(
            np.linalg.norm(cc - obs["center"]) <= cr + obs["radius"]
            if isinstance(obs, dict) and obs.get("type") == "circle"
            else circle_collides_polygon(cc, cr, obs)
            for obs in obstacles
        )
        result.rect_collisions.append(rect_hit)
        result.circ_collisions.append(circ_hit)

    return result
