"""
MPC solver with MSDE (Minimum Signed Distance to Edges) collision avoidance.

Uses CasADi Opti + IPOPT to solve the NLP at each control cycle.
"""

import time
import casadi as ca
import numpy as np
from dataclasses import dataclass, field

from mpc.dynamics import BicycleKinematics
from mpc.cost import stage_cost, terminal_cost


# -----------------------------------------------------------------------
# Data classes
# -----------------------------------------------------------------------

@dataclass
class SolveInfo:
    """Diagnostics from a single MPC solve."""
    solve_time: float = 0.0       # wall-clock seconds
    converged: bool = False
    cost: float = float("inf")


# -----------------------------------------------------------------------
# Geometry helpers (symbolic, CasADi)
# -----------------------------------------------------------------------

def _vehicle_vertices_sym(px, py, theta, length, width, rear_overhang):
    """Return a (4, 2) CasADi expression for the vehicle rectangle corners.

    Reference point (px, py) is the centre of the rear axle.
    Order: rear-left, rear-right, front-right, front-left.
    """
    hw = width / 2.0
    rear = -rear_overhang
    front = length - rear_overhang

    c = ca.cos(theta)
    s = ca.sin(theta)

    # Body-frame corners → world frame
    corners = []
    for bx, by in [(rear, hw), (rear, -hw), (front, -hw), (front, hw)]:
        wx = px + bx * c - by * s
        wy = py + bx * s + by * c
        corners.append(ca.horzcat(wx, wy))
    return ca.vertcat(*corners)                        # (4, 2)


def _edge_line_coeffs(vertices: np.ndarray):
    """Compute (α, β, γ) for each edge of a convex polygon.

    Edge i connects vertices[i] → vertices[(i+1) % n].
    The line is: α·x + β·y + γ = 0, oriented so that interior points
    yield α·x + β·y + γ > 0 (using the centroid as reference).

    Parameters
    ----------
    vertices : (n, 2) ndarray — convex polygon in order.

    Returns
    -------
    coeffs : (n, 3) ndarray — each row is (α, β, γ).
    """
    n = len(vertices)
    centroid = vertices.mean(axis=0)
    coeffs = np.zeros((n, 3))

    for i in range(n):
        p1 = vertices[i]
        p2 = vertices[(i + 1) % n]
        dx, dy = p2 - p1
        # Normal pointing inward (towards centroid)
        alpha = -dy
        beta = dx
        gamma = -(alpha * p1[0] + beta * p1[1])

        # Ensure centroid is on the positive side
        if alpha * centroid[0] + beta * centroid[1] + gamma < 0:
            alpha, beta, gamma = -alpha, -beta, -gamma

        # Normalise so that ||(α,β)|| = 1  →  value = signed distance
        norm = np.sqrt(alpha**2 + beta**2) + 1e-30
        coeffs[i] = [alpha / norm, beta / norm, gamma / norm]

    return coeffs


# -----------------------------------------------------------------------
# MPCSolver
# -----------------------------------------------------------------------

class MPCSolver:
    """Receding-horizon MPC with MSDE polygon collision avoidance."""

    def __init__(self, dynamics: BicycleKinematics,
                 Q: np.ndarray, R: np.ndarray, Sf: np.ndarray,
                 vehicle_cfg: dict, mpc_cfg: dict):
        """
        Parameters
        ----------
        dynamics   : BicycleKinematics instance
        Q, R, Sf   : cost weight matrices (numpy)
        vehicle_cfg: dict with keys length, width, wheelbase, rear_overhang,
                     vel_limit, steer_ang_limit
        mpc_cfg    : dict with keys dt, horizon, max_steps, safety_margin
        """
        self.dynamics = dynamics
        self.Q = Q
        self.R = R
        self.Sf = Sf

        self.L = vehicle_cfg["wheelbase"]
        self.length = vehicle_cfg["length"]
        self.width = vehicle_cfg["width"]
        self.rear_overhang = vehicle_cfg.get("rear_overhang", 0.8)

        self.N = mpc_cfg["horizon"]
        self.dt = mpc_cfg["dt"]
        self.d_margin = mpc_cfg.get("safety_margin", 0.05)

        self.v_lim = vehicle_cfg["vel_limit"]
        self.steer_lim = vehicle_cfg["steer_ang_limit"]
        self.acc_lim = mpc_cfg.get("acc_limit",
                                    vehicle_cfg.get("acc_limit", 1.0))
        self.steer_rate_lim = mpc_cfg.get("steer_rate_lim",
                                           vehicle_cfg.get("steer_rate_lim", 6.28))

        # Warm-start storage
        self._prev_x = None
        self._prev_u = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def solve(self, x0: np.ndarray, x_ref: np.ndarray,
              obstacles: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, SolveInfo]:
        """Solve one MPC step.

        Parameters
        ----------
        x0        : (5,) current state  [px, py, v, θ, δ]
        x_ref     : (5,) reference/goal state
        obstacles : list of (M, 2) convex polygon vertex arrays

        Returns
        -------
        u_opt  : (N, 2) optimal control sequence [v̇, δ̇]
        x_pred : (N+1, 5) predicted state trajectory
        info   : SolveInfo
        """
        opti = ca.Opti()

        N = self.N

        # Decision variables
        X = opti.variable(5, N + 1)     # states
        U = opti.variable(2, N)         # controls

        # ---- Cost ----
        J = 0
        x_ref_ca = ca.DM(x_ref)
        for k in range(N):
            J += stage_cost(X[:, k], U[:, k], x_ref_ca, self.Q, self.R)
        J += terminal_cost(X[:, N], x_ref_ca, self.Sf)
        opti.minimize(J)

        # ---- Dynamics constraints ----
        for k in range(N):
            x_k = X[:, k]
            u_k = U[:, k]
            x_next = self.dynamics(x_k, u_k)
            opti.subject_to(X[:, k + 1] == x_next)

        # ---- Initial condition ----
        opti.subject_to(X[:, 0] == x0)

        # ---- State bounds ----
        for k in range(N + 1):
            opti.subject_to(opti.bounded(-self.v_lim, X[2, k], self.v_lim))
            opti.subject_to(opti.bounded(-self.steer_lim, X[4, k], self.steer_lim))

        # ---- Input bounds ----
        for k in range(N):
            opti.subject_to(opti.bounded(-self.acc_lim, U[0, k], self.acc_lim))
            opti.subject_to(opti.bounded(-self.steer_rate_lim, U[1, k], self.steer_rate_lim))

        # ---- MSDE collision avoidance (smooth-min) ----
        # For each vehicle vertex, min signed distance to all edges of
        # each obstacle must be <= -d_margin.
        # We use a smooth approximation:  softmin(d) ≈ -log(Σ exp(-k·d))/k
        # with temperature k (higher = closer to true min but less smooth).
        SMOOTH_K = 20.0
        COLLISION_STRIDE = 2  # only constrain every 2nd horizon step

        obs_coeffs = [_edge_line_coeffs(obs) for obs in obstacles]
        for k in range(0, N + 1, COLLISION_STRIDE):
            verts = _vehicle_vertices_sym(
                X[0, k], X[1, k], X[3, k],
                self.length, self.width, self.rear_overhang)
            for coeffs in obs_coeffs:
                n_edges = coeffs.shape[0]
                for j in range(4):
                    vx = verts[j, 0]
                    vy = verts[j, 1]
                    # Signed distances to each edge
                    dists = [float(coeffs[e, 0]) * vx +
                             float(coeffs[e, 1]) * vy +
                             float(coeffs[e, 2])
                             for e in range(n_edges)]
                    # Smooth min via log-sum-exp
                    exp_sum = sum(ca.exp(-SMOOTH_K * d) for d in dists)
                    d_min_smooth = -ca.log(exp_sum) / SMOOTH_K
                    opti.subject_to(d_min_smooth <= -self.d_margin)

        # ---- Solver options ----
        p_opts = {"expand": True, "print_time": False}
        s_opts = {
            "max_iter": 300,
            "print_level": 0,
            "sb": "yes",
            "warm_start_init_point": "yes",
            "linear_solver": "mumps",
            "output_file": "/dev/null",
        }
        opti.solver("ipopt", p_opts, s_opts)

        # ---- Warm-start ----
        if self._prev_x is not None:
            # Shift by one step
            x_init = np.hstack([self._prev_x[:, 1:], self._prev_x[:, -1:]])
            u_init = np.hstack([self._prev_u[:, 1:], self._prev_u[:, -1:]])
            opti.set_initial(X, x_init)
            opti.set_initial(U, u_init)
        else:
            # Straight-line interpolation
            for i in range(5):
                opti.set_initial(X[i, :], np.linspace(x0[i], x_ref[i], N + 1))
            opti.set_initial(U, 0)

        # ---- Solve ----
        info = SolveInfo()
        t0 = time.perf_counter()
        try:
            sol = opti.solve()
            info.converged = True
            info.cost = float(sol.value(J))
            x_sol = sol.value(X)
            u_sol = sol.value(U)
        except RuntimeError:
            # Use the last iterate even if not converged
            info.converged = False
            x_sol = opti.debug.value(X)
            u_sol = opti.debug.value(U)
        info.solve_time = time.perf_counter() - t0

        # Save for warm-start
        self._prev_x = np.array(x_sol)
        self._prev_u = np.array(u_sol)

        u_opt = np.array(u_sol).T       # (N, 2)
        x_pred = np.array(x_sol).T      # (N+1, 5)
        return u_opt, x_pred, info

    def reset_warm_start(self):
        """Clear warm-start data (call between episodes)."""
        self._prev_x = None
        self._prev_u = None
