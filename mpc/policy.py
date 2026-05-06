"""
CasADi / IPOPT MPC solver — arXiv 2505.04935 (paper-faithful).

Optimal control problem solved at every MPC step (eq. 7–12):

    min   Φ(x_N) + Σ_{k=0}^{N-1} L(x_k, u_k, u_{k-1})
    s.t.  x_{k+1} = f(x_k, u_k)          [KBM dynamics, eq. 3]
          x_min ≤ x_k ≤ x_max             [state bounds, eq. 10]
          u_min ≤ u_k ≤ u_max             [input bounds, eq. 11]
          collision-avoidance constraints  [eq. 12, Section IV]

Stage cost (eq. 6):
    L = (x−x_ref)ᵀ Q (x−x_ref) + (u_k − u_{k−1})ᵀ R (u_k − u_{k−1})
    Note: R penalises Δu = u_k − u_{k-1}, NOT raw u_k.

Terminal cost (eq. 5):
    Φ = (x_N − x_ref)ᵀ Sf (x_N − x_ref)

Solver: IPOPT interior-point (ref [25] in paper).
NLP is built once per obstacle set and warm-started between MPC cycles.
"""

from __future__ import annotations

from dataclasses import dataclass
import io
import sys
import time

import casadi as ca
import numpy as np

from .dynamics import BicycleKinematics
from .constraints import (
    compute_ego_vertices_sym,
    msde_constraints,
    svm_constraints,
    circle_obstacle_constraints,
)


@dataclass
class SolveInfo:
    """Metadata returned alongside each optimal control sequence."""
    solve_time: float
    converged: bool


def _wrap_angle(angle: float) -> float:
    return (angle + np.pi) % (2 * np.pi) - np.pi


class MPCSolver:
    """NLP-based MPC with polygon-aware collision avoidance.

    Parameters
    ----------
    dynamics    : BicycleKinematics — used for warm-start rollouts
    Q, R, Sf    : weight matrices (numpy diagonal arrays)
    vehicle_cfg : dict — length, width, wheelbase, rear_overhang, limits
    mpc_cfg     : dict — dt, horizon, safety_margin, acc_limit,
                         steer_rate_lim, method ('msde' or 'svm')
    """

    def __init__(
        self,
        dynamics: BicycleKinematics,
        Q: np.ndarray,
        R: np.ndarray,
        Sf: np.ndarray,
        vehicle_cfg: dict,
        mpc_cfg: dict,
    ) -> None:
        self.dynamics = dynamics
        self.Q = Q
        self.R = R
        self.Sf = Sf
        self.vehicle_cfg = vehicle_cfg
        self.mpc_cfg = mpc_cfg

        self.N   = int(mpc_cfg.get("horizon", 20))
        self.dt  = float(mpc_cfg.get("dt", 0.2))
        self.L   = float(vehicle_cfg.get("wheelbase", 2.5))

        self.acc_limit       = float(mpc_cfg.get("acc_limit", 1.0))
        self.steer_rate_lim  = float(mpc_cfg.get("steer_rate_lim", 6.28))
        self.steer_ang_limit = float(vehicle_cfg.get("steer_ang_limit", 0.70))
        self.vel_limit       = float(vehicle_cfg.get("vel_limit", 2.0))
        self.d_margin        = float(mpc_cfg.get("safety_margin", 0.05))
        self.method          = str(mpc_cfg.get("method", "msde")).lower()

        # SVM hyper-parameters (paper Section IV-A)
        self.svm_eps   = float(mpc_cfg.get("svm_eps",   1e-6))
        self.svm_alpha = float(mpc_cfg.get("svm_alpha", 1e-4))

        # IPOPT time budget per call
        self.max_cpu_time = float(
            mpc_cfg.get("max_cpu_time_msde", 30.0)
            if self.method == "msde"
            else mpc_cfg.get("max_cpu_time", 10.0)
        )

        # Warm-start storage (shifted after each solve)
        self._warm_x: np.ndarray | None = None   # (N+1, 5)
        self._warm_u: np.ndarray | None = None   # (N, 2)

        # Cached NLP (rebuilt only when the obstacle set changes)
        self._cached_opti:       ca.Opti | None = None
        self._cached_X          = None
        self._cached_U          = None
        self._cached_x0_param   = None
        self._cached_xref_param = None
        self._cached_uprev_param = None          # ← NEW: u_{k-1} parameter
        self._cached_obs_key:   tuple | None = None

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def reset_warm_start(self) -> None:
        """Discard warm-start and force NLP rebuild on next call."""
        self._warm_x = None
        self._warm_u = None
        self._cached_opti = None

    def solve(
        self,
        x: np.ndarray,
        goal: np.ndarray,
        obstacles: list,
    ) -> tuple[np.ndarray, np.ndarray, SolveInfo]:
        """Solve one MPC step.

        Parameters
        ----------
        x         : (5,) current state [px, py, v, θ, δ]
        goal      : (5,) reference state
        obstacles : list of (n,2) polygon arrays or circle dicts

        Returns
        -------
        u_opt  : (N, 2) optimal control sequence
        x_pred : (N+1, 5) predicted trajectory
        info   : SolveInfo
        """
        obs_key = self._obstacles_key(obstacles)
        if self._cached_opti is None or self._cached_obs_key != obs_key:
            self._build_nlp(obstacles)
            self._cached_obs_key = obs_key

        t0 = time.time()
        u_opt, x_pred, converged = self._solve_nlp(x, goal)
        return u_opt, x_pred, SolveInfo(
            solve_time=time.time() - t0, converged=converged
        )

    # ------------------------------------------------------------------
    # NLP construction
    # ------------------------------------------------------------------

    def _obstacles_key(self, obstacles: list) -> tuple:
        parts = []
        for obs in obstacles:
            if isinstance(obs, dict) and obs.get("type") == "circle":
                parts.append(b"circle")
                parts.append(np.asarray(obs["center"], dtype=float).tobytes())
                parts.append(np.array([float(obs["radius"])]).tobytes())
            else:
                parts.append(np.asarray(obs, dtype=float).tobytes())
        return tuple(parts)

    def _build_nlp(self, obstacles: list) -> None:
        """Compile the parametric Opti NLP for the current obstacle set.

        Called once per unique obstacle configuration; subsequent calls
        just update parameter values (x0, x_ref, u_prev).
        """
        opti = ca.Opti()
        N, nx, nu = self.N, 5, 2

        # ── Decision variables ─────────────────────────────────────────
        X = opti.variable(nx, N + 1)   # predicted states  x_0 … x_N
        U = opti.variable(nu, N)       # control inputs    u_0 … u_{N-1}

        # ── Parameters (updated each call without rebuilding the NLP) ──
        x0_p    = opti.parameter(nx)   # current state
        xref_p  = opti.parameter(nx)   # goal state
        uprev_p = opti.parameter(nu)   # u_{-1} (last applied control)

        # ── Initial condition ──────────────────────────────────────────
        opti.subject_to(X[:, 0] == x0_p)

        # ── Dynamics constraints (KBM, paper eq. 3) ───────────────────
        # Reuse the compiled CasADi function from self.dynamics._f
        # to avoid duplicating the model equations here.
        for k in range(N):
            x_next = self.dynamics._f(X[:, k], U[:, k])
            opti.subject_to(X[:, k + 1] == x_next)

        # ── Cost function (paper eq. 4–6) ─────────────────────────────
        # Stage cost uses Δu = u_k − u_{k-1}  (paper eq. 6 exactly).
        Q_dm  = ca.DM(self.Q)
        R_dm  = ca.DM(self.R)
        Sf_dm = ca.DM(self.Sf)

        cost = ca.MX(0)
        u_prev_k = uprev_p                     # u_{k-1} for k=0 is u_{-1}
        for k in range(N):
            dx   = X[:, k] - xref_p
            du   = U[:, k] - u_prev_k          # Δu = u_k − u_{k-1}
            cost += ca.mtimes([dx.T, Q_dm, dx]) + ca.mtimes([du.T, R_dm, du])
            u_prev_k = U[:, k]

        # Terminal cost (eq. 5)
        dx_N = X[:, N] - xref_p
        cost += ca.mtimes([dx_N.T, Sf_dm, dx_N])

        opti.minimize(cost)

        # ── Box constraints (paper eq. 10–11) ─────────────────────────
        for k in range(N):
            opti.subject_to(
                opti.bounded(-self.acc_limit,      U[0, k], self.acc_limit))
            opti.subject_to(
                opti.bounded(-self.steer_rate_lim, U[1, k], self.steer_rate_lim))

        for k in range(N + 1):
            opti.subject_to(
                opti.bounded(-self.vel_limit,       X[2, k], self.vel_limit))
            opti.subject_to(
                opti.bounded(-self.steer_ang_limit, X[4, k], self.steer_ang_limit))

        # ── Collision-avoidance constraints (paper Section IV) ─────────
        # Applied at k = 1 … N (k=0 is the current state, already committed).
        vcfg_m = dict(self.vehicle_cfg)
        vcfg_m["safety_margin"] = self.d_margin

        for k in range(1, N + 1):
            ego_verts = compute_ego_vertices_sym(
                X[0, k], X[1, k], X[3, k], vcfg_m
            )
            for obs in obstacles:
                if isinstance(obs, dict) and obs.get("type") == "circle":
                    circle_obstacle_constraints(
                        opti, ego_verts,
                        obs["center"], obs["radius"],
                        d_margin=self.d_margin,
                    )
                    continue

                obs_arr = np.asarray(obs, dtype=float)
                if obs_arr.ndim != 2 or obs_arr.shape[1] != 2:
                    continue

                if self.method == "svm":
                    reg = svm_constraints(
                        opti, ego_verts, obs_arr,
                        eps=self.svm_eps, alpha=self.svm_alpha,
                    )
                    cost += reg          # SVM regulariser added to objective
                else:
                    msde_constraints(
                        opti, ego_verts, obs_arr,
                        d_margin=self.d_margin,
                        px=X[0, k], py=X[1, k], theta=X[3, k],
                        vehicle_cfg=vcfg_m,
                    )

        # Minimise updated cost expression (SVM adds regulariser terms)
        opti.minimize(cost)

        # ── IPOPT solver options (paper Section V-B) ──────────────────
        p_opts = {"expand": True}
        s_opts = {
            "max_iter":             5000,
            "max_cpu_time":         self.max_cpu_time,
            "print_level":          0,
            "sb":                   "yes",
            "warm_start_init_point":"yes",
            "mu_strategy":          "adaptive",
            "tol":                  1e-4,
            "acceptable_tol":       1e-3,
            "acceptable_iter":      10,
            "linear_solver":        "mumps",
        }
        opti.solver("ipopt", p_opts, s_opts)

        # Cache
        self._cached_opti        = opti
        self._cached_X           = X
        self._cached_U           = U
        self._cached_x0_param    = x0_p
        self._cached_xref_param  = xref_p
        self._cached_uprev_param = uprev_p

    # ------------------------------------------------------------------
    # NLP solve
    # ------------------------------------------------------------------

    def _solve_nlp(
        self,
        x0: np.ndarray,
        goal: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, bool]:
        """Set parameters, warm-start, and call IPOPT."""
        opti = self._cached_opti
        X, U = self._cached_X, self._cached_U
        N, nx, nu = self.N, 5, 2

        opti.set_value(self._cached_x0_param,   x0)
        opti.set_value(self._cached_xref_param, goal)

        # u_{-1}: last applied control (or zeros at episode start)
        u_prev = self._warm_u[0] if self._warm_u is not None else np.zeros(nu)
        opti.set_value(self._cached_uprev_param, u_prev)

        # Warm-start initial guess
        if self._warm_x is not None:
            for k in range(N + 1):
                opti.set_initial(X[:, k], self._warm_x[k])
            for k in range(N):
                opti.set_initial(U[:, k], self._warm_u[k])
        else:
            for k in range(N + 1):
                opti.set_initial(X[:, k], x0)
            for k in range(N):
                opti.set_initial(U[:, k], np.zeros(nu))

        # Solve — suppress CasADi / IPOPT stdout
        converged = True
        old_stdout = sys.stdout
        sys.stdout = io.StringIO()
        try:
            sol   = opti.solve()
            x_opt = np.array(sol.value(X)).T   # (N+1, 5)
            u_opt = np.array(sol.value(U)).T   # (N, 2)
        except RuntimeError:
            converged = False
            x_opt = np.array(opti.debug.value(X)).T
            u_opt = np.array(opti.debug.value(U)).T
        finally:
            sys.stdout = old_stdout

        # Shift warm-start forward by one step (receding horizon)
        self._warm_x = np.zeros((N + 1, nx))
        self._warm_u = np.zeros((N, nu))
        if N > 1:
            self._warm_x[:N]    = x_opt[1:]
            self._warm_x[N]     = x_opt[N]
            self._warm_u[:N - 1] = u_opt[1:]
            self._warm_u[N - 1]  = u_opt[N - 1]
        else:
            self._warm_x = x_opt.copy()
            self._warm_u = u_opt.copy()

        return u_opt, x_opt, converged
