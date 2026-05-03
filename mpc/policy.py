"""
CasADi / IPOPT MPC solver implementing arXiv 2505.04935.

Full NLP-based MPC solver with:
* Kinematic Bicycle Model dynamics constraints (Eq. 2)
* Quadratic stage + terminal cost (Eq. 4)
* Box constraints on states and inputs (Eq. 3)
* Collision-avoidance constraints — SVM (Sec IV-A) or MSDE (Sec IV-B)
* IPOPT interior-point solver [25]
* Warm-starting between MPC cycles

The NLP is built once per obstacle set and cached.  Only the x0 and
x_ref parameters change between calls, so IPOPT warm-starts from the
previous solution — dramatically reducing solve times after the first call.
"""

from dataclasses import dataclass
import time
import io
import sys

import casadi as ca
import numpy as np

from .dynamics import BicycleKinematics
from .constraints import (
    compute_ego_vertices_sym,
    msde_constraints,
    svm_constraints,
)


@dataclass
class SolveInfo:
    solve_time: float
    converged: bool


def _wrap_angle(angle: float) -> float:
    return (angle + np.pi) % (2 * np.pi) - np.pi


class MPCSolver:
    """NLP-based MPC solver with polygon-aware collision avoidance.

    Parameters
    ----------
    dynamics : BicycleKinematics
    Q, R, Sf : weight matrices (numpy)
    vehicle_cfg : dict with length, width, wheelbase, rear_overhang, etc.
    mpc_cfg : dict with dt, horizon, safety_margin, acc_limit, steer_rate_lim, method
    """

    def __init__(self, dynamics: BicycleKinematics, Q: np.ndarray, R: np.ndarray,
                 Sf: np.ndarray, vehicle_cfg: dict, mpc_cfg: dict):
        self.dynamics = dynamics
        self.Q = Q
        self.R = R
        self.Sf = Sf
        self.vehicle_cfg = vehicle_cfg
        self.mpc_cfg = mpc_cfg

        self.N = int(mpc_cfg.get("horizon", 20))
        self.dt = float(mpc_cfg.get("dt", 0.2))
        self.L = float(vehicle_cfg.get("wheelbase", 2.5))

        self.acc_limit = float(mpc_cfg.get("acc_limit", 1.0))
        self.steer_rate_lim = float(mpc_cfg.get("steer_rate_lim", 6.28))
        self.steer_ang_limit = float(vehicle_cfg.get("steer_ang_limit", 0.7))
        self.vel_limit = float(vehicle_cfg.get("vel_limit", 2.0))
        self.d_margin = float(mpc_cfg.get("safety_margin", 0.05))
        self.method = mpc_cfg.get("method", "msde").lower()

        # SVM hyperparams
        self.svm_eps = float(mpc_cfg.get("svm_eps", 1e-6))
        self.svm_alpha = float(mpc_cfg.get("svm_alpha", 1e-4))

        # Solver time budget
        self.max_cpu_time = float(
            mpc_cfg.get("max_cpu_time_msde", 30.0)
            if self.method == "msde"
            else mpc_cfg.get("max_cpu_time", 10.0)
        )

        # Warm-start storage
        self._warm_x = None  # (N+1, 5)
        self._warm_u = None  # (N, 2)

        # Cached NLP (built once per obstacle set)
        self._cached_opti = None
        self._cached_X = None
        self._cached_U = None
        self._cached_x0_param = None
        self._cached_xref_param = None
        self._cached_obstacles_key = None

    def reset_warm_start(self):
        self._warm_x = None
        self._warm_u = None
        self._cached_opti = None

    def _obstacles_key(self, obstacles: list) -> tuple:
        """Generate a hashable key for the obstacle set."""
        parts = []
        for obs in obstacles:
            obs = np.asarray(obs, dtype=float)
            parts.append(obs.tobytes())
        return tuple(parts)

    def _build_nlp(self, obstacles: list):
        """Build the parametric NLP.  Called once per obstacle configuration."""
        opti = ca.Opti()
        N = self.N
        nx, nu = 5, 2

        # ----- Decision variables -----
        X = opti.variable(nx, N + 1)
        U = opti.variable(nu, N)

        # ----- Parameters (set at each solve call) -----
        x0_param = opti.parameter(nx)
        xref_param = opti.parameter(nx)

        # ----- Initial condition -----
        opti.subject_to(X[:, 0] == x0_param)

        # ----- Dynamics constraints (Eq. 2, KBM) -----
        for k in range(N):
            pk_x = X[0, k]
            pk_y = X[1, k]
            vk = X[2, k]
            thetak = X[3, k]
            deltak = X[4, k]
            ak = U[0, k]
            dk = U[1, k]

            x_next = ca.vertcat(
                pk_x + vk * ca.cos(thetak) * self.dt,
                pk_y + vk * ca.sin(thetak) * self.dt,
                vk + ak * self.dt,
                thetak + (vk / self.L) * ca.tan(deltak) * self.dt,
                deltak + dk * self.dt,
            )
            opti.subject_to(X[:, k + 1] == x_next)

        # ----- Cost function (Eq. 4) -----
        cost = 0
        Q_dm = ca.DM(self.Q)
        R_dm = ca.DM(self.R)
        Sf_dm = ca.DM(self.Sf)

        for k in range(N):
            dx = X[:, k] - xref_param
            cost += ca.mtimes([dx.T, Q_dm, dx]) + ca.mtimes([U[:, k].T, R_dm, U[:, k]])

        dx_N = X[:, N] - xref_param
        cost += ca.mtimes([dx_N.T, Sf_dm, dx_N])

        # ----- Box constraints (Eq. 3) -----
        for k in range(N):
            opti.subject_to(opti.bounded(-self.acc_limit, U[0, k], self.acc_limit))
            opti.subject_to(opti.bounded(-self.steer_rate_lim, U[1, k], self.steer_rate_lim))

        for k in range(N + 1):
            opti.subject_to(opti.bounded(-self.vel_limit, X[2, k], self.vel_limit))
            opti.subject_to(opti.bounded(-self.steer_ang_limit, X[4, k], self.steer_ang_limit))

        # ----- Collision-avoidance constraints (Section IV) -----
        vehicle_cfg_with_margin = dict(self.vehicle_cfg)
        vehicle_cfg_with_margin["safety_margin"] = self.d_margin

        for k in range(1, N + 1):
            pk_x = X[0, k]
            pk_y = X[1, k]
            thetak = X[3, k]

            ego_verts = compute_ego_vertices_sym(pk_x, pk_y, thetak,
                                                 vehicle_cfg_with_margin)

            for obs in obstacles:
                obs_arr = np.asarray(obs, dtype=float)
                if obs_arr.ndim != 2 or obs_arr.shape[1] != 2:
                    continue

                if self.method == "svm":
                    reg = svm_constraints(opti, ego_verts, obs_arr,
                                          eps=self.svm_eps, alpha=self.svm_alpha)
                    cost += reg
                else:  # msde
                    msde_constraints(opti, ego_verts, obs_arr,
                                     d_margin=self.d_margin,
                                     px=pk_x, py=pk_y, theta=thetak,
                                     vehicle_cfg=vehicle_cfg_with_margin)

        # ----- Set objective -----
        opti.minimize(cost)

        # ----- Solver options (IPOPT, ref [25]) -----
        p_opts = {"expand": True}
        s_opts = {
            "max_iter": 5000,
            "max_cpu_time": self.max_cpu_time,
            "print_level": 0,
            "sb": "yes",
            "warm_start_init_point": "yes",
            "mu_strategy": "adaptive",
            "tol": 1e-4,
            "acceptable_tol": 1e-3,
            "acceptable_iter": 10,
            "linear_solver": "mumps",
        }
        opti.solver("ipopt", p_opts, s_opts)

        # Cache everything
        self._cached_opti = opti
        self._cached_X = X
        self._cached_U = U
        self._cached_x0_param = x0_param
        self._cached_xref_param = xref_param

    def _solve_nlp(self, x0: np.ndarray, goal: np.ndarray) -> tuple:
        """Solve the cached NLP with the given x0 and goal."""
        opti = self._cached_opti
        X = self._cached_X
        U = self._cached_U
        N = self.N
        nx, nu = 5, 2

        opti.set_value(self._cached_x0_param, x0)
        opti.set_value(self._cached_xref_param, goal)

        # Warm start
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

        # Solve — suppress CasADi/IPOPT stdout
        converged = True
        old_stdout = sys.stdout
        sys.stdout = io.StringIO()
        try:
            sol = opti.solve()
            x_opt = np.array(sol.value(X)).T  # (N+1, 5)
            u_opt = np.array(sol.value(U)).T  # (N, 2)
        except RuntimeError:
            converged = False
            x_opt = np.array(opti.debug.value(X)).T
            u_opt = np.array(opti.debug.value(U)).T
        finally:
            sys.stdout = old_stdout

        # Shift warm start by 1 step
        self._warm_x = np.zeros((N + 1, nx))
        self._warm_u = np.zeros((N, nu))
        if N > 1:
            self._warm_x[:N] = x_opt[1:]
            self._warm_x[N] = x_opt[N]
            self._warm_u[:N - 1] = u_opt[1:]
            self._warm_u[N - 1] = u_opt[N - 1]
        else:
            self._warm_x = x_opt.copy()
            self._warm_u = u_opt.copy()

        return u_opt, x_opt, converged

    def solve(self, x: np.ndarray, goal: np.ndarray, obstacles: list):
        """Return (u_opt, x_pred, info) for the simulator loop.

        Parameters
        ----------
        x : (5,) current state [px, py, v, theta, delta]
        goal : (5,) reference state
        obstacles : list of (n, 2) numpy arrays (convex polygon vertices)

        Returns
        -------
        u_opt : (N, 2) optimal control sequence
        x_pred : (N+1, 5) predicted state trajectory
        info : SolveInfo
        """
        # Build NLP if obstacles changed or first call
        obs_key = self._obstacles_key(obstacles)
        if self._cached_opti is None or self._cached_obstacles_key != obs_key:
            self._build_nlp(obstacles)
            self._cached_obstacles_key = obs_key

        t0 = time.time()
        u_opt, x_pred, converged = self._solve_nlp(x, goal)
        solve_time = time.time() - t0

        info = SolveInfo(solve_time=solve_time, converged=converged)
        return u_opt, x_pred, info
