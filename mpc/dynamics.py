import casadi as ca
import numpy as np


class BicycleKinematics:
    """
    State x = [px, py, v, theta, delta]
    Control u = [v_dot, delta_dot]
    """

    def __init__(self, dt: float, wheelbase: float):
        self.dt = dt
        self.L = wheelbase
        self._build()

    def _build(self):
        x = ca.SX.sym("x", 5)
        u = ca.SX.sym("u", 2)

        px    = x[0]
        py    = x[1]
        v     = x[2]
        theta = x[3]
        delta = x[4]
        v_dot     = u[0]
        delta_dot = u[1]

        x_next = ca.vertcat(
            px + v * ca.cos(theta) * self.dt,
            py + v * ca.sin(theta) * self.dt,
            v + v_dot * self.dt,
            theta + (v / self.L) * ca.tan(delta) * self.dt,
            delta + delta_dot * self.dt
        )

        self._f = ca.Function("f", [x, u], [x_next])

    def __call__(self, state, control):
        out = self._f(state, control)
        if isinstance(state, np.ndarray):
            return np.array(out).squeeze()
        return out

    def rollout(self, x0, controls):
        controls = np.atleast_2d(controls)
        if controls.shape[1] != 2:
            controls = controls.T

        N = controls.shape[0]
        trajectory = np.zeros((N + 1, 5))
        trajectory[0] = x0

        x = x0
        for k in range(N):
            x = self(x, controls[k])
            trajectory[k + 1] = x

        return trajectory
