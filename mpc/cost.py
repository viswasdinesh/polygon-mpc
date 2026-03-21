"""
Quadratic cost helpers for the MPC formulation.

Stage cost:     L  = (x - x_ref)ᵀ Q (x - x_ref) + uᵀ R u
Terminal cost:   Φ = (x - x_ref)ᵀ Sf (x - x_ref)

Weights are loaded from config.yaml.
"""

import casadi as ca
import numpy as np


# -----------------------------------------------------------------------
# Weight loading
# -----------------------------------------------------------------------

def load_weights(config: dict):
    """Return (Q, R, Sf) as diagonal numpy arrays from the config dict.

    Parameters
    ----------
    config : dict
        Parsed YAML config (top-level keys: cost, vehicle, mpc, …).

    Returns
    -------
    Q  : (5,5)  stage state weight
    R  : (2,2)  stage input weight
    Sf : (5,5)  terminal state weight
    """
    c = config["cost"]

    q = c["Q"]
    Q = np.diag([q["x"], q["y"], q["v"], q["theta"], q["delta"]])

    r = c["R"]
    R = np.diag([r["a"], r["delta_dot"]])

    sf = c["Q_terminal"]
    Sf = np.diag([sf["x"], sf["y"], sf["v"], sf["theta"], sf["delta"]])

    return Q, R, Sf


# -----------------------------------------------------------------------
# Symbolic cost builders (CasADi)
# -----------------------------------------------------------------------

def stage_cost(x: ca.SX, u: ca.SX, x_ref: ca.SX,
               Q: np.ndarray, R: np.ndarray) -> ca.SX:
    """Quadratic stage cost (scalar CasADi expression)."""
    dx = x - x_ref
    return ca.mtimes([dx.T, Q, dx]) + ca.mtimes([u.T, R, u])


def terminal_cost(x: ca.SX, x_ref: ca.SX,
                  Sf: np.ndarray) -> ca.SX:
    """Quadratic terminal cost (scalar CasADi expression)."""
    dx = x - x_ref
    return ca.mtimes([dx.T, Sf, dx])
