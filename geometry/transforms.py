"""
2-D rigid-body helpers used throughout the simulation.
"""

import numpy as np


def rot2d(theta: float) -> np.ndarray:
    """Return a 2×2 rotation matrix for angle *theta* (rad)."""
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s],
                     [s,  c]])


def vehicle_corners(px: float, py: float, theta: float,
                    length: float, width: float,
                    wheelbase: float, rear_overhang: float) -> np.ndarray:
    """Compute the four corners of the vehicle rectangle in the world frame.

    The reference point (px, py) is at the **centre of the rear axle**.

    Returns
    -------
    corners : ndarray, shape (4, 2)
        Ordered: rear-left, rear-right, front-right, front-left.
    """
    # Half-width
    hw = width / 2.0

    # Longitudinal extents relative to the rear axle
    rear  = -rear_overhang
    front = length - rear_overhang       # = wheelbase + front_overhang

    # Corners in the body frame  (x-forward, y-left)
    body = np.array([
        [rear,   hw],   # rear-left
        [rear,  -hw],   # rear-right
        [front, -hw],   # front-right
        [front,  hw],   # front-left
    ])

    R = rot2d(theta)
    world = (R @ body.T).T + np.array([px, py])
    return world
