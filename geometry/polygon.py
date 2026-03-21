"""
Polygon & circle geometry primitives for plotting and collision checks.
"""

import numpy as np


def closed_polygon(corners: np.ndarray) -> np.ndarray:
    """Return *corners* with the first point appended so matplotlib draws a
    closed shape.  Input shape (N, 2) → output shape (N+1, 2)."""
    return np.vstack([corners, corners[0:1]])


def rect_polygon(cx: float, cy: float, theta: float,
                 half_length: float, half_width: float) -> np.ndarray:
    """Axis-aligned rectangle (before rotation) centred at (cx, cy).

    Returns closed polygon (5, 2).
    """
    c, s = np.cos(theta), np.sin(theta)
    R = np.array([[c, -s], [s, c]])
    body = np.array([
        [-half_length, -half_width],
        [ half_length, -half_width],
        [ half_length,  half_width],
        [-half_length,  half_width],
    ])
    world = (R @ body.T).T + np.array([cx, cy])
    return closed_polygon(world)


def circle_points(cx: float, cy: float, r: float, n: int = 64) -> np.ndarray:
    """Return (n+1, 2) array tracing a circle for plotting."""
    angles = np.linspace(0, 2 * np.pi, n + 1)
    return np.column_stack([cx + r * np.cos(angles),
                            cy + r * np.sin(angles)])
