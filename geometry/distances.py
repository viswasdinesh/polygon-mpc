"""
Collision-detection helpers.

* SAT (Separating Axis Theorem) for convex polygon vs convex polygon.
* Circle vs convex polygon.
* Circumscribing-radius calculation.
"""

import numpy as np


# ---------------------------------------------------------------------------
# Circumscribing circle
# ---------------------------------------------------------------------------

def circumscribing_radius(length: float, width: float) -> float:
    """Half-diagonal of a rectangle — radius of the smallest enclosing circle
    centred at the rectangle's geometric centre."""
    return 0.5 * np.hypot(length, width)


# ---------------------------------------------------------------------------
# SAT – Separating Axis Theorem for two convex polygons
# ---------------------------------------------------------------------------

def _project(vertices: np.ndarray, axis: np.ndarray):
    """Project all vertices onto *axis* and return (min, max)."""
    dots = vertices @ axis
    return dots.min(), dots.max()


def _get_axes(vertices: np.ndarray) -> list[np.ndarray]:
    """Edge normals (potential separating axes) for a convex polygon.
    *vertices* must be an (N, 2) array (open polygon, no repeated last point).
    """
    axes = []
    n = len(vertices)
    for i in range(n):
        edge = vertices[(i + 1) % n] - vertices[i]
        normal = np.array([-edge[1], edge[0]])
        norm = np.linalg.norm(normal)
        if norm > 1e-12:
            axes.append(normal / norm)
    return axes


def polygon_intersects_polygon(poly_a: np.ndarray,
                               poly_b: np.ndarray) -> bool:
    """Return True if two **convex** polygons overlap (SAT).

    Each polygon is an (N, 2) array of vertices in order (open — do NOT
    repeat the first vertex).
    """
    for axes_source in (poly_a, poly_b):
        for axis in _get_axes(axes_source):
            min_a, max_a = _project(poly_a, axis)
            min_b, max_b = _project(poly_b, axis)
            if max_a < min_b or max_b < min_a:
                return False          # found a separating axis
    return True


# ---------------------------------------------------------------------------
# Circle vs convex polygon
# ---------------------------------------------------------------------------

def _point_segment_dist_sq(p: np.ndarray,
                           a: np.ndarray,
                           b: np.ndarray) -> float:
    """Squared distance from point *p* to line segment *a*–*b*."""
    ab = b - a
    t = np.dot(p - a, ab) / (np.dot(ab, ab) + 1e-30)
    t = np.clip(t, 0.0, 1.0)
    closest = a + t * ab
    diff = p - closest
    return float(np.dot(diff, diff))


def circle_collides_polygon(centre: np.ndarray, radius: float,
                            vertices: np.ndarray) -> bool:
    """Return True if a circle overlaps a convex polygon.

    *vertices* — (N, 2) open polygon.
    """
    n = len(vertices)
    for i in range(n):
        d2 = _point_segment_dist_sq(centre, vertices[i],
                                    vertices[(i + 1) % n])
        if d2 < radius * radius:
            return True

    # Also check if circle centre is inside the polygon (Winding / cross-product)
    inside = True
    for i in range(n):
        edge = vertices[(i + 1) % n] - vertices[i]
        to_p = centre - vertices[i]
        if np.cross(edge, to_p) < 0:
            inside = False
            break
    return inside
