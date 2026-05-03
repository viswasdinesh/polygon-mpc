"""
Convex-polygon-aware collision avoidance constraints for MPC.

Implements two formulations from arXiv 2505.04935:

1. **SVM-based** (Section IV-A):
   Separating-hyperplane formulation with margin-maximisation regulariser.

2. **MSDE-based** (Section IV-B):
   Minimum Signed Distance to Edges.

Both convert disjunctive OR constraints into conjunctive AND constraints.

Implementation note:
  The bidirectional check (Eq. 25) requires:
    (a) ego vertices vs obstacle edges  — straightforward since obstacle
        edges are numeric (static).
    (b) obstacle vertices vs ego edges  — we transform the obstacle vertex
        into the ego's body frame (inverse rotation + translation) and then
        check against the body-frame rectangle edges, whose normals are
        axis-aligned constants.  This avoids symbolic normalisation entirely.
"""

import casadi as ca
import numpy as np


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def compute_ego_vertices_sym(px, py, theta, vehicle_cfg: dict) -> list:
    """Return the four ego-vehicle corners as CasADi 2-vectors.

    The reference point (px, py) is the centre of the rear axle.
    Order: rear-left, rear-right, front-right, front-left (CCW at theta=0).
    """
    length = vehicle_cfg["length"]
    width = vehicle_cfg["width"]
    rear_overhang = vehicle_cfg.get("rear_overhang", 0.8)
    safety = vehicle_cfg.get("safety_margin", 0.0)

    hw = width / 2.0 + safety
    rear = -rear_overhang - safety
    front = length - rear_overhang + safety

    c = ca.cos(theta)
    s = ca.sin(theta)

    def transform(bx, by):
        wx = px + c * bx - s * by
        wy = py + s * bx + c * by
        return ca.vertcat(wx, wy)

    return [
        transform(rear, hw),    # rear-left
        transform(rear, -hw),   # rear-right
        transform(front, -hw),  # front-right
        transform(front, hw),   # front-left
    ]


def _precompute_edge_normals(vertices: np.ndarray):
    """Precompute inward-pointing unit normals for each edge of a polygon.

    Returns list of (normal, point_on_edge) tuples.
    """
    n = len(vertices)
    interior = vertices.mean(axis=0)
    edges = []

    for i in range(n):
        v1 = vertices[i]
        v2 = vertices[(i + 1) % n]
        edge_dir = v2 - v1
        normal = np.array([-edge_dir[1], edge_dir[0]])
        nrm = np.linalg.norm(normal)
        if nrm < 1e-12:
            continue
        normal = normal / nrm
        if np.dot(normal, interior - v1) < 0:
            normal = -normal
        edges.append((normal, v1))

    return edges


# ---------------------------------------------------------------------------
# MSDE constraints  (Section IV-B, Eq. 25)
# ---------------------------------------------------------------------------

def msde_constraints(opti: ca.Opti,
                     ego_vertices: list,
                     obs_vertices: np.ndarray,
                     d_margin: float = 0.05,
                     px=None, py=None, theta=None,
                     vehicle_cfg: dict | None = None):
    """Add MSDE collision avoidance constraints to `opti`.

    Bidirectional check per Eq. 25:
      (a) ego vertices vs obstacle edges (numeric normals)
      (b) obstacle vertices vs ego edges (body-frame transform)

    Parameters px, py, theta, vehicle_cfg are needed for direction (b).
    If not provided, only direction (a) is checked.
    """
    obs_edges = _precompute_edge_normals(obs_vertices)

    # --- Direction (a): ego vertices vs obstacle edges ---
    for pj in ego_vertices:
        dists = []
        for normal, v1 in obs_edges:
            diff = pj - ca.DM(v1)
            d = normal[0] * diff[0] + normal[1] * diff[1]
            dists.append(d)
        if dists:
            d_j = dists[0]
            for d in dists[1:]:
                d_j = ca.fmin(d_j, d)
            opti.subject_to(d_j <= -d_margin)

    # --- Direction (b): obstacle vertices vs ego edges ---
    if px is not None and vehicle_cfg is not None:
        length = vehicle_cfg["length"]
        width = vehicle_cfg["width"]
        rear_overhang = vehicle_cfg.get("rear_overhang", 0.8)
        safety = vehicle_cfg.get("safety_margin", 0.0)

        hw = width / 2.0 + safety
        rear = -rear_overhang - safety
        front = length - rear_overhang + safety

        # Body-frame rectangle: x in [rear, front], y in [-hw, hw]
        # A point (bx, by) is inside if:
        #   bx >= rear  AND  bx <= front  AND  by >= -hw  AND  by <= hw
        # The MSDE for a point inside is:
        #   d = min(bx - rear, front - bx, by - (-hw), hw - by)
        # We want d <= -d_margin, i.e. the point is OUTSIDE.

        c_theta = ca.cos(theta)
        s_theta = ca.sin(theta)

        n_obs = len(obs_vertices)
        for i in range(n_obs):
            qx, qy = float(obs_vertices[i, 0]), float(obs_vertices[i, 1])
            # Transform obstacle vertex to ego body frame:
            #   [bx]   [cos  sin] [qx - px]
            #   [by] = [-sin cos] [qy - py]
            dx_w = qx - px
            dy_w = qy - py
            bx = c_theta * dx_w + s_theta * dy_w
            by = -s_theta * dx_w + c_theta * dy_w

            # Signed distances to each body-frame edge (positive = inside)
            d_rear  = bx - rear     # distance from rear edge
            d_front = front - bx    # distance from front edge
            d_right = by - (-hw)    # distance from right edge (y = -hw)
            d_left  = hw - by       # distance from left edge (y = +hw)

            d_j = ca.fmin(ca.fmin(d_rear, d_front), ca.fmin(d_right, d_left))
            opti.subject_to(d_j <= -d_margin)


# ---------------------------------------------------------------------------
# SVM constraints  (Section IV-A, Eq. 21)
# ---------------------------------------------------------------------------

def svm_constraints(opti: ca.Opti,
                    ego_vertices: list,
                    obs_vertices: np.ndarray,
                    eps: float = 1e-6,
                    alpha: float = 1e-4):
    """Add SVM separating-hyperplane constraints and return regulariser.

    Decision variables (a, b, c) are added to `opti`.
    Constraint: q_k(a*x_k + b*y_k + c) >= eps for all vertices.

    Returns
    -------
    reg : CasADi expression – alpha * (a^2 + b^2)
    """
    a = opti.variable()
    b = opti.variable()
    c_var = opti.variable()

    # Ego vertices: class label q = +1
    for pj in ego_vertices:
        opti.subject_to(a * pj[0] + b * pj[1] + c_var >= eps)

    # Obstacle vertices: class label q = -1
    for i in range(len(obs_vertices)):
        xq = float(obs_vertices[i, 0])
        yq = float(obs_vertices[i, 1])
        opti.subject_to(-(a * xq + b * yq + c_var) >= eps)

    opti.set_initial(a, 1.0)
    opti.set_initial(b, 0.0)
    opti.set_initial(c_var, 0.0)

    return alpha * (a ** 2 + b ** 2)


# ---------------------------------------------------------------------------
# Circle obstacle  (Section IV-C)
# ---------------------------------------------------------------------------

def circle_obstacle_constraints(opti: ca.Opti,
                                ego_vertices: list,
                                obs_centre: np.ndarray,
                                obs_radius: float,
                                d_margin: float = 0.05):
    """Collision avoidance for a circular obstacle.

    Enforces ||P_j - C_obs||^2 >= (r_obs + d_margin)^2 for each ego vertex.
    """
    cx, cy = float(obs_centre[0]), float(obs_centre[1])
    r_sq = (obs_radius + d_margin) ** 2

    for pj in ego_vertices:
        dx = pj[0] - cx
        dy = pj[1] - cy
        opti.subject_to(dx ** 2 + dy ** 2 >= r_sq)
