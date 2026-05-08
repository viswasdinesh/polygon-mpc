"""
MPPI (Model Predictive Path Integral) solver — paper-faithful implementation.

Uses the same 5-state kinematic bicycle model and bidirectional MSDE
collision avoidance as the CasADi MPC in mpc/policy.py.

State:   x = [px, py, v, θ, δ]
Control: u = [v̇, δ̇]   (acceleration, steering rate)

Dynamics (Euler, matching mpc/dynamics.py):
    px_next  = px + v·cos(θ)·dt
    py_next  = py + v·sin(θ)·dt
    v_next   = v + v̇·dt
    θ_next   = θ + (v/L)·tan(δ)·dt
    δ_next   = δ + δ̇·dt

MSDE collision avoidance (matching mpc/constraints.py, Eq. 25):
    Direction (a): ego vertices → obstacle local frame
    Direction (b): obstacle vertices → ego body frame
"""

import math
import numpy as np
import torch


# ──────────────────────────────────────────────────────────────────────
# Goal parsing
# ──────────────────────────────────────────────────────────────────────

def _parse_goal(goal, device):
    """Accept dict {pos, vel} or array [gx, gy, gv, g_theta].

    Returns torch tensor [gx, gy, gv, g_theta] on *device*.
    """
    if isinstance(goal, dict):
        pos = goal["pos"]
        vel = goal.get("vel", np.zeros(2))
        gv = float(np.linalg.norm(vel))
        g_theta = float(np.arctan2(vel[1], vel[0])) if gv > 0.01 else 0.0
        return torch.tensor([pos[0], pos[1], gv, g_theta],
                            dtype=torch.float32, device=device)
    g = np.asarray(goal, dtype=np.float64)
    if len(g) < 4:
        g = np.concatenate([g, np.zeros(4 - len(g))])
    return torch.tensor(g[:4], dtype=torch.float32, device=device)


# ──────────────────────────────────────────────────────────────────────
# 5-state kinematic bicycle model (Euler)
# ──────────────────────────────────────────────────────────────────────

def bicycle_step(cfg, state: torch.Tensor, control: torch.Tensor) -> torch.Tensor:
    """Euler-integrate the kinematic bicycle model.

    state:   [..., 5]  →  (px, py, v, θ, δ)
    control: [..., 2]  →  (v̇, δ̇)
    Returns: [..., 5]  →  next state
    """
    dt = cfg.dt
    L = cfg.wheelbase

    px    = state[..., 0]
    py    = state[..., 1]
    v     = state[..., 2]
    theta = state[..., 3]
    delta = state[..., 4]
    v_dot     = control[..., 0]
    delta_dot = control[..., 1]

    px_next    = px + v * torch.cos(theta) * dt
    py_next    = py + v * torch.sin(theta) * dt
    v_next     = v + v_dot * dt
    theta_next = theta + (v / L) * torch.tan(delta) * dt
    delta_next = delta + delta_dot * dt

    # Wrap theta to [−π, π]
    theta_next = (theta_next + torch.pi) % (2 * torch.pi) - torch.pi

    return torch.stack([px_next, py_next, v_next, theta_next, delta_next],
                       dim=-1)


# ──────────────────────────────────────────────────────────────────────
# Ego-vehicle vertices (rear-axle reference, matching geometry/transforms.py)
# ──────────────────────────────────────────────────────────────────────

def get_ego_vertices(cfg, states: torch.Tensor) -> torch.Tensor:
    """Compute the 4 corners of the ego rectangle in world frame.

    Uses rear-axle reference matching the paper / geometry/transforms.py.

    states: [K, 5]  →  (px, py, v, θ, δ)
    Returns: [K, 4, 2]  →  4 vertices in (x, y)

    Order: rear-left, rear-right, front-right, front-left  (CCW at θ=0).
    """
    px    = states[..., 0]
    py    = states[..., 1]
    theta = states[..., 3]

    cos_t = torch.cos(theta)
    sin_t = torch.sin(theta)

    safety = cfg.safety_margin
    hw = cfg.width / 2.0 + safety
    rear  = -cfg.rear_overhang - safety
    front = cfg.length - cfg.rear_overhang + safety

    # Body-frame offsets: [rear-left, rear-right, front-right, front-left]
    bx = torch.tensor([rear, rear, front, front], device=states.device)
    by = torch.tensor([hw, -hw, -hw, hw], device=states.device)

    # Batched rotation + translation
    K = states.shape[0]
    verts = torch.zeros(K, 4, 2, device=states.device)
    for i in range(4):
        verts[:, i, 0] = px + bx[i] * cos_t - by[i] * sin_t
        verts[:, i, 1] = py + bx[i] * sin_t + by[i] * cos_t

    return verts


# ──────────────────────────────────────────────────────────────────────
# Bidirectional MSDE collision cost (matching mpc/constraints.py Eq. 25)
# ──────────────────────────────────────────────────────────────────────

def _msde_direction_a(ego_verts, obs_pos, obs_theta, obs_hw, obs_hh, margin):
    """Direction (a): ego vertices → obstacle local frame.

    ego_verts: [K, 1, 4, 2]
    obs_pos:   [1, O, 1, 2]
    obs_theta: [1, O, 1]
    obs_hw:    [1, O, 1]
    obs_hh:    [1, O, 1]

    Returns: [K]  collision cost per sample.
    """
    # Translate to obstacle centre
    dx = ego_verts[..., 0] - obs_pos[..., 0]  # [K, O, 4]
    dy = ego_verts[..., 1] - obs_pos[..., 1]  # [K, O, 4]

    # Rotate to obstacle local frame
    cos_o = torch.cos(-obs_theta)
    sin_o = torch.sin(-obs_theta)
    local_x = dx * cos_o - dy * sin_o
    local_y = dx * sin_o + dy * cos_o

    # MSDE: signed distance to each edge
    dist_x = torch.abs(local_x) - obs_hw
    dist_y = torch.abs(local_y) - obs_hh

    # max(dist_x, dist_y) > 0 → outside, ≤ 0 → inside
    signed_dist = torch.maximum(dist_x, dist_y)  # [K, O, 4]

    # Penalty for any vertex inside safety margin
    violation = torch.clamp(margin - signed_dist, min=0.0)  # [K, O, 4]
    return violation.sum(dim=(1, 2))  # [K]


def _msde_direction_b(states, obs_verts_world, cfg, margin):
    """Direction (b): obstacle vertices → ego body frame.

    Matches mpc/constraints.py direction (b) exactly:
    Transform obstacle vertex into ego body frame, check against
    body-frame bounding box [rear, front] × [−hw, hw].

    states:          [K, 5]
    obs_verts_world: [O, 4, 2]  obstacle corner coordinates in world frame

    Returns: [K]  collision cost per sample.
    """
    px    = states[:, 0]   # [K]
    py    = states[:, 1]
    theta = states[:, 3]

    cos_t = torch.cos(theta)
    sin_t = torch.sin(theta)

    safety = cfg.safety_margin
    hw = cfg.width / 2.0 + safety
    rear  = -cfg.rear_overhang - safety
    front = cfg.length - cfg.rear_overhang + safety

    O, nv = obs_verts_world.shape[0], obs_verts_world.shape[1]
    K = states.shape[0]

    # obs_verts_world: [O, 4, 2] → [1, O, 4, 2]
    ov = obs_verts_world.unsqueeze(0)  # [1, O, 4, 2]

    # Translate to ego origin: Δx, Δy
    dx_w = ov[..., 0] - px.view(K, 1, 1)  # [K, O, 4]
    dy_w = ov[..., 1] - py.view(K, 1, 1)  # [K, O, 4]

    # Rotate into ego body frame (inverse rotation by θ)
    cos_e = cos_t.view(K, 1, 1)
    sin_e = sin_t.view(K, 1, 1)
    bx =  cos_e * dx_w + sin_e * dy_w     # [K, O, 4]
    by = -sin_e * dx_w + cos_e * dy_w     # [K, O, 4]

    # MSDE in body frame: signed distances to 4 edges (positive = inside)
    d_rear  = bx - rear      # distance from rear edge
    d_front = front - bx     # distance from front edge
    d_right = by - (-hw)     # distance from right edge
    d_left  = hw - by        # distance from left edge

    # Min signed distance (negative = safely outside)
    signed_inside = torch.minimum(
        torch.minimum(d_rear, d_front),
        torch.minimum(d_right, d_left)
    )  # [K, O, 4]

    # Penalize if signed_inside > -margin (i.e. inside or too close)
    violation = torch.clamp(signed_inside + margin, min=0.0)  # [K, O, 4]
    return violation.sum(dim=(1, 2))  # [K]


def _compute_obs_verts_world(obs_pos_t, obs_theta_t, obs_hw, obs_hh):
    """Compute obstacle corner coordinates in world frame.

    obs_pos_t:   [O, 2]
    obs_theta_t: [O]
    obs_hw:      [O]
    obs_hh:      [O]

    Returns: [O, 4, 2]
    """
    O = obs_pos_t.shape[0]
    device = obs_pos_t.device

    cx = obs_pos_t[:, 0]
    cy = obs_pos_t[:, 1]
    cos_o = torch.cos(obs_theta_t)
    sin_o = torch.sin(obs_theta_t)

    verts = torch.zeros(O, 4, 2, device=device)

    # Body-frame corners: [−hw, −hh], [hw, −hh], [hw, hh], [−hw, hh]
    signs_x = torch.tensor([-1, 1, 1, -1], dtype=torch.float32, device=device)
    signs_y = torch.tensor([-1, -1, 1, 1], dtype=torch.float32, device=device)

    for i in range(4):
        bx = signs_x[i] * obs_hw
        by = signs_y[i] * obs_hh
        verts[:, i, 0] = cx + bx * cos_o - by * sin_o
        verts[:, i, 1] = cy + bx * sin_o + by * cos_o

    return verts


# ──────────────────────────────────────────────────────────────────────
# MPPI step (one optimisation iteration)
# ──────────────────────────────────────────────────────────────────────

def mppi_step(
    cfg,
    state: torch.Tensor,
    U_nom: torch.Tensor,
    goal,
    obs_pos: torch.Tensor,
    obs_theta: torch.Tensor,
    obs_hw: torch.Tensor,
    obs_hh: torch.Tensor,
    static_obs_edges=None,
) -> tuple:
    """Run one MPPI optimisation step.

    Args
    ----
    state:     [5]           current (px, py, v, θ, δ)
    U_nom:     [N, 2]        nominal control sequence [v̇, δ̇]
    goal:      array-like    [gx, gy, gv, g_theta]
    obs_pos:   [N, O, 2]     dynamic obstacle future centre positions
    obs_theta: [N, O]        dynamic obstacle future headings
    obs_hw:    [O]           obstacle half-lengths
    obs_hh:    [O]           obstacle half-widths
    static_obs_edges:        reserved for static walls (None for now)

    Returns
    -------
    U_new:      [N, 2]       updated nominal control sequence
    rollouts:   [K, N, 2]    all sampled control sequences
    end_states: [K, 5]       terminal states of all rollouts
    all_states: [K, N, 5]    full state trajectories for visualization
    """
    K = cfg.K
    N = cfg.N
    lam = cfg.temperature
    sigma = torch.tensor(cfg.sigma, dtype=torch.float32, device=U_nom.device)
    device = U_nom.device

    goal_t = _parse_goal(goal, device)
    gx, gy, gv, g_theta = goal_t[0], goal_t[1], goal_t[2], goal_t[3]
    goal_vx = gv * torch.cos(g_theta)
    goal_vy = gv * torch.sin(g_theta)

    # ── Sample perturbed controls ────────────────────────────────────
    eps = torch.randn(K, N, 2, device=device) * sigma
    V = U_nom.unsqueeze(0) + eps  # [K, N, 2]

    # Clamp to actuator bounds
    acc_lo, acc_hi = cfg.acc_bounds
    sr_lo, sr_hi = cfg.steer_rate_bounds
    V[..., 0] = V[..., 0].clamp(acc_lo, acc_hi)
    V[..., 1] = V[..., 1].clamp(sr_lo, sr_hi)

    # ── Parallel rollout ─────────────────────────────────────────────
    states = state.unsqueeze(0).expand(K, -1).clone()  # [K, 5]
    J = torch.zeros(K, device=device)
    all_states = torch.zeros(K, N, 5, device=device)

    # Cost weights
    w_pos_x = cfg.w_pos
    w_pos_y = getattr(cfg, 'w_lat', cfg.w_pos * 5.0)  # lateral much heavier
    w_head  = cfg.w_head
    w_orient = getattr(cfg, 'w_orient', 0.0)         # orientation matching
    w_vel   = cfg.w_vel
    w_du    = cfg.w_du
    w_col   = cfg.w_collision
    w_theta_limit = getattr(cfg, 'w_theta_limit', 0.0)

    # Previous control for Δu penalty
    u_prev = V[:, 0, :]  # will be updated each step

    has_obs = obs_pos is not None and obs_pos.shape[1] > 0

    for t in range(N):
        u_t = V[:, t, :]
        states = bicycle_step(cfg, states, u_t)  # [K, 5]

        # Enforce state bounds (velocity, steering angle)
        states[..., 2] = states[..., 2].clamp(cfg.vel_bounds[0], cfg.vel_bounds[1])
        states[..., 4] = states[..., 4].clamp(cfg.steer_ang_bounds[0],
                                                cfg.steer_ang_bounds[1])

        all_states[:, t, :] = states

        # ── Goal tracking cost ───────────────────────────────────────
        # State at step t is actually at time (t + 1)·dt after the current state.
        goal_x_t = gx + goal_vx * ((t + 1) * cfg.dt)
        goal_y_t = gy + goal_vy * ((t + 1) * cfg.dt)
        dx = states[:, 0] - goal_x_t
        dy = states[:, 1] - goal_y_t
        J += w_pos_x * dx**2 + w_pos_y * dy**2

        # Heading: align toward future goal point with lookahead
        # Use a lookahead (e.g. 10m) to keep desired_theta reasonable when alongside gap
        lookahead = 10.0
        desired_theta = torch.atan2(goal_y_t - states[:, 1],
                                   (goal_x_t + lookahead) - states[:, 0])
        theta_err = states[:, 3] - desired_theta
        theta_err = (theta_err + torch.pi) % (2 * torch.pi) - torch.pi
        J += w_head * theta_err**2

        # Orientation: match desired goal orientation (straighten out)
        orient_err = states[:, 3] - g_theta
        orient_err = (orient_err + torch.pi) % (2 * torch.pi) - torch.pi
        J += w_orient * orient_err**2

        # Soft yaw limit: keep θ inside ±45°
        theta_limit = math.pi / 4.0
        theta_violation = torch.relu(torch.abs(states[:, 3]) - theta_limit)
        J += w_theta_limit * theta_violation**2

        # Velocity tracking: match lane speed
        dv = states[:, 2] - gv
        J += w_vel * dv**2

        # ── Control smoothness (Δu penalty) ──────────────────────────
        if t > 0:
            du = V[:, t, :] - V[:, t - 1, :]
        else:
            du = u_t  # Δu from zero at first step
        J += w_du * (du**2).sum(dim=-1)

        # ── Bidirectional MSDE collision cost ─────────────────────────
        if has_obs:
            O = obs_pos.shape[1]

            # Direction (a): ego verts → obstacle local frame
            ego_verts = get_ego_vertices(cfg, states).unsqueeze(1)  # [K, 1, 4, 2]
            o_pos   = obs_pos[t].view(1, O, 1, 2)
            o_theta = obs_theta[t].view(1, O, 1)
            o_hw    = obs_hw.view(1, O, 1)
            o_hh    = obs_hh.view(1, O, 1)

            cost_a = _msde_direction_a(ego_verts, o_pos, o_theta,
                                       o_hw, o_hh, cfg.safety_margin)

            # Direction (b): obstacle verts → ego body frame
            obs_verts_w = _compute_obs_verts_world(
                obs_pos[t], obs_theta[t], obs_hw, obs_hh
            )  # [O, 4, 2]
            cost_b = _msde_direction_b(states, obs_verts_w, cfg,
                                       cfg.safety_margin)

            J += w_col * (cost_a + cost_b)

        # ── Map boundary cost ─────────────────────────────────────────
        # Soft road boundaries to prevent wall jumping
        road_min, road_max = -0.85, 2.55
        road_penalty = torch.relu(road_min - states[:, 1])**2 + torch.relu(states[:, 1] - road_max)**2
        J += 2000.0 * road_penalty  # very strong pull back to road

        if hasattr(cfg, 'map_bounds') and cfg.map_bounds is not None:
            lb, ub = cfg.map_bounds
            oob = (
                torch.clamp(lb - states[:, 0], min=0.0) +
                torch.clamp(states[:, 0] - ub, min=0.0) +
                torch.clamp(lb - states[:, 1], min=0.0) +
                torch.clamp(states[:, 1] - ub, min=0.0)
            )
            J += 1e4 * oob

    # ── Terminal cost (higher weight) ─────────────────────────────────
    gx_f = gx + goal_vx * (N * cfg.dt)
    gy_f = gy + goal_vy * (N * cfg.dt)
    dx_f = states[:, 0] - gx_f
    dy_f = states[:, 1] - gy_f
    dv_f = states[:, 2] - gv
    theta_err_f = states[:, 3] - g_theta
    theta_err_f = (theta_err_f + torch.pi) % (2 * torch.pi) - torch.pi
    J += cfg.w_terminal_pos * dx_f**2 + cfg.w_terminal_pos * 3.0 * dy_f**2
    J += cfg.w_terminal_vel * dv_f**2
    J += cfg.w_terminal_head * theta_err_f**2

    theta_limit = math.pi / 4.0
    theta_violation_f = torch.relu(torch.abs(states[:, 3]) - theta_limit)
    J += w_theta_limit * theta_violation_f**2

    end_states = states  # [K, 5]

    # ── MPPI weight computation ───────────────────────────────────────
    rho = J.min()
    w = torch.exp(-(J - rho) / lam)
    w = w / w.sum()

    # ── Weighted control update ───────────────────────────────────────
    U_new = (w.view(K, 1, 1) * V).sum(0)  # [N, 2]

    # Momentum (EMA blend)
    mu = cfg.momentum
    U_new = (1.0 - mu) * U_new + mu * U_nom

    # Re-clamp
    U_new[..., 0] = U_new[..., 0].clamp(acc_lo, acc_hi)
    U_new[..., 1] = U_new[..., 1].clamp(sr_lo, sr_hi)

    rollouts = V  # [K, N, 2]
    return U_new, rollouts, end_states, all_states
