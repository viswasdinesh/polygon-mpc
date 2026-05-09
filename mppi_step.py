import torch
import numpy as np
import math

def _parse_goal(goal, device):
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

    theta_next = (theta_next + torch.pi) % (2 * torch.pi) - torch.pi

    return torch.stack([px_next, py_next, v_next, theta_next, delta_next], dim=-1)


def get_ego_vertices(cfg, states: torch.Tensor) -> torch.Tensor:
    """Compute the 4 corners of the ego rectangle in world frame.

    states: [K, 5]  →  (px, py, v, θ, δ)
    Returns: [K, 4, 2]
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

    bx = torch.tensor([rear, rear, front, front], device=states.device)
    by = torch.tensor([hw, -hw, -hw, hw], device=states.device)

    K = states.shape[0]
    verts = torch.zeros(K, 4, 2, device=states.device)
    for i in range(4):
        verts[:, i, 0] = px + bx[i] * cos_t - by[i] * sin_t
        verts[:, i, 1] = py + bx[i] * sin_t + by[i] * cos_t

    return verts


def _msde_direction_a(ego_verts, obs_pos, obs_theta, obs_hw, obs_hh, margin):
    dx = ego_verts[..., 0] - obs_pos[..., 0]
    dy = ego_verts[..., 1] - obs_pos[..., 1]

    cos_o = torch.cos(-obs_theta)
    sin_o = torch.sin(-obs_theta)
    local_x = dx * cos_o - dy * sin_o
    local_y = dx * sin_o + dy * cos_o

    dist_x = torch.abs(local_x) - obs_hw
    dist_y = torch.abs(local_y) - obs_hh

    signed_dist = torch.maximum(dist_x, dist_y)
    violation = torch.clamp(margin - signed_dist, min=0.0)
    return violation.sum(dim=(1, 2))


def _msde_direction_b(states, obs_verts_world, cfg, margin):
    px    = states[:, 0]
    py    = states[:, 1]
    theta = states[:, 3]

    cos_t = torch.cos(theta)
    sin_t = torch.sin(theta)

    safety = cfg.safety_margin
    hw = cfg.width / 2.0 + safety
    rear  = -cfg.rear_overhang - safety
    front = cfg.length - cfg.rear_overhang + safety

    K = states.shape[0]
    ov = obs_verts_world.unsqueeze(0)

    dx_w = ov[..., 0] - px.view(K, 1, 1)
    dy_w = ov[..., 1] - py.view(K, 1, 1)

    cos_e = cos_t.view(K, 1, 1)
    sin_e = sin_t.view(K, 1, 1)
    bx =  cos_e * dx_w + sin_e * dy_w
    by = -sin_e * dx_w + cos_e * dy_w

    d_rear  = bx - rear
    d_front = front - bx
    d_right = by - (-hw)
    d_left  = hw - by

    signed_inside = torch.minimum(
        torch.minimum(d_rear, d_front),
        torch.minimum(d_right, d_left)
    )

    violation = torch.clamp(signed_inside + margin, min=0.0)
    return violation.sum(dim=(1, 2))


def _compute_obs_verts_world(obs_pos, obs_theta, obs_hw, obs_hh):
    device = obs_pos.device
    O = obs_pos.shape[0]

    cx = obs_pos[:, 0]
    cy = obs_pos[:, 1]
    cos_o = torch.cos(obs_theta)
    sin_o = torch.sin(obs_theta)

    verts = torch.zeros(O, 4, 2, device=device)
    signs_x = torch.tensor([-1, 1, 1, -1], dtype=torch.float32, device=device)
    signs_y = torch.tensor([-1, -1, 1, 1], dtype=torch.float32, device=device)

    for i in range(4):
        bx = signs_x[i] * obs_hw
        by = signs_y[i] * obs_hh
        verts[:, i, 0] = cx + bx * cos_o - by * sin_o
        verts[:, i, 1] = cy + bx * sin_o + by * cos_o

    return verts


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
    K = cfg.K
    N = cfg.N
    lam = cfg.temperature
    sigma = torch.tensor(cfg.sigma, dtype=torch.float32, device=U_nom.device)
    device = U_nom.device

    goal_t = _parse_goal(goal, device)
    gx, gy, gv, g_theta = goal_t[0], goal_t[1], goal_t[2], goal_t[3]
    goal_vx = gv * torch.cos(g_theta)
    goal_vy = gv * torch.sin(g_theta)

    eps = torch.randn(K, N, 2, device=device) * sigma
    V = U_nom.unsqueeze(0) + eps

    acc_lo, acc_hi = cfg.acc_bounds
    sr_lo, sr_hi = cfg.steer_rate_bounds
    V[..., 0] = V[..., 0].clamp(acc_lo, acc_hi)
    V[..., 1] = V[..., 1].clamp(sr_lo, sr_hi)

    states = state.unsqueeze(0).expand(K, -1).clone()
    J = torch.zeros(K, device=device)
    all_states = torch.zeros(K, N, 5, device=device)

    w_pos_x = cfg.w_pos
    w_pos_y = getattr(cfg, 'w_lat', cfg.w_pos * 5.0)
    w_head  = cfg.w_head
    w_orient = getattr(cfg, 'w_orient', 0.0)
    w_vel   = cfg.w_vel
    w_du    = cfg.w_du
    w_col   = cfg.w_collision
    w_theta_limit = getattr(cfg, 'w_theta_limit', 0.0)

    has_obs = obs_pos is not None and obs_pos.shape[1] > 0

    for t in range(N):
        u_t = V[:, t, :]
        states = bicycle_step(cfg, states, u_t)

        states[..., 2] = states[..., 2].clamp(cfg.vel_bounds[0], cfg.vel_bounds[1])
        states[..., 4] = states[..., 4].clamp(cfg.steer_ang_bounds[0],
                                                cfg.steer_ang_bounds[1])

        all_states[:, t, :] = states

        goal_x_t = gx + goal_vx * ((t + 1) * cfg.dt)
        goal_y_t = gy + goal_vy * ((t + 1) * cfg.dt)
        dx = states[:, 0] - goal_x_t
        dy = states[:, 1] - goal_y_t
        J += w_pos_x * dx**2 + w_pos_y * dy**2

        lookahead = 10.0
        desired_theta = torch.atan2(goal_y_t - states[:, 1],
                                   (goal_x_t + lookahead) - states[:, 0])
        theta_err = states[:, 3] - desired_theta
        theta_err = (theta_err + torch.pi) % (2 * torch.pi) - torch.pi
        J += w_head * theta_err**2

        orient_err = states[:, 3] - g_theta
        orient_err = (orient_err + torch.pi) % (2 * torch.pi) - torch.pi
        J += w_orient * orient_err**2

        theta_limit = math.pi / 4.0
        theta_violation = torch.relu(torch.abs(states[:, 3]) - theta_limit)
        J += w_theta_limit * theta_violation**2

        dv = states[:, 2] - gv
        J += w_vel * dv**2

        if t > 0:
            du = V[:, t, :] - V[:, t - 1, :]
        else:
            du = u_t
        J += w_du * (du**2).sum(dim=-1)

        if has_obs:
            O = obs_pos.shape[1]

            ego_verts = get_ego_vertices(cfg, states).unsqueeze(1)
            o_pos   = obs_pos[t].view(1, O, 1, 2)
            o_theta = obs_theta[t].view(1, O, 1)
            o_hw    = obs_hw.view(1, O, 1)
            o_hh    = obs_hh.view(1, O, 1)

            cost_a = _msde_direction_a(ego_verts, o_pos, o_theta,
                                       o_hw, o_hh, cfg.safety_margin)

            obs_verts_w = _compute_obs_verts_world(
                obs_pos[t], obs_theta[t], obs_hw, obs_hh
            )
            cost_b = _msde_direction_b(states, obs_verts_w, cfg, cfg.safety_margin)

            J += w_col * (cost_a + cost_b)

        if hasattr(cfg, 'map_bounds') and cfg.map_bounds is not None:
            lb, ub = cfg.map_bounds
            oob = (
                torch.clamp(lb[0] - states[:, 0], min=0.0) +
                torch.clamp(states[:, 0] - ub[0], min=0.0) +
                torch.clamp(lb[1] - states[:, 1], min=0.0) +
                torch.clamp(states[:, 1] - ub[1], min=0.0)
            )
            J += 1e4 * oob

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

    end_states = states

    rho = J.min()
    w = torch.exp(-(J - rho) / lam)
    w = w / w.sum()

    U_new = (w.view(K, 1, 1) * V).sum(0)

    mu = cfg.momentum
    U_new = (1.0 - mu) * U_new + mu * U_nom

    U_new[..., 0] = U_new[..., 0].clamp(acc_lo, acc_hi)
    U_new[..., 1] = U_new[..., 1].clamp(sr_lo, sr_hi)

    rollouts = V
    return U_new, rollouts, end_states, all_states