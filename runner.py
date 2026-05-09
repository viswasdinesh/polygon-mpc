import torch
import numpy as np
from mppi_step import _parse_goal, mppi_step, bicycle_step

def calc_obstacle_trajectory(cfg, obstacles: list, device: torch.device):
    """Constant-velocity extrapolation of dynamic obstacles over horizon."""
    N = cfg.N
    dt = cfg.dt

    if not obstacles:
        return (torch.zeros(N, 0, 2, device=device),
                torch.zeros(N, 0, device=device),
                torch.zeros(0, device=device),
                torch.zeros(0, device=device))

    cx_list, cy_list = [], []
    for o in obstacles:
        if 'initial_center' in o:
            cx_list.append(float(o['initial_center'][0]))
            cy_list.append(float(o['initial_center'][1]))
        else:
            cx_list.append(float(o.get('cx', 0)))
            cy_list.append(float(o.get('cy', 0)))

    cx = torch.tensor(cx_list, dtype=torch.float32, device=device)
    cy = torch.tensor(cy_list, dtype=torch.float32, device=device)
    hw = torch.tensor([o['hw'] for o in obstacles], dtype=torch.float32, device=device)
    hh = torch.tensor([o['hh'] for o in obstacles], dtype=torch.float32, device=device)
    ang = torch.tensor([o.get('theta', 0.0) for o in obstacles],
                       dtype=torch.float32, device=device)

    vx_list, vy_list = [], []
    for o in obstacles:
        if 'velocity' in o:
            v = np.asarray(o['velocity'], dtype=float)
            vx_list.append(float(v[0]))
            vy_list.append(float(v[1]))
        elif 'speed' in o and 'angle' in o:
            vx_list.append(float(o['speed'] * np.cos(o['angle'])))
            vy_list.append(float(o['speed'] * np.sin(o['angle'])))
        else:
            vx_list.append(0.0)
            vy_list.append(0.0)

    vx = torch.tensor(vx_list, dtype=torch.float32, device=device)
    vy = torch.tensor(vy_list, dtype=torch.float32, device=device)

    ts = torch.arange(1, N + 1, dtype=torch.float32, device=device) * dt
    px = cx.unsqueeze(0) + ts.unsqueeze(1) * vx.unsqueeze(0)
    py = cy.unsqueeze(0) + ts.unsqueeze(1) * vy.unsqueeze(0)

    pos = torch.stack([px, py], dim=-1)
    theta = ang.unsqueeze(0).expand(N, -1)

    return pos, theta, hw, hh


def execute_step(cfg, state, U_nom, goal, obs_pos, obs_theta, obs_hw, obs_hh):
    """Run one MPPI iteration and apply the first control."""
    device = U_nom.device
    N = cfg.N

    U_new, rollouts, end_states, all_states = mppi_step(
        cfg, state, U_nom, goal, obs_pos, obs_theta, obs_hw, obs_hh
    )

    action = U_new[0]
    new_state = bicycle_step(cfg, state.unsqueeze(0), action.unsqueeze(0)).squeeze(0)

    new_state[2] = new_state[2].clamp(cfg.vel_bounds[0], cfg.vel_bounds[1])
    new_state[4] = new_state[4].clamp(cfg.steer_ang_bounds[0], cfg.steer_ang_bounds[1])

    new_U_nom = torch.cat([U_new[1:], U_new[-1:]], dim=0)

    xy_list = [new_state[:2].unsqueeze(0)]
    s = new_state.clone()
    for t in range(N):
        s = bicycle_step(cfg, s.unsqueeze(0), U_new[t].unsqueeze(0)).squeeze(0)
        s[2] = s[2].clamp(cfg.vel_bounds[0], cfg.vel_bounds[1])
        s[4] = s[4].clamp(cfg.steer_ang_bounds[0], cfg.steer_ang_bounds[1])
        xy_list.append(s[:2].unsqueeze(0))
    opt_xy = torch.cat(xy_list, dim=0)

    goal_t = _parse_goal(goal, device)
    gx, gy, gv, g_theta = goal_t[0], goal_t[1], goal_t[2], goal_t[3]
    goal_vx = gv * torch.cos(g_theta)
    goal_vy = gv * torch.sin(g_theta)
    gx_f = gx + goal_vx * (N * cfg.dt)
    gy_f = gy + goal_vy * (N * cfg.dt)
    dist_sq = (end_states[:, 0] - gx_f)**2 + (end_states[:, 1] - gy_f)**2
    E = min(cfg.num_elites, dist_sq.shape[0])
    top_idx = dist_sq.topk(E, largest=False).indices
    elite_states = all_states[top_idx, :, :2]

    opt_xy_np = opt_xy.cpu().numpy()
    cand_np_list = [elite_states[i].cpu().numpy() for i in range(E)]

    return new_state, new_U_nom, action, opt_xy_np, cand_np_list