"""
MPPI controller for highway-env (highway-v0).

Uses the original mppi_step / runner logic unchanged.
Only the interface layer (observation parsing, action conversion,
obstacle extraction) is adapted to highway-env's API:

  Observation  : Kinematics, absolute=True, features=[x, y, vx, vy, heading]
  Action       : ContinuousAction → [throttle a, steering angle δ]  (NOT rate)

State vector used internally by MPPI:
  [px, py, v, θ, δ]   (5-state kinematic bicycle)

Control vector used internally by MPPI:
  [v̇, δ̇]   (acceleration, steering *rate*)

Conversion at the boundary:
  env obs  →  MPPI state :  v = sqrt(vx²+vy²),  θ = heading,  δ = 0 (unknown)
  MPPI u   →  env action :  a = u[0],  δ_new = clamp(δ + u[1]*dt, ±δ_max)
"""

import math
import numpy as np
import torch
import yaml
from pathlib import Path
from runner import calc_obstacle_trajectory, execute_step
from types import SimpleNamespace
import gymnasium as gym
import highway_env # noqa: F401  registers the envs
from goal_selector import CorridorGoalSelector
import imageio



# ════════════════════════════════════════════════════════════════════════
# ── highway-env interface layer ────────────────────────────────────────
# ════════════════════════════════════════════════════════════════════════

# highway-env vehicle geometry (default)
_HIGHWAY_LENGTH = 5.0   # metres, per highway-env Vehicle default
_HIGHWAY_WIDTH  = 2.0   # metres
_HIGHWAY_WHEELBASE    = 2.8
_HIGHWAY_REAR_OVERHANG = 1.0

with open('config.yaml', encoding='utf-8') as f:
        yaml_cfg = yaml.safe_load(f)

def make_cfg(yaml_cfg: dict, device="cpu") -> SimpleNamespace:
    """Build the MPPI config namespace from a loaded config.yaml dict."""
    cfg = SimpleNamespace()
    m   = yaml_cfg["mppi"]
    v   = yaml_cfg["vehicle"]
    e   = yaml_cfg["env"]
 
    # ── Sampling ─────────────────────────────────────────────────────
    cfg.K           = int(m["K"])
    cfg.N           = int(m["N"])
    cfg.dt          = 1.0 / float(e["policy_frequency"])
    cfg.temperature = float(m["temperature"])
    cfg.sigma       = list(m["sigma"])
    cfg.momentum    = float(m["momentum"])
 
    # ── Actuator bounds ──────────────────────────────────────────────
    cfg.acc_bounds        = tuple(m["acc_bounds"])
    cfg.steer_rate_bounds = tuple(m["steer_rate_bounds"])
 
    # ── State bounds ─────────────────────────────────────────────────
    cfg.vel_bounds       = tuple(m["vel_bounds"])
    cfg.steer_ang_bounds = tuple(m["steer_ang_bounds"])
 
    # ── Vehicle geometry ─────────────────────────────────────────────
    cfg.length        = float(v["length"])
    cfg.width         = float(v["width"])
    cfg.wheelbase     = float(v["wheelbase"])
    cfg.rear_overhang = float(v["rear_overhang"])
    cfg.safety_margin = float(m["safety_margin"])
 
    # ── Cost weights ─────────────────────────────────────────────────
    cfg.w_pos           = float(m["w_pos"])
    cfg.w_lat           = float(m["w_lat"])
    cfg.w_head          = float(m["w_head"])
    cfg.w_orient        = float(m["w_orient"])
    cfg.w_vel           = float(m["w_vel"])
    cfg.w_du            = float(m["w_du"])
    cfg.w_collision     = float(m["w_collision"])
    cfg.w_terminal_pos  = float(m["w_terminal_pos"])
    cfg.w_terminal_vel  = float(m["w_terminal_vel"])
    cfg.w_terminal_head = float(m["w_terminal_head"])
    cfg.w_theta_limit   = float(m["w_theta_limit"])
 
    cfg.map_bounds  = None   # set after env reset (needs lane count)
    cfg.num_elites  = int(m["num_elites"])
 
    return cfg


def parse_observation(obs: np.ndarray, cfg) -> np.ndarray:
    """Convert a highway-env Kinematics observation to MPPI 5-state vector.

    Observation row 0 is the ego vehicle (absolute coords when absolute=True):
        [presence, x, y, vx, vy, heading]
        index:   0   1  2   3   4   5

    Returns np.ndarray [px, py, v, θ, δ]:
        px, py  — position in metres (world frame)
        v       — speed  (m/s)
        θ       — heading (rad), +x is θ=0
        δ       — current steering angle (0 initially; updated via warm-start)
    """
    ego = obs[0]              # first row = ego
    px  = float(ego[1])
    py  = float(ego[2])
    vx  = float(ego[3])
    vy  = float(ego[4])
    v   = math.sqrt(vx**2 + vy**2)
    theta = float(ego[5])     # heading feature
    # δ is not observable from the env; carry it from the internal state.
    # Caller is responsible for passing the correct δ (see main loop below).
    return np.array([px, py, v, theta, 0.0], dtype=np.float32)


def extract_obstacles(obs: np.ndarray, ego_x: float, ego_y: float) -> list:
    """Convert surrounding vehicles in the Kinematics obs to obstacle dicts.

    Rows 1..V-1: [presence, x, y, vx, vy, heading]
    Returns list of dicts compatible with calc_obstacle_trajectory.
    """
    obstacles = []
    for row in obs[1:]:
        if row[0] < 0.5:      # presence flag == 0 → placeholder
            continue
        cx  = float(row[1])
        cy  = float(row[2])
        vx  = float(row[3])
        vy  = float(row[4])
        theta = float(row[5])
        obstacles.append({
            "initial_center": np.array([cx, cy]),
            "hw": _HIGHWAY_LENGTH / 2.0,
            "hh": _HIGHWAY_WIDTH  / 2.0,
            "theta": theta,
            "velocity": np.array([vx, vy]),
        })
    return obstacles


def mppi_to_env_action(mppi_u: torch.Tensor, current_delta: float, cfg) -> np.ndarray:
    """Translate MPPI control [v̇, δ̇] to highway-env ContinuousAction [a, δ].

    highway-env ContinuousAction expects:
        action[0] = throttle/braking   ∈ [-1, 1]  mapped to ±5 m/s²
        action[1] = steering angle     ∈ [-1, 1]  mapped to ±π/4 rad

    MPPI produces:
        u[0] = v̇  (acceleration m/s²)
        u[1] = δ̇  (steering rate rad/s)
    """
    acc    = float(mppi_u[0].cpu())
    d_dot  = float(mppi_u[1].cpu())

    # Integrate steering angle
    new_delta = current_delta + d_dot * cfg.dt
    new_delta = float(np.clip(new_delta, cfg.steer_ang_bounds[0],
                               cfg.steer_ang_bounds[1]))

    # Normalise to [-1, 1] for highway-env ContinuousAction
    acc_scale   = 5.0          # highway-env default acceleration_range = [-5, 5]
    steer_scale = math.pi / 4  # highway-env default steering_range = [-π/4, π/4]

    throttle_norm = float(np.clip(acc / acc_scale, -1.0, 1.0))
    steer_norm    = float(np.clip(new_delta / steer_scale, -1.0, 1.0))

    return np.array([throttle_norm, steer_norm], dtype=np.float32), new_delta


# ════════════════════════════════════════════════════════════════════════
# ── Main loop ──────────────────────────────────────────────────────────
# ════════════════════════════════════════════════════════════════════════

def main(config_path: str = "config.yaml"):

    device_str = "cuda" if torch.cuda.is_available() else "cpu"
    device     = torch.device(device_str)
    print(f"Using device: {device_str.upper()}")
    
 
    e_cfg = yaml_cfg["env"]
 
    # ── Create environment ───────────────────────────────────────────
    env_config = {
        "observation": {
            "type": "Kinematics",
            "vehicles_count": 10,
            "features": ["presence", "x", "y", "vx", "vy", "heading"],
            "absolute": True,       # world frame — MPPI needs absolute coords
            "normalize": False,     # raw metres / m/s
            "see_behind": True,
        },
        "action": {
            "type": "ContinuousAction",
            "acceleration_range": [-5.0, 5.0],
            "steering_range":     [-math.pi / 4, math.pi / 4],
            "longitudinal": True,
            "lateral":      True,
            "dynamical":    False,  # direct angle, not rate
        },
        "lanes_count":          int(e_cfg["lanes_count"]),
        "vehicles_count":       int(e_cfg["vehicles_count"]),
        "duration":             float(e_cfg["duration"]),
        "simulation_frequency": int(e_cfg["simulation_frequency"]),
        "policy_frequency":     int(e_cfg["policy_frequency"]),
        "collision_reward": -1.0,
        "high_speed_reward": 0.4,
        "right_lane_reward": 0.1,
        "reward_speed_range": [20, 30],
        "render_agent": True,
    }
    env = gym.make("highway-v0", config=env_config, render_mode="rgb_array")
 
    # ── Build MPPI config from yaml ──────────────────────────────────
    cfg = make_cfg(yaml_cfg, device_str)
 
    # Road y-bounds: highway-env lane width = 4 m, lane centres at 2, 6, 10, …
    lanes     = int(e_cfg["lanes_count"])
    road_ymin = -2.0
    road_ymax = (lanes - 1) * 4.0 + 2.0
    cfg.map_bounds = (
        torch.tensor([-1e6, road_ymin], device=device),
        torch.tensor([ 1e6, road_ymax], device=device),
    )
 
    # ── Corridor goal selector ───────────────────────────────────────
    selector = CorridorGoalSelector(yaml_cfg["route"])
 
    # ── Reset ────────────────────────────────────────────────────────
    seed = int(e_cfg.get("seed", 42))
    obs_raw, info = env.reset(seed=seed)
    print(f"Route: {len(yaml_cfg['route'])} segment(s). "
          f"Rolling out K={cfg.K} × N={cfg.N} on {device_str.upper()} …\n")
 
    ego_row       = obs_raw[0]
    v0            = math.sqrt(float(ego_row[3])**2 + float(ego_row[4])**2)
    current_delta = 0.0     # δ not observable from env; carry it internally
 
    U_nom        = torch.zeros(cfg.N, 2, dtype=torch.float32, device=device)
    total_reward = 0.0
    step         = 0
    max_steps    = int(e_cfg["duration"] * e_cfg["policy_frequency"])
    frames       = []  # for GIF saving
 
    while step < max_steps:
        # ── Parse ego state ──────────────────────────────────────────
        ego_row   = obs_raw[0]
        px        = float(ego_row[1])
        py        = float(ego_row[2])
        vx        = float(ego_row[3])
        vy        = float(ego_row[4])
        v_ego     = math.sqrt(vx**2 + vy**2)
        theta_ego = float(ego_row[5])
 
        mppi_state = torch.tensor(
            [px, py, v_ego, theta_ego, current_delta],
            dtype=torch.float32, device=device,
        )
 
        # ── Corridor goal from live road network ─────────────────────
        # env.unwrapped.road is the highway-env Road object with the full
        # lane graph; goal_selector queries it for the exact lane-centre
        # position `lookahead` metres ahead — no hardcoded y values.
        goal = selector.get_goal(px, py, env.unwrapped.road)
 
        if selector.segment_changed:
            print(f"\n  ▶  {selector.status(px, py)}\n")
 
        # ── Obstacle extraction ──────────────────────────────────────
        obstacles = extract_obstacles(obs_raw, px, py)
        obs_pos, obs_theta, obs_hw, obs_hh = calc_obstacle_trajectory(
            cfg, obstacles, device
        )
 
        # ── MPPI step ────────────────────────────────────────────────
        _, U_nom, mppi_action, _opt_xy, _ = execute_step(
            cfg, mppi_state, U_nom, goal,
            obs_pos, obs_theta, obs_hw, obs_hh,
        )
 
        # ── Convert MPPI [v̇, δ̇] → env [throttle_norm, steer_norm] ──
        env_action, current_delta = mppi_to_env_action(mppi_action, current_delta, cfg)
 
        # ── Step & render ────────────────────────────────────────────
        obs_raw, reward, terminated, truncated, info = env.step(env_action)
        frame = env.render()
        frames.append(frame)
        total_reward += reward
        step         += 1
 
        done = terminated or truncated
 
        if step % 10 == 0 or done:
            seg = selector.current_segment
            print(
                f"step {step:4d} | "
                f"x={px:7.1f} y={py:5.2f} v={v_ego:5.1f} m/s "
                f"θ={math.degrees(theta_ego):+5.1f}° | "
                f"acc={float(mppi_action[0]):+.2f} "
                f"δ̇={float(mppi_action[1]):+.4f} "
                f"δ={math.degrees(current_delta):+.1f}° | "
                f"[{seg['label']}] goal=({goal[0]:.1f},{goal[1]:.2f}) "
                f"tgt_v={seg['speed']} | "
                f"rew={reward:+.3f} crash={info.get('crashed', False)}"
            )
 
        if info.get("crashed", False):
            print("  *** COLLISION — resetting ***")
            obs_raw, info = env.reset()
            current_delta = 0.0
            U_nom         = torch.zeros(cfg.N, 2, dtype=torch.float32, device=device)
            selector.reset()
            continue
 
        if done:
            print(f"\nEpisode finished at step {step}. "
                  f"Total reward: {total_reward:.2f}")
            break
 
    env.close()
    print(f"\nDone. Total reward: {total_reward:.2f}  Steps: {step}")
    
    # Save frames as GIF
    imageio.mimsave('highway_mppi.gif', frames, fps=10)
    print("GIF saved as highway_mppi.gif")
 
 
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml",
                        help="Path to config.yaml (default: config.yaml)")
    args = parser.parse_args()
    main(config_path=args.config)