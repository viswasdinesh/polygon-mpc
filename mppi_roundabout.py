"""
mppi_roundabout.py
==================
MPPI controller for highway-env's roundabout-v0.

Reuses runner.py / mppi_step.py completely unchanged.
Only the environment interface and goal selection differ from the highway version.

Key differences vs mppi_highway_lane_change.py
----------------------------------------------
1.  Environment: roundabout-v0 instead of highway-v0.
2.  Goal selector: RoundaboutGoalSelector (goal_selector_roundabout.py) instead
    of CorridorGoalSelector — needed because the road network uses named arc
    edges (CircularLane) instead of parallel straight lanes.
3.  Config: config_roundabout.yaml — separate tuning (lower speed, tighter
    safety margin, higher lateral weight, lower policy frequency).
4.  map_bounds: disabled (None) — the roundabout is circular; a rectangular
    y-bound makes no sense and would wrongly penalise half the ring.
5.  policy_frequency: 5 Hz (dt = 0.2 s) instead of 10 Hz — the roundabout
    geometry is tight; fewer but more considered decisions work better.

Usage
-----
    python mppi_roundabout.py
    python mppi_roundabout.py --config config_roundabout.yaml

Output
------
    highway_mppi_roundabout.gif   — animated GIF of the full episode
"""

import math
import numpy as np
import torch
import yaml
import imageio
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import highway_env  # noqa: F401  — registers all envs including roundabout-v0

from runner import calc_obstacle_trajectory, execute_step
from goal_selector_roundabout import RoundaboutGoalSelector
import roundabout_wrapper  # noqa: F401  — patches RoundaboutEnv at import time


# ══════════════════════════════════════════════════════════════════════
# ── Constants (roundabout-v0 vehicle geometry matches highway-env) ────
# ══════════════════════════════════════════════════════════════════════

_VEH_LENGTH       = 5.0   # m
_VEH_WIDTH        = 2.0   # m
_VEH_WHEELBASE    = 2.8   # m
_VEH_REAR_OVERHANG = 1.0  # m


# ══════════════════════════════════════════════════════════════════════
# ── Config builder ────────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════

def make_cfg(yaml_cfg: dict) -> SimpleNamespace:
    """Build the MPPI SimpleNamespace config from config_roundabout.yaml."""
    cfg = SimpleNamespace()
    m   = yaml_cfg["mppi"]
    v   = yaml_cfg["vehicle"]
    e   = yaml_cfg["env"]

    cfg.K           = int(m["K"])
    cfg.N           = int(m["N"])
    cfg.dt          = 1.0 / float(e["policy_frequency"])
    cfg.temperature = float(m["temperature"])
    cfg.sigma       = list(m["sigma"])
    cfg.momentum    = float(m["momentum"])

    cfg.acc_bounds        = tuple(m["acc_bounds"])
    cfg.steer_rate_bounds = tuple(m["steer_rate_bounds"])
    cfg.vel_bounds        = tuple(m["vel_bounds"])
    cfg.steer_ang_bounds  = tuple(m["steer_ang_bounds"])

    cfg.length        = float(v["length"])
    cfg.width         = float(v["width"])
    cfg.wheelbase     = float(v["wheelbase"])
    cfg.rear_overhang = float(v["rear_overhang"])
    cfg.safety_margin = float(m["safety_margin"])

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

    # map_bounds disabled for the roundabout — the circular road has no
    # meaningful rectangular y-boundary.  Obstacle avoidance and lane-
    # centre costs handle road-keeping instead.
    cfg.map_bounds = None
    cfg.num_elites = int(m["num_elites"])

    return cfg


# ══════════════════════════════════════════════════════════════════════
# ── Observation / action conversion ───────────────────────────────────
# ══════════════════════════════════════════════════════════════════════

def extract_obstacles(obs: np.ndarray) -> list:
    """Parse surrounding vehicles from a Kinematics observation.

    Row 0 = ego (skip).  Rows 1..V-1: [presence, x, y, vx, vy, heading].
    Returns a list of obstacle dicts for calc_obstacle_trajectory.
    """
    obstacles = []
    for row in obs[1:]:
        if row[0] < 0.5:   # presence flag
            continue
        obstacles.append({
            "initial_center": np.array([float(row[1]), float(row[2])]),
            "hw": _VEH_LENGTH / 2.0,
            "hh": _VEH_WIDTH  / 2.0,
            "theta": float(row[5]),
            "velocity": np.array([float(row[3]), float(row[4])]),
        })
    return obstacles


def mppi_to_env_action(mppi_u: torch.Tensor,
                        current_delta: float,
                        cfg: SimpleNamespace):
    """Convert MPPI control [v̇, δ̇] → roundabout-v0 ContinuousAction [a_norm, δ_norm].

    roundabout-v0 uses the same ContinuousAction spec as highway-v0:
      action[0] = throttle  ∈ [-1, 1]  →  acceleration_range = [-5, 5] m/s²
      action[1] = steering  ∈ [-1, 1]  →  steering_range     = [-π/4, π/4] rad

    MPPI outputs [v̇ m/s², δ̇ rad/s].  We integrate δ̇ to get δ, then normalise.
    """
    acc   = float(mppi_u[0].cpu())
    d_dot = float(mppi_u[1].cpu())

    new_delta = current_delta + d_dot * cfg.dt
    new_delta = float(np.clip(new_delta,
                               cfg.steer_ang_bounds[0],
                               cfg.steer_ang_bounds[1]))

    acc_scale   = 5.0
    steer_scale = math.pi / 4.0

    throttle_norm = float(np.clip(acc / acc_scale, -1.0, 1.0))
    steer_norm    = float(np.clip(new_delta / steer_scale, -1.0, 1.0))

    return np.array([throttle_norm, steer_norm], dtype=np.float32), new_delta


# ══════════════════════════════════════════════════════════════════════
# ── Main ──────────────────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════

def main(config_path: str = "config_roundabout.yaml"):
    cfg_path = Path(config_path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config not found: {cfg_path.resolve()}")

    with open(cfg_path, encoding="utf-8") as f:
        yaml_cfg = yaml.safe_load(f)

    device_str = "cuda" if torch.cuda.is_available() else "cpu"
    device     = torch.device(device_str)
    print(f"Using device: {device_str.upper()}")
    print(f"Loaded config: {cfg_path.resolve()}\n")

    e_cfg = yaml_cfg["env"]

    # ── Create roundabout-v0 environment ─────────────────────────────
    # Key differences from highway-v0:
    #   • roundabout-v0 default policy_frequency is 1 Hz; we override to 5 Hz.
    #   • features_range must cover the full roundabout (radius ~20 m + access ~170 m).
    #   • normalize=False so MPPI gets raw metres.
    env_config = {
        "observation": {
            "type": "Kinematics",
            "vehicles_count": 10,
            "features": ["presence", "x", "y", "vx", "vy", "heading"],
            "absolute": True,       # world frame
            "normalize": False,     # raw metres / m/s
            "see_behind": True,
            "features_range": {
                "x":   [-200, 200],
                "y":   [-200, 200],
                "vx":  [-20,  20],
                "vy":  [-20,  20],
            },
        },
        "action": {
            "type": "ContinuousAction",
            "acceleration_range": [-5.0, 5.0],
            "steering_range":     [-math.pi / 4, math.pi / 4],
            "longitudinal": True,
            "lateral":      True,
            "dynamical":    False,
        },
        "duration":             float(e_cfg["duration"]),
        "simulation_frequency": int(e_cfg["simulation_frequency"]),
        "policy_frequency":     int(e_cfg["policy_frequency"]),
        # Roundabout-specific reward shaping (not critical for MPPI but keeps
        # the info dict consistent):
        "collision_reward":   -1.0,
        "high_speed_reward":   0.2,
        "lane_change_reward": -0.05,
        "normalize_reward":    True,
        "render_agent":        True,
        "show_trajectories":   False,
        "screen_width":  600,
        "screen_height": 600,
        "centering_position": [0.5, 0.5],
        "scaling": 5.5,
    }

    env = gym.make("roundabout-v0", config=env_config, render_mode="rgb_array")

    # ── Build MPPI config ─────────────────────────────────────────────
    cfg = make_cfg(yaml_cfg)

    # ── Goal selector ─────────────────────────────────────────────────
    selector = RoundaboutGoalSelector(yaml_cfg["route"])

    # ── Reset ─────────────────────────────────────────────────────────
    seed = int(e_cfg.get("seed", 0))
    obs_raw, info = env.reset(seed=seed)

    print(f"Route: {len(yaml_cfg['route'])} segment(s). "
          f"K={cfg.K} × N={cfg.N} @ dt={cfg.dt:.2f}s on {device_str.upper()} …\n")

    ego_row       = obs_raw[0]
    current_delta = 0.0   # δ not in observation; carried internally

    U_nom        = torch.zeros(cfg.N, 2, dtype=torch.float32, device=device)
    total_reward = 0.0
    step         = 0
    max_steps    = int(e_cfg["duration"] * e_cfg["policy_frequency"])
    frames       = []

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

        # ── Corridor goal from roundabout road network ───────────────
        # env.unwrapped.road exposes the live RoadNetwork with all
        # CircularLane and StraightLane objects.
        goal = selector.get_goal(px, py, env.unwrapped.road, env.unwrapped.vehicle.lane_index)

        if selector.pop_segment_changed():
            print(f"\n  ▶  {selector.status(px, py, env.unwrapped.road)}\n")

        # ── Obstacle extraction ──────────────────────────────────────
        obstacles = extract_obstacles(obs_raw)
        obs_pos, obs_theta, obs_hw, obs_hh = calc_obstacle_trajectory(
            cfg, obstacles, device
        )

        # ── MPPI step ────────────────────────────────────────────────
        _, U_nom, mppi_action, _opt_xy, _ = execute_step(
            cfg, mppi_state, U_nom, goal,
            obs_pos, obs_theta, obs_hw, obs_hh,
        )

        # ── Convert to env action ────────────────────────────────────
        env_action, current_delta = mppi_to_env_action(mppi_action, current_delta, cfg)

        # ── Step & capture frame ─────────────────────────────────────
        obs_raw, reward, terminated, truncated, info = env.step(env_action)
        frame = env.render()
        if frame is not None:
            frames.append(frame)
        total_reward += reward
        step         += 1

        done = terminated or truncated

        if step % 5 == 0 or done:
            seg = selector.current_segment
            print(
                f"step {step:4d} | "
                f"pos=({px:6.1f},{py:6.1f}) v={v_ego:4.1f} m/s "
                f"θ={math.degrees(theta_ego):+6.1f}° | "
                f"acc={float(mppi_action[0]):+.2f} "
                f"δ̇={float(mppi_action[1]):+.3f} "
                f"δ={math.degrees(current_delta):+.1f}° | "
                f"[{seg['label']}] "
                f"goal=({goal[0]:.1f},{goal[1]:.1f}) | "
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
            print(f"\nEpisode done at step {step}. Total reward: {total_reward:.2f}")
            break

    env.close()

    # ── Save GIF ──────────────────────────────────────────────────────
    if frames:
        gif_path = "highway_mppi_roundabout.gif"
        imageio.mimsave(gif_path, frames, fps=int(e_cfg["policy_frequency"]))
        print(f"GIF saved → {gif_path}  ({len(frames)} frames)")

    print(f"\nDone. Total reward: {total_reward:.2f}  Steps: {step}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config_roundabout.yaml",
                        help="Path to config yaml (default: config_roundabout.yaml)")
    args = parser.parse_args()
    main(config_path=args.config)