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

Install:
    pip install highway-env gymnasium torch numpy

Run:
    python mppi_highway.py
"""

import math
import numpy as np
import torch
from runner import calc_obstacle_trajectory, execute_step
from types import SimpleNamespace
import gymnasium as gym
import highway_env # noqa: F401  registers the envs



# ════════════════════════════════════════════════════════════════════════
# ── highway-env interface layer ────────────────────────────────────────
# ════════════════════════════════════════════════════════════════════════

# highway-env vehicle geometry (default)
_HIGHWAY_LENGTH = 5.0   # metres, per highway-env Vehicle default
_HIGHWAY_WIDTH  = 2.0   # metres
_HIGHWAY_WHEELBASE    = 2.8
_HIGHWAY_REAR_OVERHANG = 1.0


def make_cfg(device="cpu") -> SimpleNamespace:
    """Build the MPPI config namespace tuned for highway-v0."""
    cfg = SimpleNamespace()

    # ── Sampling ─────────────────────────────────────────────────────
    cfg.K           = 1000          # rollout samples (reduce if slow on CPU)
    cfg.N           = 20            # horizon steps  (N * dt = 2 s look-ahead)
    cfg.dt          = 0.1           # time-step [s]  (matches policy_frequency=10)
    cfg.temperature = 10.0
    cfg.sigma       = [2.0, 0.15]   # noise std [accel, steer_rate]
    cfg.momentum    = 0.3

    # ── Actuator bounds ──────────────────────────────────────────────
    # highway-env ContinuousAction throttle ∈ [-1, 1] scaled to ±5 m/s²,
    # steering angle ∈ [-1, 1] scaled to ±π/4 rad.
    # MPPI internally controls [v̇, δ̇]; bounds chosen to be compatible.
    cfg.acc_bounds        = (-4.0, 4.0)    # m/s²
    cfg.steer_rate_bounds = (-0.5, 0.5)   # rad/s

    # ── State bounds ─────────────────────────────────────────────────
    cfg.vel_bounds       = (0.0, 40.0)    # m/s  (highway-v0 speed range)
    cfg.steer_ang_bounds = (-0.6, 0.6)   # rad

    # ── Vehicle geometry ─────────────────────────────────────────────
    cfg.length        = _HIGHWAY_LENGTH
    cfg.width         = _HIGHWAY_WIDTH
    cfg.wheelbase     = _HIGHWAY_WHEELBASE
    cfg.rear_overhang = _HIGHWAY_REAR_OVERHANG
    cfg.safety_margin = 0.3             # extra metres around each vehicle

    # ── Cost weights ─────────────────────────────────────────────────
    cfg.w_pos           = 1.0    # longitudinal tracking (goal moves → lookahead)
    cfg.w_lat           = 80.0   # lateral lane-keep
    cfg.w_head          = 3.0    # heading toward goal
    cfg.w_orient        = 0.0
    cfg.w_vel           = 8.0    # speed tracking
    cfg.w_du            = 5.0    # control smoothness
    cfg.w_collision     = 5e4    # MSDE collision
    cfg.w_terminal_pos  = 50.0
    cfg.w_terminal_vel  = 10.0
    cfg.w_terminal_head = 30.0
    cfg.w_theta_limit   = 10.0

    cfg.map_bounds  = None          # set below from env after reset
    cfg.num_elites  = 20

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

def main():
    device_str = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_str)
    print(f"Using device: {device_str.upper()}")
 
    # ── Create the highway-env environment ───────────────────────────
    # Kinematics observation with absolute coordinates so MPPI gets
    # world-frame positions directly (no de-normalisation needed).
    # ContinuousAction so we can command raw throttle + steering angle.
    env_cfg = {
        "observation": {
            "type": "Kinematics",
            "vehicles_count": 10,           # observe up to 10 surrounding cars
            "features": ["presence", "x", "y", "vx", "vy", "heading"],
            "absolute": True,               # world frame — MPPI needs this
            "normalize": False,             # raw metres / m/s
            "see_behind": True,             # observe cars behind ego too
        },
        "action": {
            "type": "ContinuousAction",
            "acceleration_range": [-5.0, 5.0],   # m/s²
            "steering_range":     [-math.pi / 4, math.pi / 4],  # rad
            "longitudinal": True,
            "lateral": True,
            "dynamical": False,             # direct angle control (not rate)
        },
        "lanes_count": 4,
        "vehicles_count": 20,
        "duration": 60,                     # episode length [s]
        "simulation_frequency": 15,         # Hz (internal physics)
        "policy_frequency": 10,             # Hz (action frequency → dt = 0.1 s)
        "collision_reward": -1.0,
        "high_speed_reward": 0.4,
        "right_lane_reward": 0.1,
        "reward_speed_range": [20, 30],
        "render_agent": True,
    }
 
    env = gym.make("highway-v0", config=env_cfg, render_mode="human")
 
    cfg = make_cfg(device_str)
 
    # Soft road boundaries from the highway (4 lanes × 4 m wide each)
    # highway-env default lane width is 4 m; lane centres at y = 2, 6, 10, 14
    # We add ±3 m buffer so MPPI stays on the road surface.
    road_y_min = -2.0
    road_y_max = (env_cfg["lanes_count"] - 1) * 4.0 + 2.0   # ~ 14 m
    cfg.map_bounds = (
        np.array([-1e6, road_y_min]),   # (lb_x, lb_y) — no x limit
        np.array([ 1e6, road_y_max]),
    )
    # Rewrite map_bounds as tensors for the MPPI kernel
    cfg.map_bounds = (
        torch.tensor([-1e6, road_y_min], device=device),
        torch.tensor([ 1e6, road_y_max], device=device),
    )
 
    # Nominal control sequence [v̇, δ̇]
    U_nom = torch.zeros(cfg.N, 2, dtype=torch.float32, device=device)
 
    # ── Reset environment ────────────────────────────────────────────
    obs_raw, info = env.reset(seed=42)
    print("Environment reset. Starting MPPI control loop …\n")
 
    # Internal MPPI state (carries δ between steps — not observable from env)
    ego_obs    = obs_raw[0]
    px0        = float(ego_obs[1])
    py0        = float(ego_obs[2])
    vx0        = float(ego_obs[3])
    vy0        = float(ego_obs[4])
    v0         = math.sqrt(vx0**2 + vy0**2)
    theta0     = float(ego_obs[5])
    current_delta = 0.0         # steering angle (not in obs → start at 0)
 
    mppi_state = torch.tensor([px0, py0, v0, theta0, current_delta],
                               dtype=torch.float32, device=device)
 
    # ── Goal: keep ego in the rightmost lane at target speed ─────────
    # lane 0 centre y ≈ 2.0 m (highway-env default lane width = 4 m,
    # leftmost lane centre at y=2, next at y=6, etc.)
    # We target lane 0 (rightmost) for simplicity.
    # Goal moves longitudinally at target speed (MPPI tracks a moving waypoint).
    target_speed  = 25.0     # m/s  (~90 km/h, mid of reward_speed_range)
    target_lane_y = 2.0      # y centre of lane 0 (rightmost)
    # Goal: [gx, gy, gv, g_theta]  — moves forward every step
    goal = np.array([px0 + 20.0, target_lane_y, target_speed, 0.0], dtype=np.float64)
 
    total_reward = 0.0
    step         = 0
    max_steps    = int(env_cfg["duration"] * env_cfg["policy_frequency"])
 
    while step < max_steps:
        # ── Build MPPI state from env observation ──────────────────
        ego_row   = obs_raw[0]
        px        = float(ego_row[1])
        py        = float(ego_row[2])
        vx        = float(ego_row[3])
        vy        = float(ego_row[4])
        v_ego     = math.sqrt(vx**2 + vy**2)
        theta_ego = float(ego_row[5])
 
        # Use current_delta from warm-started internal state
        mppi_state = torch.tensor(
            [px, py, v_ego, theta_ego, current_delta],
            dtype=torch.float32, device=device
        )
 
        # Advance goal x at target speed (moving waypoint ahead of ego)
        # Goal stays 20 m ahead so MPPI always looks forward.
        goal[0] = px + 20.0
        goal[1] = target_lane_y
 
        # ── Extract obstacles from observation ─────────────────────
        obstacles = extract_obstacles(obs_raw, px, py)
 
        # Update obstacle centres (they're already absolute from env obs)
        obs_pos, obs_theta, obs_hw, obs_hh = calc_obstacle_trajectory(
            cfg, obstacles, device
        )
 
        # ── MPPI step ──────────────────────────────────────────────
        new_mppi_state, U_nom, mppi_action, opt_xy, _ = execute_step(
            cfg, mppi_state, U_nom, goal,
            obs_pos, obs_theta, obs_hw, obs_hh
        )
 
        # ── Convert MPPI control → highway-env action ──────────────
        env_action, current_delta = mppi_to_env_action(mppi_action, current_delta, cfg)
 
        # ── Step the environment ───────────────────────────────────
        obs_raw, reward, terminated, truncated, info = env.step(env_action)
        env.render()          # update the pygame window every step
        total_reward += reward
        step         += 1
 
        done = terminated or truncated
 
        if step % 10 == 0 or done:
            print(
                f"step {step:4d} | "
                f"x={px:7.1f} y={py:5.2f} v={v_ego:5.1f} m/s "
                f"θ={math.degrees(theta_ego):5.1f}° | "
                f"acc={float(mppi_action[0]):+.2f} δ̇={float(mppi_action[1]):+.3f} → "
                f"δ={math.degrees(current_delta):+.1f}° | "
                f"reward={reward:+.3f}  crashed={info.get('crashed', False)}"
            )
 
        if info.get('crashed', False):
            print("  *** COLLISION — resetting ***")
            obs_raw, info = env.reset()
            current_delta = 0.0
            U_nom         = torch.zeros(cfg.N, 2, dtype=torch.float32, device=device)
            ego_row = obs_raw[0]
            goal[0] = float(ego_row[1]) + 20.0
            continue
 
        if done:
            print(f"\nEpisode finished at step {step}. "
                  f"Total reward: {total_reward:.2f}")
            break
 
    env.close()
    print(f"\nDone. Total reward: {total_reward:.2f}  Steps: {step}")
 
 
if __name__ == "__main__":
    main()