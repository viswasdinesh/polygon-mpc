"""
MPPI dynamic lane merge — GPU-accelerated sampling-based MPC.

Uses the paper-faithful 5-state kinematic bicycle model with bidirectional
MSDE collision avoidance, running on the dynamic_lane_merge scenario from
sim/scenarios.py.

State:   x = [px, py, v, θ, δ]
Control: u = [v̇, δ̇]

Usage:
    conda activate polygon_mpc
    export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
    python src/main.py
"""

import sys
from pathlib import Path

# Ensure project root is on the Python path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import time
import torch
import yaml
from types import SimpleNamespace

from sim.simulator import VehicleConfig
from sim.scenarios import dynamic_lane_merge, dynamic_lane_merge_behind_second, parallel_parking_mpc
from mppi.runner import execute_step, calc_obstacle_trajectory
from viz import plotter


# ──────────────────────────────────────────────────────────────────────
# MPPI Configuration
# ──────────────────────────────────────────────────────────────────────

def make_mppi_cfg(vehicle_cfg: dict, mpc_cfg: dict, device="cuda"):
    """Build an MPPI config namespace from config.yaml dicts + MPPI extras."""
    cfg = SimpleNamespace()

    # ── Sampling ─────────────────────────────────────────────────────
    cfg.K            = 2000          # number of rollout samples
    cfg.N            = 40            # prediction horizon steps (4s lookahead)
    cfg.dt           = 0.1           # time-step [s]
    cfg.temperature  = 10.0          # MPPI lambda (higher = smoother)
    cfg.sigma        = [1.5, 0.3]    # noise std [acc, steer_rate]
    cfg.momentum     = 0.3           # EMA blend with previous nominal

    # ── Actuator bounds ──────────────────────────────────────────────
    cfg.acc_bounds       = (-2.0, 2.0)     # m/s^2
    cfg.steer_rate_bounds = (-0.5, 0.5)    # rad/s -- tight for highway stability

    # ── State bounds ─────────────────────────────────────────────────
    cfg.vel_bounds       = (0.0, 15.0)     # no reverse at highway speed
    cfg.steer_ang_bounds = (-0.35, 0.35)   # rad -- tighter at highway speed

    # ── Vehicle geometry (from config.yaml, matching paper exactly) ──
    cfg.length        = float(vehicle_cfg.get("length", 4.0))
    cfg.width         = float(vehicle_cfg.get("width", 1.7))
    cfg.wheelbase     = float(vehicle_cfg.get("wheelbase", 2.5))
    cfg.rear_overhang = float(vehicle_cfg.get("rear_overhang", 0.8))

    # ── Safety margin ────────────────────────────────────────────────
    cfg.safety_margin = float(mpc_cfg.get("safety_margin", 0.05))

    # ── Cost weights ─────────────────────────────────────────────────
    cfg.w_pos           = 20.0       # longitudinal position tracking
    cfg.w_lat           = 120.0      # lateral position tracking (encourage merge)
    cfg.w_head          = 5.0        # heading toward goal
    cfg.w_orient        = 0.0        # orientation matching (no strong intermediate constraint)
    cfg.w_vel           = 5.0        # velocity tracking
    cfg.w_du            = 10.0       # control smoothness
    cfg.w_collision     = 2e5        # MSDE collision penalty
    cfg.w_terminal_pos  = 150.0      # terminal position cost
    cfg.w_terminal_vel  = 10.0       # terminal velocity cost
    cfg.w_terminal_head = 100.0      # terminal g_theta cost
    cfg.w_theta_limit   = 20.0       # mild heading limit cost

    # ── Environment ──────────────────────────────────────────────────
    cfg.map_bounds = None            # use road walls from scenario instead

    # ── Visualization ────────────────────────────────────────────────
    cfg.num_elites = 40

    return cfg


# ──────────────────────────────────────────────────────────────────────
# Result container
# ──────────────────────────────────────────────────────────────────────

class MPPISimResult:
    """Holds data for the plotter."""
    def __init__(self):
        self.success         = False
        self.collision        = False
        self.trajectory       = []       # [px, py, v, θ, δ]
        self.mppi_samples     = []       # list of (E, N, 2) arrays
        self.planned_trajs    = []       # list of (N+1, 2) arrays
        self.solve_times      = []
        self.obstacle_frames  = []       # per-frame obstacle snapshots
        self.goal_frames      = []       # per-frame goal [x, y]
        self.n_steps          = 0

    @property
    def avg_solve_time(self):
        return float(np.mean(self.solve_times)) if self.solve_times else 0.0

    @property
    def max_solve_time(self):
        return float(np.max(self.solve_times)) if self.solve_times else 0.0


# ──────────────────────────────────────────────────────────────────────
# Main scenario
# ──────────────────────────────────────────────────────────────────────

def run(scenario_name="dynamic_lane_merge"):
    if scenario_name == "parallel_parking":
        print("─── Parallel Parking — MPPI (5-state bicycle + MSDE) ───")
    else:
        print("─── Dynamic Lane Merge — MPPI (5-state bicycle + MSDE) ───")

    # ── Load config ──────────────────────────────────────────────────
    config_path = Path(__file__).resolve().parent.parent / "config.yaml"
    with open(config_path) as f:
        config = yaml.safe_load(f)

    vehicle_cfg = config["vehicle"]
    mpc_cfg     = config["mpc"]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    cfg = make_mppi_cfg(vehicle_cfg, mpc_cfg, device)
    vcfg = VehicleConfig()

    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)

    # ── Load scenario ────────────────────────────────────────────────
    if scenario_name == "parallel_parking":
        scenario = parallel_parking()
        is_dynamic = False
    else:
        scenario = dynamic_lane_merge(n_starts=1)
        is_dynamic = True
    
    print(f"Scenario: {scenario['name']}")
    
    # For dynamic scenarios, get lane speed; for static, use start velocity
    if is_dynamic:
        v_lane = float(scenario['dynamic_target']['velocity'][0])
    else:
        v_lane = float(scenario['start'][2]) if 'start' in scenario else 0.0

    # Extract obstacles (scenarios may use 'obstacles' or 'walls' key)
    obs_list = scenario.get('obstacles', scenario.get('walls', []))
    
    dyn_obstacles = [o for o in obs_list
                     if isinstance(o, dict) and o.get('type') == 'dynamic_polygon']
    
    # Also include static walls as obstacles with zero velocity so the MPPI respects road boundaries
    all_obstacles = dyn_obstacles.copy()
    static_walls  = [o for o in obs_list
                     if not (isinstance(o, dict) and o.get('type') == 'dynamic_polygon')]
    
    for wall in static_walls:
        if not isinstance(wall, dict):
            continue
        # Convert static _box to dynamic-like format (zero velocity)
        all_obstacles.append({
            "type": "dynamic_polygon",
            "initial_center": wall["center"],
            "hw": wall["hw"],
            "hh": wall["hh"],
            "theta": wall.get("theta", 0.0),
            "velocity": np.array([0.0, 0.0])
        })

    print(f"  {len(dyn_obstacles)} dynamic obstacles, "
          f"{len(static_walls)} static walls (added to solver)")
    print(f"  Lane speed: {v_lane:.1f} m/s")

    # Goal: depends on scenario type
    if is_dynamic:
        # For dynamic scenarios, track the moving gap centre
        target = scenario['dynamic_target']
        goal = np.array([
            float(target['initial_center'][0]),
            float(target['initial_center'][1]),
            v_lane,        # desired speed
            0.0,           # desired heading
        ])
        # Initial state: start behind both dynamic obstacles
        rear_x = min(float(o['initial_center'][0]) for o in dyn_obstacles)
        rear_hw = max(float(o['hw']) for o in dyn_obstacles)
        x_start = rear_x - (rear_hw + 4.0)
        x0 = np.array([x_start, 0.0, v_lane, 0.0, 0.0])
    else:
        # For static scenarios (parking), use scenario-provided goal and start
        goal = np.array([
            float(scenario['goal'][0]),
            float(scenario['goal'][1]),
            0.0,           # parking target: v=0
            0.0,           # parking target: theta=0
        ])
        x0 = np.array(scenario['start'])
    
    state = torch.tensor(x0, dtype=torch.float32, device=device)
    print(f"  Ego start: x={x0[0]:.1f}, y={x0[1]:.1f}, v={x0[2]:.1f}")

    # Nominal control sequence [v̇, δ̇]
    U_nom = torch.zeros(cfg.N, 2, dtype=torch.float32, device=device)

    # ── Scenario viz dict ────────────────────────────────────────────
    scenario_viz = {
        "name": scenario['name'],
        "start": list(x0[:3]),
        "goal":  list(goal[:2]) + [0.0],
        "obstacles": [],  # updated each frame
    }

    result = MPPISimResult()

    # ── Simulation loop ──────────────────────────────────────────────
    max_steps = 1000
    sim_time = 0.0

    print(f"Rolling out {cfg.K} samples × {cfg.N} steps on {device.upper()} …\n")

    for step in range(max_steps):
        t0 = time.time()

        # Update dynamic obstacle positions for this timestep
        for o in dyn_obstacles:
            o['initial_center'] = (
                np.asarray(o['initial_center'], dtype=float) +
                np.asarray(o['velocity'], dtype=float) * cfg.dt
            )

        # Predict obstacle trajectories over the horizon
        obs_pos, obs_theta, obs_hw, obs_hh = calc_obstacle_trajectory(
            cfg, all_obstacles, torch.device(device)
        )

        # ── MPPI step ────────────────────────────────────────────────
        new_state, new_U_nom, action, opt_xy, cand_list = execute_step(
            cfg, state, U_nom, goal, obs_pos, obs_theta, obs_hw, obs_hh
        )

        solve_time = time.time() - t0
        result.solve_times.append(solve_time)

        # Store visuals
        result.planned_trajs.append(opt_xy)
        result.mppi_samples.append(np.array(cand_list))

        # Snapshot obstacle positions for animation
        obs_frame = []
        # Dynamic obstacles
        for o in dyn_obstacles:
            c = np.asarray(o['initial_center'], dtype=float)
            obs_frame.append({
                "type": "rect",
                "center": [float(c[0]), float(c[1])],
                "hw": float(o['hw']),
                "hh": float(o['hh']),
                "theta": float(o.get('theta', 0.0)),
            })
        # Static walls (so they show up in animation too)
        for w in static_walls:
            if not isinstance(w, dict): continue
            obs_frame.append({
                "type": "rect",
                "center": [float(w['center'][0]), float(w['center'][1])],
                "hw": float(w['hw']),
                "hh": float(w['hh']),
                "theta": float(w.get('theta', 0.0)),
            })
        result.obstacle_frames.append(obs_frame)
        result.goal_frames.append(goal[:2].copy())

        # Log state
        s_np = new_state.cpu().numpy()
        result.trajectory.append(s_np.copy())

        # Advance
        state = new_state
        U_nom = new_U_nom

        # Advance goal (only for dynamic scenarios)
        if is_dynamic:
            goal[0] += v_lane * cfg.dt

        sim_time += cfg.dt

        # ── Termination check ────────────────────────────────────────
        if is_dynamic:
            # Success: ego is in the target lane and between the two obstacle cars
            front_x = float(dyn_obstacles[0]['initial_center'][0])
            rear_x  = float(dyn_obstacles[1]['initial_center'][0])
            
            # Safe gap: ego center must be far enough from car edges
            safe_margin = 2.5 
            in_gap = (s_np[0] > rear_x + safe_margin) and (s_np[0] < front_x - safe_margin)
            in_lane = abs(s_np[1] - goal[1]) < 0.3
            speed_ok = abs(s_np[2] - v_lane) < 2.0
            heading_ok = abs(s_np[3]) < 0.10  # ~5.7 degrees -- nearly straight

            if in_gap and in_lane and speed_ok and heading_ok:
                print(f"Merged at step {step}! "
                      f"ego=({s_np[0]:.1f}, {s_np[1]:.1f}) v={s_np[2]:.1f} "
                      f"theta={np.degrees(s_np[3]):.1f} deg")
                result.success = True
                break
        else:
            # Success: ego is close to parking goal (position and heading)
            pos_error = np.linalg.norm(s_np[:2] - goal[:2])
            heading_error = abs(s_np[3])
            speed_low = s_np[2] < 0.5
            
            if pos_error < 0.5 and heading_error < 0.15 and speed_low:
                print(f"Parked at step {step}! "
                      f"ego=({s_np[0]:.1f}, {s_np[1]:.1f}) v={s_np[2]:.1f} "
                      f"theta={np.degrees(s_np[3]):.1f} deg")
                result.success = True
                break

        if step % 10 == 0:
            print(f"  step {step:3d} | "
                  f"x={s_np[0]:7.2f}  y={s_np[1]:5.2f}  "
                  f"v={s_np[2]:5.2f}  θ={np.degrees(s_np[3]):6.1f}° | "
                  f"a={action[0]:.2f}  δ̇={action[1]:.2f} | "
                  f"solve {solve_time*1e3:.1f} ms")

    if not result.success:
        print(f"⏱ Timeout at step {step}")

    result.n_steps = len(result.trajectory)
    result.trajectory = np.array(result.trajectory)

    print(f"\nAverage solve time: {result.avg_solve_time*1e3:.2f} ms")
    print(f"Max solve time:    {result.max_solve_time*1e3:.2f} ms")

    # ── Generate animation ───────────────────────────────────────────
    save_path = str(out_dir / "mppi_lane_merge.gif")
    print(f"Generating animation → {save_path} …")
    plotter.animate_mppi_rollouts(scenario_viz, result, vcfg, save_path)
    print("Done!")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="MPPI solver for lane merge or parking")
    parser.add_argument("--scenario", type=str, default="dynamic_lane_merge",
                        choices=["dynamic_lane_merge", "parallel_parking"],
                        help="Scenario to run")
    args = parser.parse_args()
    run(scenario_name=args.scenario)
