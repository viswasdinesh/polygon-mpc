#!/usr/bin/env python3
"""
Polygon-MPC Simulator
=====================

Two modes:
    demo  — circle-vs-rectangle conservatism demo (legacy)
    mpc   — closed-loop MPC with MSDE collision avoidance (paper scenarios)

Usage:
    python src/main.py --mode demo
    python src/main.py --mode mpc
    python src/main.py --mode mpc --scenario reverse_parking --single
"""

import sys
import pathlib
import argparse

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import yaml
import numpy as np
import matplotlib
matplotlib.use("Agg")

from mpc.dynamics import BicycleKinematics
from mpc.cost import load_weights
from mpc.mpc_solver import MPCSolver
from sim.simulator import VehicleConfig, run_scenario, check_collisions
from sim.scenarios import (
    ALL_MPC_SCENARIOS,
    narrow_corridor, tight_gap, parallel_parking,
)
from viz.plotter import (
    plot_comparison, plot_clearance_diagram,
    plot_trajectory, plot_solve_times,
)


# ------------------------------------------------------------------
# Demo mode (legacy)
# ------------------------------------------------------------------

def run_demo(raw_cfg, cfg, out_dir):
    print("═══ Demo mode: Circle-vs-Rectangle Comparison ═══\n")
    print(f"Vehicle: {cfg.length} × {cfg.width} m")
    print(f"Circumscribing circle radius: {cfg.circ_radius:.3f} m "
          f"(diameter {2*cfg.circ_radius:.3f} m)\n")

    scenarios = [narrow_corridor(), tight_gap(), parallel_parking()]

    for sc in scenarios:
        print(f"▶ Scenario: {sc['name']}")
        waypoints = sc["waypoints"]
        result = check_collisions(waypoints, sc["walls"], cfg)
        n_rect = sum(result.rect_collisions)
        n_circ = sum(result.circ_collisions)
        total  = len(waypoints)
        print(f"    Rectangle collisions : {n_rect}/{total}")
        print(f"    Circle   collisions  : {n_circ}/{total}")

        slug = sc["name"].lower().replace(" ", "_")
        plot_comparison(sc, waypoints, result, cfg,
                        save_path=str(out_dir / f"{slug}.png"), stride=2)

    print("▶ Clearance diagram")
    plot_clearance_diagram(cfg, save_path=str(out_dir / "clearance_diagram.png"))
    print(f"\n✅  Demo figures saved to {out_dir}")


# ------------------------------------------------------------------
# MPC mode
# ------------------------------------------------------------------

def run_mpc(raw_cfg, cfg, out_dir, scenario_name=None, single=False):
    print("═══ MPC mode: MSDE Collision-Avoidance Simulation ═══\n")

    mpc_cfg = raw_cfg["mpc"]
    ctrl_cfg = raw_cfg.get("control", {})

    # Merge vehicle + control limits into one dict for the solver
    vehicle_cfg = {**raw_cfg["vehicle"]}
    vehicle_cfg.setdefault("rear_overhang", 0.8)
    vehicle_cfg["vel_limit"] = vehicle_cfg.get("vel_limit",
                                                vehicle_cfg.get("vel_lim", 2.0))
    vehicle_cfg["steer_ang_limit"] = vehicle_cfg.get("steer_ang_limit",
                                                      vehicle_cfg.get("steer_lim", 0.70))

    # Build dynamics & solver
    dt = mpc_cfg["dt"]
    dynamics = BicycleKinematics(dt, vehicle_cfg["wheelbase"])
    Q, R, Sf = load_weights(raw_cfg)

    solver = MPCSolver(dynamics, Q, R, Sf, vehicle_cfg, mpc_cfg)

    max_steps = mpc_cfg.get("max_steps", 200)

    # Choose scenarios
    if scenario_name:
        if scenario_name not in ALL_MPC_SCENARIOS:
            print(f"Unknown scenario: {scenario_name}")
            print(f"Available: {list(ALL_MPC_SCENARIOS.keys())}")
            sys.exit(1)
        names = [scenario_name]
    else:
        names = list(ALL_MPC_SCENARIOS.keys())

    all_results = []

    for name in names:
        sc_fn = ALL_MPC_SCENARIOS[name]
        sc = sc_fn(n_starts=1) if single and "n_starts" in sc_fn.__code__.co_varnames else sc_fn()
        print(f"\n▶ Scenario: {sc['name']}")
        print(f"  Obstacles: {len(sc['obstacles'])}  |  Starts: {len(sc.get('starts', [sc['start']]))}")

        sr = run_scenario(solver, dynamics, sc, cfg, max_steps)
        all_results.append(sr)

        # Plot the first (or best) trajectory
        best = None
        for r in sr.results:
            if r.success:
                best = r
                break
        if best is None:
            best = sr.results[0]

        slug = name
        plot_trajectory(sc, best, cfg,
                        save_path=str(out_dir / f"mpc_{slug}.png"))

        # Summary
        print(f"  Success rate: {sr.success_rate:.0%}  "
              f"({sr.n_success}/{sr.n_episodes})")
        print(f"  SCT: {sr.sct:.3f}")

    # Timing plot
    if all_results:
        plot_solve_times(all_results,
                         save_path=str(out_dir / "mpc_solve_times.png"))

    # Summary table
    print("\n" + "=" * 60)
    print(f"{'Scenario':<28} {'Success':>8} {'SCT':>8} {'Avg(s)':>8} {'Max(s)':>8}")
    print("-" * 60)
    for sr in all_results:
        all_times = [t for r in sr.results for t in r.solve_times]
        avg_t = np.mean(all_times) if all_times else 0
        max_t = np.max(all_times) if all_times else 0
        print(f"{sr.name:<28} {sr.success_rate:>7.0%} {sr.sct:>8.3f} "
              f"{avg_t:>8.3f} {max_t:>8.3f}")
    print("=" * 60)
    print(f"\n✅  MPC results saved to {out_dir}")


# ------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Polygon-MPC Simulator")
    parser.add_argument("--mode", choices=["demo", "mpc"], default="demo",
                        help="demo = circle-vs-rect comparison; mpc = full MPC sim")
    parser.add_argument("--scenario", type=str, default=None,
                        help="Run a single MPC scenario by name")
    parser.add_argument("--single", action="store_true",
                        help="Only run 1 start position per scenario")
    args = parser.parse_args()

    cfg_path = ROOT / "config.yaml"
    with open(cfg_path) as f:
        raw = yaml.safe_load(f)

    v = raw["vehicle"]
    cfg = VehicleConfig(
        length=v["length"],
        width=v["width"],
        wheelbase=v["wheelbase"],
        rear_overhang=v.get("rear_overhang", 0.8),
    )

    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)

    if args.mode == "demo":
        run_demo(raw, cfg, out_dir)
    else:
        run_mpc(raw, cfg, out_dir, args.scenario, args.single)


if __name__ == "__main__":
    main()
