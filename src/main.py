#!/usr/bin/env python3
"""
Polygon-MPC Simulator  (arXiv 2505.04935)
==========================================

Two modes:
    demo  — circle-vs-rectangle conservatism demo (legacy)
    mpc   — closed-loop MPC with SVM/MSDE collision avoidance (paper scenarios)

Usage:
    python src/main.py --mode demo
    python src/main.py --mode mpc
    python src/main.py --mode mpc --scenario reverse_parking --single
    python src/main.py --mode mpc --method svm
    python src/main.py --mode mpc --method msde --scenario parallel_parking
"""

import sys
import pathlib
import argparse
from copy import deepcopy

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


def _paper_vehicle_cfg(raw_vehicle: dict) -> dict:
    vehicle_cfg = deepcopy(raw_vehicle)
    vehicle_cfg.setdefault("rear_overhang", 0.8)
    vehicle_cfg["vel_limit"] = 2.0
    vehicle_cfg["steer_ang_limit"] = 0.70
    return vehicle_cfg


def _paper_mpc_cfg(raw_mpc: dict, method: str | None = None) -> dict:
    mpc_cfg = deepcopy(raw_mpc)
    mpc_cfg["dt"] = 0.2
    mpc_cfg["safety_margin"] = 0.05
    mpc_cfg["acc_limit"] = 1.0
    mpc_cfg["steer_rate_lim"] = 6.28
    if method is not None:
        mpc_cfg["method"] = method
    return mpc_cfg


def _paper_cost_cfg(raw_cost: dict, scenario_name: str) -> dict:
    paper_costs = raw_cost.get("paper_scenarios", {})
    return deepcopy(paper_costs.get(scenario_name, raw_cost))


def _paper_completion_time_seconds(result, dt: float) -> float:
    return result.n_steps * dt


def _paper_sct(results, dt: float) -> float:
    if not results:
        return 0.0
    completion_times = [_paper_completion_time_seconds(r, dt) for r in results]
    min_time = min(completion_times)
    total = 0.0
    for r, completion_time in zip(results, completion_times):
        if r.success:
            total += min_time / max(completion_time, 1e-9)
    return total / len(results)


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

def run_mpc(raw_cfg, cfg, out_dir, scenario_name=None, single=False,
            method=None):
    method_name = method or raw_cfg["mpc"].get("method", "msde")
    print(f"═══ MPC mode: {method_name.upper()} collision avoidance ═══\n")

    vehicle_cfg = _paper_vehicle_cfg(raw_cfg["vehicle"])
    mpc_cfg = _paper_mpc_cfg(raw_cfg["mpc"], method=method_name)

    # Build dynamics once; weights are selected per scenario to match Table I.
    dynamics = BicycleKinematics(mpc_cfg["dt"], vehicle_cfg["wheelbase"])

    max_steps = mpc_cfg.get("max_steps", 3000)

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
        print(f"\n▶ Scenario: {sc['name']}  ({method_name.upper()})")
        print(f"  Obstacles: {len(sc['obstacles'])}  |  Starts: {len(sc.get('starts', [sc['start']]))}")

        cost_cfg = {"cost": _paper_cost_cfg(raw_cfg["cost"], name)}
        Q, R, Sf = load_weights(cost_cfg)
        solver = MPCSolver(dynamics, Q, R, Sf, vehicle_cfg, mpc_cfg)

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

        slug = f"{method_name}_{name}"
        plot_trajectory(sc, best, cfg,
                        save_path=str(out_dir / f"mpc_{slug}.png"))

        # Summary
        completion_times = [_paper_completion_time_seconds(r, mpc_cfg["dt"]) for r in sr.results]
        solve_times = [t for r in sr.results for t in r.solve_times]
        avg_solve_ms = np.mean(solve_times) * 1000 if solve_times else 0.0
        max_solve_ms = np.max(solve_times) * 1000 if solve_times else 0.0
        print(f"  Success rate: {sr.success_rate:.0%}  "
              f"({sr.n_success}/{sr.n_episodes})")
        print(f"  SCT: {_paper_sct(sr.results, mpc_cfg['dt']):.3f}")
        print(f"  Completion time: {min(completion_times, default=0.0):.3f}s best, "
              f"{max(completion_times, default=0.0):.3f}s worst")
        print(f"  Solve time: {avg_solve_ms:.1f} ms avg, {max_solve_ms:.1f} ms max")

    # Timing plot
    if all_results:
        plot_solve_times(all_results,
                         save_path=str(out_dir / f"mpc_{method_name}_solve_times.png"))

    # Summary table
    print("\n" + "=" * 60)
    print(f"{'Scenario':<28} {'Success':>8} {'SCT':>8} {'Avg(ms)':>10} {'Max(ms)':>10}")
    print("-" * 60)
    for sr in all_results:
        all_times = [t for r in sr.results for t in r.solve_times]
        avg_t = np.mean(all_times) * 1000 if all_times else 0
        max_t = np.max(all_times) * 1000 if all_times else 0
        paper_sct = _paper_sct(sr.results, mpc_cfg["dt"])
        print(f"{sr.name:<28} {sr.success_rate:>7.0%} {paper_sct:>8.3f} "
              f"{avg_t:>10.1f} {max_t:>10.1f}")
    print("=" * 60)
    print(f"\n✅  MPC results saved to {out_dir}")


# ------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Polygon-MPC Simulator (arXiv 2505.04935)")
    parser.add_argument("--mode", choices=["demo", "mpc"], default="demo",
                        help="demo = circle-vs-rect comparison; mpc = full MPC sim")
    parser.add_argument("--method", type=str, default=None,
                        choices=["svm", "msde"],
                        help="Collision avoidance method (default from config)")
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
        run_mpc(raw, cfg, out_dir, args.scenario, args.single, args.method)


if __name__ == "__main__":
    main()
