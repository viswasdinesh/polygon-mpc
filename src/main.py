#!/usr/bin/env python3
"""
Polygon-MPC Simulator  (arXiv 2505.04935)
==========================================

Two modes
---------
demo    Circle-vs-rectangle conservatism demo (legacy).
mpc     Closed-loop MPC with SVM or MSDE collision avoidance.

Usage
-----
    python src/main.py --mode demo
    python src/main.py --mode mpc
    python src/main.py --mode mpc --scenario reverse_parking --single
    python src/main.py --mode mpc --method svm
    python src/main.py --mode mpc --method msde --scenario parallel_parking
"""

from __future__ import annotations

import argparse
import pathlib
import sys
from copy import deepcopy

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import yaml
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


# ---------------------------------------------------------------------------
# Config helpers
# ---------------------------------------------------------------------------

def _paper_vehicle_cfg(raw_vehicle: dict) -> dict:
    cfg = deepcopy(raw_vehicle)
    cfg.setdefault("rear_overhang", 0.8)
    cfg["vel_limit"]       = 2.0
    cfg["steer_ang_limit"] = 0.70
    return cfg


def _paper_mpc_cfg(raw_mpc: dict, method: str | None = None) -> dict:
    cfg = deepcopy(raw_mpc)
    cfg["dt"]              = 0.2
    cfg["safety_margin"]   = 0.05
    cfg["acc_limit"]       = 1.0
    cfg["steer_rate_lim"]  = 6.28
    if method is not None:
        cfg["method"] = method
    return cfg


def _paper_cost_cfg(raw_cost: dict, scenario_name: str) -> dict:
    paper_costs = raw_cost.get("paper_scenarios", {})
    return deepcopy(paper_costs.get(scenario_name, raw_cost))


# ---------------------------------------------------------------------------
# Demo mode
# ---------------------------------------------------------------------------

def run_demo(raw_cfg: dict, cfg: VehicleConfig, out_dir: pathlib.Path) -> None:
    print("═══ Demo mode: Circle-vs-Rectangle Comparison ═══\n")
    print(f"Vehicle: {cfg.length} × {cfg.width} m")
    print(f"Circumscribing radius: {cfg.circ_radius:.3f} m  "
          f"(diameter {2 * cfg.circ_radius:.3f} m)\n")

    scenarios = [narrow_corridor(), tight_gap(), parallel_parking()]
    for sc in scenarios:
        print(f"▶ Scenario: {sc['name']}")
        waypoints = sc["waypoints"]
        result    = check_collisions(waypoints, sc["walls"], cfg)
        total     = len(waypoints)
        print(f"    Rectangle collisions : {sum(result.rect_collisions)}/{total}")
        print(f"    Circle   collisions  : {sum(result.circ_collisions)}/{total}")
        slug = sc["name"].lower().replace(" ", "_")
        plot_comparison(sc, waypoints, result, cfg,
                        save_path=str(out_dir / f"{slug}.png"), stride=2)

    print("▶ Clearance diagram")
    plot_clearance_diagram(cfg, save_path=str(out_dir / "clearance_diagram.png"))
    print(f"\n✅  Demo figures saved to {out_dir}")


# ---------------------------------------------------------------------------
# MPC mode
# ---------------------------------------------------------------------------

def run_mpc(
    raw_cfg: dict,
    cfg: VehicleConfig,
    out_dir: pathlib.Path,
    scenario_name: str | None = None,
    single: bool = False,
    method: str | None = None,
) -> None:
    method_name = method or raw_cfg["mpc"].get("method", "msde")
    print(f"═══ MPC mode: {method_name.upper()} collision avoidance ═══\n")

    vehicle_cfg = _paper_vehicle_cfg(raw_cfg["vehicle"])
    mpc_cfg     = _paper_mpc_cfg(raw_cfg["mpc"], method=method_name)
    dt          = float(mpc_cfg["dt"])
    max_steps   = int(mpc_cfg.get("max_steps", 200))

    dynamics = BicycleKinematics(dt, vehicle_cfg["wheelbase"])

    if scenario_name:
        if scenario_name not in ALL_MPC_SCENARIOS:
            print(f"Unknown scenario: '{scenario_name}'")
            print(f"Available: {list(ALL_MPC_SCENARIOS.keys())}")
            sys.exit(1)
        names = [scenario_name]
    else:
        names = list(ALL_MPC_SCENARIOS.keys())

    all_results = []

    for name in names:
        sc_fn = ALL_MPC_SCENARIOS[name]
        sc    = (sc_fn(n_starts=1)
                 if single and "n_starts" in sc_fn.__code__.co_varnames
                 else sc_fn())

        n_starts = len(sc.get("starts", [sc["start"]]))
        print(f"\n▶ Scenario: {sc['name']}  ({method_name.upper()})")
        print(f"  Obstacles: {len(sc['obstacles'])}  |  Starts: {n_starts}")

        cost_cfg = {"cost": _paper_cost_cfg(raw_cfg["cost"], name)}
        Q, R, Sf = load_weights(cost_cfg)
        solver   = MPCSolver(dynamics, Q, R, Sf, vehicle_cfg, mpc_cfg)

        # Pass dt so ScenarioResult.sct computes in seconds (paper eq. 27)
        sr = run_scenario(solver, dynamics, sc, cfg, max_steps, dt=dt)
        all_results.append(sr)

        best = next((r for r in sr.results if r.success), sr.results[0])
        plot_trajectory(sc, best, cfg,
                        save_path=str(out_dir / f"mpc_{method_name}_{name}.png"))

        comp_times    = [r.n_steps * dt for r in sr.results]
        all_solve_t   = [t for r in sr.results for t in r.solve_times]
        avg_ms = np.mean(all_solve_t) * 1e3 if all_solve_t else 0.0
        max_ms = np.max(all_solve_t)  * 1e3 if all_solve_t else 0.0
        print(f"  Success rate   : {sr.success_rate:.0%}  ({sr.n_success}/{sr.n_episodes})")
        print(f"  SCT            : {sr.sct:.3f}")
        print(f"  Completion time: {min(comp_times, default=0.0):.1f} s best, "
              f"{max(comp_times, default=0.0):.1f} s worst")
        print(f"  Solve time     : {avg_ms:.1f} ms avg, {max_ms:.1f} ms max")

    if all_results:
        plot_solve_times(all_results,
                         save_path=str(out_dir / f"mpc_{method_name}_solve_times.png"))

    print("\n" + "=" * 65)
    print(f"{'Scenario':<28} {'SR':>5} {'SCT':>6} {'Avg ms':>8} {'Max ms':>8}")
    print("-" * 65)
    for sr in all_results:
        all_t = [t for r in sr.results for t in r.solve_times]
        avg_t = np.mean(all_t) * 1e3 if all_t else 0.0
        max_t = np.max(all_t)  * 1e3 if all_t else 0.0
        print(f"{sr.name:<28} {sr.success_rate:>4.0%}  {sr.sct:>6.3f}"
              f"  {avg_t:>8.1f}  {max_t:>8.1f}")
    print("=" * 65)
    print(f"\n✅  Results saved to {out_dir}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Polygon-MPC Simulator (arXiv 2505.04935)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--mode",     choices=["demo", "mpc"], default="demo")
    parser.add_argument("--method",   choices=["svm", "msde"], default=None,
                        help="Collision avoidance method (default from config)")
    parser.add_argument("--scenario", type=str, default=None,
                        help="Run a single scenario by name")
    parser.add_argument("--single",   action="store_true",
                        help="Run only 1 start position per scenario")
    args = parser.parse_args()

    cfg_path = ROOT / "config.yaml"
    if not cfg_path.exists():
        print(f"ERROR: config.yaml not found at {cfg_path}")
        sys.exit(1)
    with open(cfg_path) as f:
        raw = yaml.safe_load(f)

    v   = raw["vehicle"]
    cfg = VehicleConfig(
        length       = float(v["length"]),
        width        = float(v["width"]),
        wheelbase    = float(v["wheelbase"]),
        rear_overhang= float(v.get("rear_overhang", 0.8)),
    )

    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)

    if args.mode == "demo":
        run_demo(raw, cfg, out_dir)
    else:
        run_mpc(raw, cfg, out_dir, args.scenario, args.single, args.method)


if __name__ == "__main__":
    main()
