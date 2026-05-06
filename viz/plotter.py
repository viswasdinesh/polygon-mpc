"""
Matplotlib visualisation for the polygon-MPC project.

* Legacy circle-vs-rectangle comparison plots
* MPC trajectory + obstacle plots
* Solver timing box-plots
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.collections import PatchCollection

from geometry.transforms import vehicle_corners
from geometry.polygon import closed_polygon, circle_points
from geometry.distances import circumscribing_radius
from sim.simulator import VehicleConfig


# -----------------------------------------------------------------------
# Colour palette
# -----------------------------------------------------------------------
_WALL_COL    = "#555555"
_RECT_OK     = "#2ecc71"
_RECT_HIT    = "#e74c3c"
_CIRC_OK     = "#3498db80"
_CIRC_HIT    = "#e74c3c80"
_BG          = "#f9f9f9"

_TRAJ_COL    = "#2980b9"
_GOAL_COL    = "#e74c3c"
_START_COL   = "#27ae60"
_VEH_COL     = "#3498db60"
_VEH_COLL    = "#e74c3c90"


# -----------------------------------------------------------------------
# Low-level helpers
# -----------------------------------------------------------------------

def _draw_obstacles(ax, obstacles, color=_WALL_COL):
    for obs in obstacles:
        if isinstance(obs, dict) and obs.get("type") == "circle":
            circ = plt.Circle(tuple(obs["center"]), obs["radius"],
                              fc=color, ec="black", lw=0.8)
            ax.add_patch(circ)
        else:
            poly = plt.Polygon(obs, closed=True, fc=color, ec="black", lw=0.8)
            ax.add_patch(poly)


def _draw_walls(ax, walls):
    _draw_obstacles(ax, walls)


def _draw_vehicle_rect(ax, px, py, theta, cfg: VehicleConfig, color, alpha=0.55):
    corners = vehicle_corners(px, py, theta,
                              cfg.length, cfg.width,
                              cfg.wheelbase, cfg.rear_overhang)
    poly = plt.Polygon(corners, closed=True, fc=color, ec="black", lw=0.6, alpha=alpha)
    ax.add_patch(poly)


def _draw_vehicle_circle(ax, px, py, theta, cfg: VehicleConfig, color, alpha=0.35):
    off = cfg.circ_centre_offset
    cx = px + off * np.cos(theta)
    cy = py + off * np.sin(theta)
    r  = cfg.circ_radius
    circ = plt.Circle((cx, cy), r, fc=color, ec="black", lw=0.6, alpha=alpha)
    ax.add_patch(circ)


def _auto_limits(ax, points, pad=3.0):
    xmin, ymin = points.min(axis=0) - pad
    xmax, ymax = points.max(axis=0) + pad
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)


# -----------------------------------------------------------------------
# Legacy comparison plot
# -----------------------------------------------------------------------

def plot_comparison(scenario: dict,
                    waypoints: np.ndarray,
                    collision_result,
                    cfg: VehicleConfig,
                    save_path: str,
                    stride: int = 3):
    """Side-by-side figure: rectangle (left) vs circle (right)."""
    fig, (ax_r, ax_c) = plt.subplots(1, 2, figsize=(18, 8))
    fig.patch.set_facecolor(_BG)

    for ax, title_suffix in [(ax_r, "Rectangle (actual shape)"),
                             (ax_c, "Circle (approximation)")]:
        ax.set_facecolor(_BG)
        ax.set_aspect("equal")
        ax.set_title(f"{scenario['name']} — {title_suffix}", fontsize=13, fontweight="bold")
        _draw_walls(ax, scenario["walls"])
        ax.grid(True, alpha=0.25)

    for i in range(0, len(waypoints), stride):
        px, py, theta = waypoints[i]
        col = _RECT_HIT if collision_result.rect_collisions[i] else _RECT_OK
        _draw_vehicle_rect(ax_r, px, py, theta, cfg, col)
        col = _CIRC_HIT if collision_result.circ_collisions[i] else _CIRC_OK
        _draw_vehicle_circle(ax_c, px, py, theta, cfg, col)
        _draw_vehicle_rect(ax_c, px, py, theta, cfg, "#aaaaaa", alpha=0.20)

    for ax in (ax_r, ax_c):
        ax.plot(waypoints[:, 0], waypoints[:, 1], "k--", lw=0.8, alpha=0.5)

    all_pts = waypoints[:, :2]
    for w in scenario["walls"]:
        all_pts = np.vstack([all_pts, w])
    pad = 3.0
    xmin, ymin = all_pts.min(axis=0) - pad
    xmax, ymax = all_pts.max(axis=0) + pad
    for ax in (ax_r, ax_c):
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)

    rect_legend = [
        mpatches.Patch(fc=_RECT_OK, ec="black", label="No collision"),
        mpatches.Patch(fc=_RECT_HIT, ec="black", label="Collision"),
    ]
    circ_legend = [
        mpatches.Patch(fc=_CIRC_OK, ec="black", label="No collision"),
        mpatches.Patch(fc=_CIRC_HIT, ec="black", label="Collision"),
    ]
    ax_r.legend(handles=rect_legend, loc="upper right", fontsize=9)
    ax_c.legend(handles=circ_legend, loc="upper right", fontsize=9)

    n_rect = sum(collision_result.rect_collisions)
    n_circ = sum(collision_result.circ_collisions)
    total  = len(collision_result.rect_collisions)
    ax_r.text(0.02, 0.02, f"Collisions: {n_rect}/{total} steps",
              transform=ax_r.transAxes, fontsize=10, va="bottom",
              bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.8))
    ax_c.text(0.02, 0.02, f"Collisions: {n_circ}/{total} steps",
              transform=ax_c.transAxes, fontsize=10, va="bottom",
              bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.8))

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  → Saved {save_path}")


# -----------------------------------------------------------------------
# Clearance / wasted-space diagram
# -----------------------------------------------------------------------

def plot_clearance_diagram(cfg: VehicleConfig, save_path: str):
    fig, ax = plt.subplots(figsize=(8, 8))
    fig.patch.set_facecolor(_BG)
    ax.set_facecolor(_BG)
    ax.set_aspect("equal")
    ax.set_title("Circle Approximation — Wasted Clearance",
                 fontsize=14, fontweight="bold")

    hl = cfg.length / 2
    hw = cfg.width / 2
    r  = cfg.circ_radius

    circ = plt.Circle((0, 0), r, fc="#e74c3c20", ec="#e74c3c", lw=2)
    ax.add_patch(circ)
    rect = plt.Rectangle((-hl, -hw), cfg.length, cfg.width,
                         fc="#2ecc7140", ec="#27ae60", lw=2)
    ax.add_patch(rect)

    ax.annotate("", xy=(hl, -hw - 0.4), xytext=(-hl, -hw - 0.4),
                arrowprops=dict(arrowstyle="<->", color="black", lw=1.2))
    ax.text(0, -hw - 0.6, f"L = {cfg.length:.1f} m",
            ha="center", va="top", fontsize=11)
    ax.annotate("", xy=(hl + 0.4, hw), xytext=(hl + 0.4, -hw),
                arrowprops=dict(arrowstyle="<->", color="black", lw=1.2))
    ax.text(hl + 0.6, 0, f"W = {cfg.width:.1f} m",
            ha="left", va="center", fontsize=11, rotation=90)
    ax.plot([0, r * np.cos(np.pi / 6)], [0, r * np.sin(np.pi / 6)],
            "r-", lw=1.5)
    ax.text(r * 0.35 * np.cos(np.pi / 6) + 0.15,
            r * 0.35 * np.sin(np.pi / 6) + 0.15,
            f"R = {r:.2f} m", color="#e74c3c", fontsize=11, fontweight="bold")
    ax.text(r * 0.7, r * 0.7,
            f"Wasted area\n≈ {np.pi * r**2 - cfg.length * cfg.width:.1f} m²",
            fontsize=10, ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.4", fc="#f1c40f80"))

    pad = r + 1.0
    ax.set_xlim(-pad, pad)
    ax.set_ylim(-pad, pad)
    ax.grid(True, alpha=0.2)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  → Saved {save_path}")


# -----------------------------------------------------------------------
# MPC trajectory plot
# -----------------------------------------------------------------------

def plot_trajectory(scenario: dict, sim_result, cfg: VehicleConfig,
                    save_path: str, stride: int = 5):
    """Plot MPC trajectory with vehicle poses and obstacles."""
    fig, ax = plt.subplots(figsize=(12, 10))
    fig.patch.set_facecolor(_BG)
    ax.set_facecolor(_BG)
    ax.set_aspect("equal")

    status = "Success" if sim_result.success else (
             "Collision" if sim_result.collision else "Timeout")
    ax.set_title(f"{scenario['name']} — {status}", fontsize=14, fontweight="bold")

    # Draw obstacles
    _draw_obstacles(ax, scenario["obstacles"])

    traj = sim_result.trajectory
    if len(traj) == 0:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return

    # Draw vehicle poses
    for i in range(0, len(traj), stride):
        px, py, v, theta, delta = traj[i]
        col = _VEH_COL
        _draw_vehicle_rect(ax, px, py, theta, cfg, col, alpha=0.35)

    # Final pose
    if len(traj) > 0:
        px, py, v, theta, delta = traj[-1]
        _draw_vehicle_rect(ax, px, py, theta, cfg, "#2ecc7180", alpha=0.7)

    # Trajectory line
    ax.plot(traj[:, 0], traj[:, 1], color=_TRAJ_COL, lw=2, alpha=0.8, zorder=5)

    # Start / goal markers
    start = scenario["start"]
    goal = scenario["goal"]
    ax.plot(start[0], start[1], "o", color=_START_COL, ms=10, zorder=10, label="Start")
    ax.plot(goal[0], goal[1], "s", color=_GOAL_COL, ms=10, zorder=10, label="Goal")

    # Auto limits
    all_pts = traj[:, :2].copy()
    for obs in scenario["obstacles"]:
        if isinstance(obs, dict) and obs.get("type") == "circle":
            all_pts = np.vstack([all_pts, obs["center"]])
        else:
            all_pts = np.vstack([all_pts, obs])
    all_pts = np.vstack([all_pts, start[:2], goal[:2]])
    _auto_limits(ax, all_pts, pad=3.0)

    # Info text
    info = (f"Steps: {sim_result.n_steps}\n"
            f"Solve avg: {sim_result.avg_solve_time:.3f}s\n"
            f"Solve max: {sim_result.max_solve_time:.3f}s")
    ax.text(0.02, 0.98, info, transform=ax.transAxes, fontsize=10,
            va="top", family="monospace",
            bbox=dict(boxstyle="round,pad=0.4", fc="white", alpha=0.85))

    ax.legend(loc="upper right", fontsize=10)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  → Saved {save_path}")


# -----------------------------------------------------------------------
# Solver timing box plot
# -----------------------------------------------------------------------

def plot_solve_times(scenario_results: list, save_path: str):
    """Box plot of solve times across scenarios."""
    fig, ax = plt.subplots(figsize=(10, 5))
    fig.patch.set_facecolor(_BG)
    ax.set_facecolor(_BG)

    data = []
    labels = []
    for sr in scenario_results:
        all_times = []
        for r in sr.results:
            all_times.extend(r.solve_times)
        if all_times:
            data.append(all_times)
            labels.append(sr.name)

    if data:
        bp = ax.boxplot(data, labels=labels, patch_artist=True)
        colors = ["#3498db", "#2ecc71", "#e67e22", "#9b59b6"]
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color + "60")
            patch.set_edgecolor(color)

    ax.set_ylabel("Solve time (s)", fontsize=12)
    ax.set_title("MPC Solve Times per Scenario", fontsize=14, fontweight="bold")
    ax.grid(True, alpha=0.25, axis="y")

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  → Saved {save_path}")
