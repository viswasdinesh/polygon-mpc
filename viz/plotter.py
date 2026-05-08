"""
Matplotlib visualisation for the polygon-MPC project.

* Legacy circle-vs-rectangle comparison plots
* MPC trajectory + obstacle plots
* Solver timing box-plots
* MPPI Rollout Animations (q3.gif style)
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.animation as animation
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

# MPPI Specific Palette (Matched to q3.gif)
_MPPI_OBS_FACE = "#f1948a" # Light red
_MPPI_OBS_EDGE = "#c0392b" # Dark red
_MPPI_SAMPLES  = "#2980b9" # Blue for rollouts
_MPPI_PLANNED  = "#2c3e50" # Black/Dark for planned
_MPPI_AGENT    = "#3498db" # Blue for agent


# -----------------------------------------------------------------------
# Low-level helpers
# -----------------------------------------------------------------------

def _draw_obstacles(ax, obstacles, color=_WALL_COL, ec="black", alpha=1.0):
    for obs in obstacles:
        if isinstance(obs, dict) and obs.get("type") == "circle":
            circ = plt.Circle(tuple(obs["center"]), obs["radius"],
                              fc=color, ec=ec, lw=1.5, alpha=alpha)
            ax.add_patch(circ)
        else:
            poly = plt.Polygon(obs, closed=True, fc=color, ec=ec, lw=1.5, alpha=alpha)
            ax.add_patch(poly)

def _draw_walls(ax, walls):
    _draw_obstacles(ax, walls)

def _draw_vehicle_rect(ax, px, py, theta, cfg: VehicleConfig, color, alpha=0.55):
    corners = vehicle_corners(px, py, theta,
                              cfg.length, cfg.width,
                              cfg.wheelbase, cfg.rear_overhang)
    poly = plt.Polygon(corners, closed=True, fc=color, ec="black", lw=0.6, alpha=alpha)
    ax.add_patch(poly)

def _draw_vehicle_circle(ax, px, py, theta, cfg: VehicleConfig, color, alpha=0.35, ec="black"):
    off = cfg.circ_centre_offset
    cx = px + off * np.cos(theta)
    cy = py + off * np.sin(theta)
    r  = cfg.circ_radius
    circ = plt.Circle((cx, cy), r, fc=color, ec=ec, lw=1.5, alpha=alpha)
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
# Standard MPC trajectory plot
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


# -----------------------------------------------------------------------
# MPPI Rollout Animation (q3.gif style)
# -----------------------------------------------------------------------

def _make_rect_patch(cx, cy, hw, hh, theta, fc, ec, lw=1.5, alpha=0.8, zorder=5):
    """Create a rotated rectangle as a matplotlib Polygon patch."""
    c, s = np.cos(theta), np.sin(theta)
    # Body-frame corners
    body = np.array([[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]])
    R = np.array([[c, -s], [s, c]])
    world = (R @ body.T).T + np.array([cx, cy])
    return plt.Polygon(world, closed=True, fc=fc, ec=ec,
                       lw=lw, alpha=alpha, zorder=zorder)


def _ego_rect_corners(px, py, theta, cfg):
    """Compute ego rectangle corners using vehicle_corners."""
    return vehicle_corners(px, py, theta,
                           cfg.length, cfg.width,
                           cfg.wheelbase, cfg.rear_overhang)


def animate_mppi_rollouts(scenario: dict, sim_result, cfg: VehicleConfig, save_path: str):
    """Animate MPPI execution with rectangle ego and rectangle obstacles.

    sim_result must have:
      - trajectory:       (T, 5) array  [px, py, v, θ, δ]
      - mppi_samples:     list of (E, N, 2) arrays
      - planned_trajs:    list of (N+1, 2) arrays
    Optionally:
      - obstacle_frames:  list of per-frame obstacle dicts
      - goal_frames:      list of [gx, gy] positions
    """
    if not hasattr(sim_result, 'mppi_samples') or not hasattr(sim_result, 'planned_trajs'):
        print("Warning: sim_result missing MPPI data. Cannot animate.")
        return

    has_dynamic_obs = (
        hasattr(sim_result, 'obstacle_frames')
        and sim_result.obstacle_frames
        and len(sim_result.obstacle_frames) > 0
    )
    has_dynamic_goal = (
        hasattr(sim_result, 'goal_frames')
        and sim_result.goal_frames
        and len(sim_result.goal_frames) > 0
    )

    fig, ax = plt.subplots(figsize=(14, 6))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_aspect("equal")

    # ── Compute axis limits from trajectory + obstacle travel ────────
    traj_pts = sim_result.trajectory[:, :2]
    if has_dynamic_obs:
        all_pts = [traj_pts]
        for obs_frame in sim_result.obstacle_frames:
            for obs in obs_frame:
                c = obs["center"]
                hw = obs.get("hw", obs.get("radius", 1.0))
                hh = obs.get("hh", obs.get("radius", 1.0))
                all_pts.append(np.array([[c[0] - hw, c[1] - hh],
                                         [c[0] + hw, c[1] + hh]]))
        traj_pts = np.vstack(all_pts)
    if has_dynamic_goal:
        goal_pts = np.array(sim_result.goal_frames)
        traj_pts = np.vstack([traj_pts, goal_pts])
    _auto_limits(ax, traj_pts, pad=5.0)

    # Override y-limits to show the road clearly
    ax.set_ylim(-3.0, 6.0)

    ax.grid(True, alpha=0.3)
    ax.set_xlabel("X [m]")
    ax.set_ylabel("Y [m]")

    # ── Create dynamic obstacle patches ──────────────────────────────
    obs_patches = []
    if has_dynamic_obs:
        for obs in sim_result.obstacle_frames[0]:
            c = obs["center"]
            if obs.get("type") == "rect":
                patch = _make_rect_patch(
                    c[0], c[1], obs["hw"], obs["hh"],
                    obs.get("theta", 0.0),
                    fc=_MPPI_OBS_FACE, ec=_MPPI_OBS_EDGE, zorder=6)
            else:
                r = obs.get("radius", 1.0)
                patch = plt.Circle(tuple(c), r,
                                   fc=_MPPI_OBS_FACE, ec=_MPPI_OBS_EDGE,
                                   lw=2, alpha=0.8, zorder=6)
            ax.add_patch(patch)
            obs_patches.append(patch)
    else:
        _draw_obstacles(ax, scenario.get("obstacles", []),
                        color=_MPPI_OBS_FACE, ec=_MPPI_OBS_EDGE, alpha=0.8)

    # ── Goal marker ──────────────────────────────────────────────────
    goal = scenario.get("goal", [0, 0, 0])
    goal_marker, = ax.plot([goal[0]], [goal[1]], "x", color=_GOAL_COL,
                           ms=14, mew=3, zorder=10, label="Goal")

    # ── Ego vehicle rectangle patch ──────────────────────────────────
    x0 = sim_result.trajectory[0]
    corners = _ego_rect_corners(x0[0], x0[1], x0[3], cfg)
    ego_patch = plt.Polygon(corners, closed=True,
                            fc=_MPPI_AGENT, ec="darkblue",
                            lw=2, alpha=0.8, zorder=8)
    ax.add_patch(ego_patch)

    # ── Trajectory trail ─────────────────────────────────────────────
    trail_line, = ax.plot([], [], "-", color=_MPPI_AGENT, lw=1.5,
                          alpha=0.5, zorder=7)

    # ── Planned path ─────────────────────────────────────────────────
    planned_line, = ax.plot([], [], "--", color=_MPPI_PLANNED, lw=2,
                            label="Planned", zorder=4)

    # ── MPPI sample lines ────────────────────────────────────────────
    num_samples = len(sim_result.mppi_samples[0])
    sample_lines = [
        ax.plot([], [], "-", color=_MPPI_SAMPLES, lw=0.8, alpha=0.12, zorder=3)[0]
        for _ in range(num_samples)
    ]

    ax.legend(loc="upper left")

    # ── Animation callbacks ──────────────────────────────────────────
    all_artists = ([ego_patch, trail_line, planned_line, goal_marker]
                   + sample_lines + obs_patches)

    def init():
        planned_line.set_data([], [])
        trail_line.set_data([], [])
        for line in sample_lines:
            line.set_data([], [])
        return all_artists

    def update(frame):
        ax.set_title(f"Step {frame} | MPPI — 5-State Bicycle + MSDE")

        # ── Update ego rectangle ─────────────────────────────────────
        px, py, v, theta, delta = sim_result.trajectory[frame]
        corners = _ego_rect_corners(px, py, theta, cfg)
        ego_patch.set_xy(corners)

        # ── Dynamic Axis Limits (Follow Ego) ─────────────────────────
        ax.set_xlim(px - 25.0, px + 25.0)

        # ── Trajectory trail ─────────────────────────────────────────
        trail = sim_result.trajectory[:frame + 1, :2]
        trail_line.set_data(trail[:, 0], trail[:, 1])

        # ── Update obstacles ─────────────────────────────────────────
        if has_dynamic_obs and frame < len(sim_result.obstacle_frames):
            for i, obs in enumerate(sim_result.obstacle_frames[frame]):
                if i >= len(obs_patches):
                    break
                c = obs["center"]
                if obs.get("type") == "rect":
                    new_corners = np.zeros((4, 2))
                    hw, hh = obs["hw"], obs["hh"]
                    th = obs.get("theta", 0.0)
                    co, si = np.cos(th), np.sin(th)
                    body = np.array([[-hw, -hh], [hw, -hh],
                                     [hw, hh], [-hw, hh]])
                    R = np.array([[co, -si], [si, co]])
                    new_corners = (R @ body.T).T + np.array(c)
                    obs_patches[i].set_xy(new_corners)
                else:
                    obs_patches[i].set_center(tuple(c))

        # ── Update goal ──────────────────────────────────────────────
        if has_dynamic_goal and frame < len(sim_result.goal_frames):
            gx, gy = sim_result.goal_frames[frame]
            goal_marker.set_data([gx], [gy])

        # ── Planned path ─────────────────────────────────────────────
        if frame < len(sim_result.planned_trajs):
            planned_xy = sim_result.planned_trajs[frame]
            planned_line.set_data(planned_xy[:, 0], planned_xy[:, 1])

        # ── Elite samples ────────────────────────────────────────────
        if frame < len(sim_result.mppi_samples):
            samples = sim_result.mppi_samples[frame]
            for i, line in enumerate(sample_lines):
                if i < len(samples):
                    line.set_data(samples[i][:, 0], samples[i][:, 1])
                else:
                    line.set_data([], [])

        return all_artists

    # ── Create and save animation ────────────────────────────────────
    num_frames = len(sim_result.trajectory)
    ani = animation.FuncAnimation(fig, update, frames=num_frames,
                                  init_func=init, blit=True, interval=100)
    try:
        ani.save(save_path, writer='pillow', fps=10)
        print(f"  → Saved MPPI Animation to {save_path}")
    except Exception as e:
        print(f"Failed to save GIF: {e}. Attempting mp4...")
        ani.save(save_path.replace('.gif', '.mp4'), writer='ffmpeg', fps=10)

    plt.close(fig)


