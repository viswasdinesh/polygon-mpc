"""
goal_selector.py — Corridor-based goal projection for MPPI on highway-env.

How it works
------------
1.  A *route* is a list of segments loaded from config.yaml.  Each segment
    specifies a target lane, speed, and lookahead distance.

2.  Every step, CorridorGoalSelector.get_goal() is called with the current
    ego position and the live highway-env road object.

3.  The selector:
      a.  Checks whether the ego has passed the current segment's exit_x
          threshold and advances the segment pointer if so.
      b.  Queries highway-env's road network for the *exact* lane-centre
          position `lookahead` metres ahead of the ego along the target lane.
      c.  Returns a goal array  [gx, gy, gv, g_theta]  that MPPI consumes
          directly — no magic numbers baked into the main loop.

Why this fixes corner-cutting
------------------------------
Previously the goal was `(ego_x + 20, fixed_y)`, which ignores the actual
lane geometry.  On a straight highway this is fine, but MPPI will optimise
a diagonal path to the goal instead of following the lane centre.

By projecting the goal *onto the lane centre line* at a fixed arc-length
lookahead, the lateral cost `w_lat * (y - goal_y)²` always pulls the vehicle
back to the true lane centre — even mid lane-change, it converges to the
target lane smoothly rather than cutting diagonally.

Public API
----------
    selector = CorridorGoalSelector(route_cfg)
    goal     = selector.get_goal(ego_x, ego_y, road)   # → np.ndarray [4]
    label    = selector.current_label                   # → str
    seg      = selector.current_segment                 # → dict
"""

from __future__ import annotations
import math
import numpy as np


# ──────────────────────────────────────────────────────────────────────
# Internal helpers
# ──────────────────────────────────────────────────────────────────────

def _lane_centre_at(road, lane_id: int, ego_x: float, lookahead: float):
    """Return the world-frame position and heading of a point `lookahead`
    metres ahead of `ego_x` along the centre of `lane_id`.

    highway-env road network stores lanes as AbstractLane objects accessible
    via  road.network.graph[from_node][to_node][lane_index].

    For the standard highway-v0 straight road the network has a single edge
    "0" → "1" with `lanes_count` parallel lanes.  We iterate over all edges
    to find the ones that contain our target lane index.

    Returns
    -------
    (x, y, heading)  in world frame.  Heading is 0.0 on a straight road.
    """
    # Walk the road network to find a lane matching lane_id
    # highway-env StraightLane: position(longitudinal, lateral) → np.array [x, y]
    target_lane = None
    for _from, to_dict in road.network.graph.items():
        for _to, lanes in to_dict.items():
            if lane_id < len(lanes):
                target_lane = lanes[lane_id]
                break
        if target_lane is not None:
            break

    if target_lane is None:
        # Fallback: lane_id is out of range — clamp to last lane
        for _from, to_dict in road.network.graph.items():
            for _to, lanes in to_dict.items():
                if lanes:
                    target_lane = lanes[-1]
                    break
            if target_lane is not None:
                break

    # Project ego_x onto the lane's longitudinal axis to get current
    # arc-length, then add lookahead.
    # StraightLane.local_coordinates returns (longitudinal, lateral)
    ego_pos_world = np.array([ego_x, 0.0])   # rough guess for projection
    try:
        lon, _ = target_lane.local_coordinates(ego_pos_world)
    except Exception:
        lon = ego_x

    goal_lon = lon + lookahead

    # Clamp to lane length if finite
    try:
        if target_lane.length < 1e8:
            goal_lon = min(goal_lon, target_lane.length - 1.0)
    except Exception:
        pass

    # World-frame position of goal point on lane centre (lateral = 0)
    try:
        goal_pos = target_lane.position(goal_lon, 0.0)
        heading  = target_lane.heading_at(goal_lon)
    except Exception:
        # Ultimate fallback
        goal_pos = np.array([ego_x + lookahead, lane_id * 4.0 + 2.0])
        heading  = 0.0

    return float(goal_pos[0]), float(goal_pos[1]), float(heading)


# ──────────────────────────────────────────────────────────────────────
# Public class
# ──────────────────────────────────────────────────────────────────────

class CorridorGoalSelector:
    """Stateful goal selector that walks a list of route segments.

    Parameters
    ----------
    route_cfg : list[dict]
        Loaded directly from config.yaml's `route` key.  Each dict must have:
          lane_id, speed, exit_x, lookahead, label
    """

    def __init__(self, route_cfg: list[dict]):
        if not route_cfg:
            raise ValueError("route_cfg must contain at least one segment.")
        self._route    = route_cfg
        self._seg_idx  = 0        # current segment pointer
        self._prev_seg = -1       # for change-detection logging

    # ── Segment pointer ───────────────────────────────────────────────

    @property
    def current_segment(self) -> dict:
        return self._route[self._seg_idx]

    @property
    def current_label(self) -> str:
        return self.current_segment.get("label", f"seg{self._seg_idx}")

    @property
    def segment_changed(self) -> bool:
        """True on the first call after a segment transition."""
        changed = self._seg_idx != self._prev_seg
        self._prev_seg = self._seg_idx
        return changed

    # ── Main API ──────────────────────────────────────────────────────

    def get_goal(self, ego_x: float, ego_y: float, road) -> np.ndarray:
        """Compute the MPPI goal for this timestep.

        Advances the segment pointer when the ego passes `exit_x`, then
        projects the lookahead point onto the target lane centre.

        Returns
        -------
        goal : np.ndarray  shape (4,)  →  [gx, gy, gv, g_theta]
        """
        seg = self.current_segment

        # ── Advance segment if ego passed exit threshold ───────────
        while (ego_x >= float(seg["exit_x"]) and
               self._seg_idx < len(self._route) - 1):
            self._seg_idx += 1
            seg = self.current_segment

        # ── Project goal onto lane centre ─────────────────────────
        lane_id   = int(seg["lane_id"])
        lookahead = float(seg["lookahead"])
        speed     = float(seg["speed"])

        gx, gy, g_theta = _lane_centre_at(road, lane_id, ego_x, lookahead)

        return np.array([gx, gy, speed, g_theta], dtype=np.float64)

    def reset(self):
        """Call on env.reset() to restart from the first segment."""
        self._seg_idx = 0
        self._prev_seg = -1

    # ── Diagnostics ───────────────────────────────────────────────────

    def status(self, ego_x: float, ego_y: float) -> str:
        seg = self.current_segment
        next_seg = (self._route[self._seg_idx + 1]
                    if self._seg_idx + 1 < len(self._route) else None)
        next_str = (f" → next: '{next_seg['label']}' at x={next_seg['exit_x']}"
                    if next_seg else " (final segment)")
        dist_to_exit = float(seg["exit_x"]) - ego_x
        return (f"[seg {self._seg_idx}] '{self.current_label}' | "
                f"lane={seg['lane_id']} spd={seg['speed']} m/s | "
                f"exit in {dist_to_exit:.1f} m{next_str}")