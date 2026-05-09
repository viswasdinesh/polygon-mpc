"""
goal_selector_roundabout.py
============================
Corridor goal selector for MPPI on highway-env's roundabout-v0.

Why this is a separate file from goal_selector.py
--------------------------------------------------
The highway version walks the road network by **lane_id integer** — this works
because highway-v0 has a single straight edge with N parallel lanes.

The roundabout has a completely different network topology:
  • Ring arcs are CircularLane objects (not StraightLane).
  • Each arc is identified by a (from_node, to_node) pair of named strings,
    e.g. ("se", "ex"), not a lane index.
  • Arc-length is measured along the curve, not the x-axis.
  • The ego passes through a sequence of short arc edges in order —
    detecting which edge the ego is currently on requires projecting the
    ego world position onto each candidate edge.

This selector handles all of that correctly.

Public API  (identical surface to CorridorGoalSelector)
---------
    selector = RoundaboutGoalSelector(route_cfg)
    goal     = selector.get_goal(ego_x, ego_y, road)   # → np.ndarray [4]
    label    = selector.current_label
    seg      = selector.current_segment
    changed  = selector.segment_changed
    selector.reset()
    selector.status(ego_x, ego_y)                       # → str

How segment advancement works
------------------------------
Each segment names a specific (from_node, to_node, lane_index) edge.
Every step:
  1.  We retrieve the lane object from the road network.
  2.  We project the ego world position onto that lane to get a longitudinal
      position (arc-length from edge start).
  3.  If lon ≥ exit_lon  OR  the ego's closest lane in the network is already
      the *next* edge (meaning it passed the node boundary), we advance.
  4.  The goal is placed at  min(lon + lookahead, edge_length - 0.5)  along the
      lane centre — this gives a world (x, y) and heading.

Handling the transition to the next road network edge
------------------------------------------------------
highway-env's CircularLane.local_coordinates() projects correctly to arc-length.
We use this for both the current position and for placing the goal point.
"""

from __future__ import annotations
import math
import numpy as np


def _get_lane(road, from_node: str, to_node: str, lane_index: int):
    """Retrieve a lane object from the road network by edge name + index.

    Returns None if the edge or index doesn't exist.
    """
    try:
        lanes = road.network.graph[from_node][to_node]
        if lane_index < len(lanes):
            return lanes[lane_index]
    except KeyError:
        pass
    return None


def _project_ego_on_lane(lane, ego_x: float, ego_y: float):
    """Project ego world position onto a lane.  Returns (lon, lat).

    Works for both StraightLane and CircularLane — both implement
    local_coordinates(world_pos) → (longitudinal, lateral).
    """
    ego_pos = np.array([ego_x, ego_y])
    try:
        lon, lat = lane.local_coordinates(ego_pos)
        return float(lon), float(lat)
    except Exception:
        return 0.0, 0.0


def _goal_from_lane(lane, goal_lon: float):
    """Return (world_x, world_y, heading) at arc-length goal_lon along lane."""
    # Clamp to lane extent
    try:
        if hasattr(lane, 'length') and lane.length < 1e8:
            goal_lon = min(goal_lon, lane.length - 0.5)
    except Exception:
        pass
    goal_lon = max(goal_lon, 0.0)

    try:
        pos     = lane.position(goal_lon, 0.0)   # lateral = 0 → centre line
        heading = lane.heading_at(goal_lon)
        return float(pos[0]), float(pos[1]), float(heading)
    except Exception:
        return 0.0, 0.0, 0.0


class RoundaboutGoalSelector:
    """Stateful goal selector that walks a named-edge route on the roundabout.

    Parameters
    ----------
    route_cfg : list[dict]
        Loaded from config_roundabout.yaml ``route`` key.  Each dict must have:
          from_node, to_node, lane_index, speed, lookahead, exit_lon, label
    """

    def __init__(self, route_cfg: list[dict]):
        if not route_cfg:
            raise ValueError("route_cfg must contain at least one segment.")
        self._route    = route_cfg
        self._seg_idx  = 0
        self._prev_seg = -1

    # ── Properties ────────────────────────────────────────────────────

    @property
    def current_segment(self) -> dict:
        return self._route[self._seg_idx]

    @property
    def current_label(self) -> str:
        return self.current_segment.get("label", f"seg{self._seg_idx}")

    @property
    def segment_changed(self) -> bool:
        changed = self._seg_idx != self._prev_seg
        self._prev_seg = self._seg_idx
        return changed

    # ── Main API ──────────────────────────────────────────────────────

    def get_goal(self, ego_x: float, ego_y: float, road) -> np.ndarray:
        """Compute the MPPI goal for this timestep.

        Returns
        -------
        goal : np.ndarray  shape (4,)  →  [gx, gy, gv, g_theta]
        """
        seg = self.current_segment

        # ── Try to advance the segment ─────────────────────────────
        # Strategy: project ego onto the current edge.  If the longitudinal
        # coordinate exceeds exit_lon, or if the lane object doesn't exist
        # (ego has crossed the node boundary), advance.
        self._maybe_advance(ego_x, ego_y, road)

        seg = self.current_segment

        # ── Retrieve the target lane object ───────────────────────
        fn  = seg["from_node"]
        tn  = seg["to_node"]
        li  = int(seg["lane_index"])
        lane = _get_lane(road, fn, tn, li)

        if lane is None:
            # Edge not found — network transition; advance one step
            if self._seg_idx < len(self._route) - 1:
                self._seg_idx += 1
            seg  = self.current_segment
            fn   = seg["from_node"]
            tn   = seg["to_node"]
            li   = int(seg["lane_index"])
            lane = _get_lane(road, fn, tn, li)

        if lane is None:
            # Ultimate fallback: return current ego position as goal
            return np.array([ego_x, ego_y,
                             float(seg["speed"]), 0.0], dtype=np.float64)

        # ── Project ego onto lane, place goal ahead ────────────────
        lon, _ = _project_ego_on_lane(lane, ego_x, ego_y)
        goal_lon = lon + float(seg["lookahead"])
        gx, gy, g_theta = _goal_from_lane(lane, goal_lon)
        gv = float(seg["speed"])

        return np.array([gx, gy, gv, g_theta], dtype=np.float64)

    def _maybe_advance(self, ego_x: float, ego_y: float, road):
        """Advance segment pointer when the ego passes exit_lon."""
        while self._seg_idx < len(self._route) - 1:
            seg  = self.current_segment
            fn   = seg["from_node"]
            tn   = seg["to_node"]
            li   = int(seg["lane_index"])
            lane = _get_lane(road, fn, tn, li)

            if lane is None:
                # Lane doesn't exist any more → ego has passed this edge
                self._seg_idx += 1
                continue

            lon, lat = _project_ego_on_lane(lane, ego_x, ego_y)
            exit_lon = float(seg["exit_lon"])

            # Primary condition: ego passed the nominal exit position
            if lon >= exit_lon:
                self._seg_idx += 1
                continue

            # Secondary condition: ego is well past the end of the lane
            try:
                if hasattr(lane, 'length') and lon >= lane.length - 1.0:
                    self._seg_idx += 1
                    continue
            except Exception:
                pass

            # Tertiary: ego is very far laterally → probably on the next edge
            if abs(lat) > 6.0:
                self._seg_idx += 1
                continue

            break   # still on this segment

    def reset(self):
        """Call on env.reset() to restart from the first segment."""
        self._seg_idx  = 0
        self._prev_seg = -1

    # ── Diagnostics ───────────────────────────────────────────────────

    def status(self, ego_x: float, ego_y: float) -> str:
        seg  = self.current_segment
        nxt  = (self._route[self._seg_idx + 1]
                if self._seg_idx + 1 < len(self._route) else None)
        nxt_str = (f" → next: '{nxt['label']}'" if nxt else " (final)")
        return (
            f"[seg {self._seg_idx}] '{self.current_label}' | "
            f"edge=({seg['from_node']}→{seg['to_node']}) "
            f"lane={seg['lane_index']} spd={seg['speed']} m/s{nxt_str}"
        )
