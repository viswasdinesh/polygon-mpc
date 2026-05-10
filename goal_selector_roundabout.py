"""
goal_selector_roundabout.py
============================
Corridor goal selector for MPPI on highway-env's roundabout-v0.

BUG HISTORY — all four bugs that caused the ego to drive into the centre:
---------------------------------------------------------------------------
Bug 1 (original): exit_lon=1e9 on every segment → _maybe_advance() never fired
                  → selector permanently stuck on seg 0 (south approach straight).

Bug 2 (original): Duplicate nx→ne segment before nx→nxs caused a goal teleport
                  at the exit, snapping steering off-lane.

Bug 3 (original): segment_changed property mutated _prev_seg on read — a
                  consume-once side-effect hidden inside a property getter.

Bug 4 (THIS FIX): |lat| > 6.0 lateral-exceedance check in _maybe_advance()
                  cascaded through ALL ring arcs the instant the ego was on the
                  approach road ~6 m outside the ring.

                  From ego position [2, 26] on the approach, every CircularLane
                  in the ring has |lat| ≈ 6.1 m (ego is 6 m past the outer ring
                  edge). The while loop fired on se→ex, then ex→ee, then ee→nx,
                  and landed on nx→nxs (north exit) as the "current" segment
                  while the ego was still driving down the entry road.
                  MPPI chased the north-exit goal by going straight through the
                  centre island — exactly what the screenshots show.

  Fix: REMOVED the lateral exceedance check from _maybe_advance entirely.
       Two clean advancement signals only:
         (a) lon >= lane.length - 1.0   — ego reached the geometric end of the arc.
         (b) ego.lane_index matches a later route segment — highway-env's lane
             tracker already moved the ego forward; snap to that segment.

Public API
----------
    selector = RoundaboutGoalSelector(route_cfg)
    goal     = selector.get_goal(ego_x, ego_y, road, ego_lane_index)
    label    = selector.current_label
    idx      = selector.segment_index
    changed  = selector.pop_segment_changed()   # consume-once (Bug 3 fix)
    selector.reset()
    selector.status(ego_x, ego_y, road)
"""

from __future__ import annotations
import warnings
import numpy as np


# ── Lane helpers ──────────────────────────────────────────────────────────────

def _get_lane(road, from_node: str, to_node: str, lane_index: int):
    try:
        lanes = road.network.graph[from_node][to_node]
        if lane_index < len(lanes):
            return lanes[lane_index]
    except KeyError:
        pass
    return None


def _project(lane, ego_x: float, ego_y: float):
    try:
        lon, lat = lane.local_coordinates(np.array([ego_x, ego_y]))
        return float(lon), float(lat)
    except Exception:
        return 0.0, 0.0


def _lane_length(lane) -> float:
    try:
        if hasattr(lane, "length") and lane.length < 1e8:
            return float(lane.length)
    except Exception:
        pass
    return 1e9


def _goal_world(lane, goal_lon: float):
    goal_lon = float(np.clip(goal_lon, 0.0, _lane_length(lane) - 0.5))
    try:
        pos     = lane.position(goal_lon, 0.0)
        heading = lane.heading_at(goal_lon)
        return float(pos[0]), float(pos[1]), float(heading)
    except Exception:
        return 0.0, 0.0, 0.0


# ── Selector ──────────────────────────────────────────────────────────────────

class RoundaboutGoalSelector:
    """Walks a named-edge route and returns the MPPI goal each step.

    Parameters
    ----------
    route_cfg : list[dict]
        Each entry must have: from_node, to_node, lane_index, speed, lookahead, label.
        exit_lon is accepted but ignored (advancement is geometry-driven).
    """

    def __init__(self, route_cfg: list[dict]):
        if not route_cfg:
            raise ValueError("route_cfg must have at least one segment.")
        self._route       = route_cfg
        self._seg_idx     = 0
        self._seg_changed = False

        # Lookup: (from_node, to_node, lane_index) -> route index
        # Used for fast-advance when ego.lane_index already matches a later segment.
        self._edge_to_idx: dict[tuple, int] = {}
        seen: set[tuple] = set()
        for i, seg in enumerate(route_cfg):
            key = (seg["from_node"], seg["to_node"], int(seg["lane_index"]))
            if key in seen:
                warnings.warn(
                    f"Duplicate edge {key} at route index {i}. "
                    "Remove the duplicate to avoid goal teleports.",
                    stacklevel=2,
                )
            seen.add(key)
            self._edge_to_idx[key] = i

    # ── Properties ────────────────────────────────────────────────────────────

    @property
    def current_segment(self) -> dict:
        return self._route[self._seg_idx]

    @property
    def current_label(self) -> str:
        return self.current_segment.get("label", f"seg{self._seg_idx}")

    @property
    def segment_index(self) -> int:
        return self._seg_idx

    def pop_segment_changed(self) -> bool:
        """True once after each segment advance. Bug 3 fix: explicit consume-once."""
        v = self._seg_changed
        self._seg_changed = False
        return v

    # ── Main API ──────────────────────────────────────────────────────────────

    def get_goal(
        self,
        ego_x: float,
        ego_y: float,
        road,
        ego_lane_index=None,
    ) -> np.ndarray:
        """Return goal [gx, gy, gv, g_theta] for this timestep.

        Parameters
        ----------
        ego_lane_index : tuple or None
            Pass ego.lane_index so the selector can fast-advance when highway-env's
            lane tracker has already moved the ego to a later route segment.
        """
        # 1. Fast-advance via ego.lane_index
        if ego_lane_index is not None:
            later = self._edge_to_idx.get(tuple(ego_lane_index))
            if later is not None and later > self._seg_idx:
                self._seg_idx     = later
                self._seg_changed = True

        # 2. End-of-arc advance (no lateral check — Bug 4 fix)
        self._advance_by_arc_end(ego_x, ego_y, road)

        # 3. Fetch lane and place goal
        seg  = self.current_segment
        lane = _get_lane(road, seg["from_node"], seg["to_node"],
                         int(seg["lane_index"]))

        if lane is None:
            if self._seg_idx < len(self._route) - 1:
                self._seg_idx     += 1
                self._seg_changed  = True
            seg  = self.current_segment
            lane = _get_lane(road, seg["from_node"], seg["to_node"],
                             int(seg["lane_index"]))

        if lane is None:
            return np.array([ego_x, ego_y, float(seg["speed"]), 0.0])

        lon, _   = _project(lane, ego_x, ego_y)
        goal_lon = lon + float(seg["lookahead"])
        gx, gy, gth = _goal_world(lane, goal_lon)
        return np.array([gx, gy, float(seg["speed"]), gth], dtype=np.float64)

    # ── Advancement ───────────────────────────────────────────────────────────

    def _advance_by_arc_end(self, ego_x: float, ego_y: float, road):
        """Advance the segment pointer when lon >= lane.length - 1.0.

        Bug 4 fix: lateral exceedance check (|lat| > 6.0) has been REMOVED.

        Why it broke: from the approach road, the ego is ~6 m outside the ring
        radius (ring outer edge at r=24 m, ego at r≈26 m). Every CircularLane
        in the ring therefore has |lat| ≈ 6.1 m. The while loop fired on
        se→ex, ex→ee, ee→nx in a single call and landed on nx→nxs (north exit)
        as the active segment while the ego was still on the approach straight.
        MPPI then drove straight through the centre island chasing that goal.
        """
        while self._seg_idx < len(self._route) - 1:
            seg  = self.current_segment
            lane = _get_lane(road, seg["from_node"], seg["to_node"],
                             int(seg["lane_index"]))

            if lane is None:
                self._seg_idx     += 1
                self._seg_changed  = True
                continue

            lon, _ = _project(lane, ego_x, ego_y)
            if lon >= _lane_length(lane) - 1.0:
                self._seg_idx     += 1
                self._seg_changed  = True
                continue

            break

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def reset(self):
        self._seg_idx     = 0
        self._seg_changed = False

    # ── Diagnostics ───────────────────────────────────────────────────────────

    def status(self, ego_x: float, ego_y: float, road=None) -> str:
        seg = self.current_segment
        nxt = (self._route[self._seg_idx + 1]
               if self._seg_idx + 1 < len(self._route) else None)
        nxt_str = f" → next: '{nxt['label']}'" if nxt else " (final)"
        lon_str = ""
        if road is not None:
            lane = _get_lane(road, seg["from_node"], seg["to_node"],
                             int(seg["lane_index"]))
            if lane is not None:
                lon, lat = _project(lane, ego_x, ego_y)
                lon_str  = f" lon={lon:.1f}/{_lane_length(lane):.1f}m lat={lat:.2f}m"
        return (
            f"[seg {self._seg_idx}] '{self.current_label}' | "
            f"edge=({seg['from_node']}→{seg['to_node']}) "
            f"lane={seg['lane_index']} spd={seg['speed']} m/s"
            f"{lon_str}{nxt_str}"
        )