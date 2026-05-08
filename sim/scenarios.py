"""
Paper-faithful simulation scenarios (arXiv 2505.04935).

Scenarios
---------
1. reverse_parking   — back into a spot between parked cars (105 starts)
2. parallel_parking  — squeeze into a parallel slot (66 starts)
3. polygon_obstacle  — navigate through polygon obstacles in tight space
4. circle_obstacle   — same layout but with circular (16-gon) obstacles

Also retains the three legacy "circle-approximation-failure" scenarios for
backward compatibility (narrow_corridor, tight_gap, parallel_parking_demo).
"""

import numpy as np


# ======================================================================
# Helpers
# ======================================================================

def _box(cx, cy, hw, hh, theta=0.0):
    """Axis-aligned (or rotated) rectangle as (4,2) open polygon."""
    c, s = np.cos(theta), np.sin(theta)
    R = np.array([[c, -s], [s, c]])
    body = np.array([[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]])
    return (R @ body.T).T + np.array([cx, cy])


def _regular_polygon(cx, cy, r, n=16):
    """Regular n-gon centred at (cx, cy) with circumradius r."""
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.column_stack([cx + r * np.cos(angles),
                            cy + r * np.sin(angles)])


def _circle(cx, cy, r):
    """Return a circular obstacle descriptor for true circle obstacles."""
    return {
        "type": "circle",
        "center": np.array([cx, cy], dtype=float),
        "radius": float(r),
    }


# ======================================================================
# 1.  Reverse Parking  (Paper Fig. 6 left)
# ======================================================================

def reverse_parking(n_starts: int | None = None):
    """Ego vehicle reverses into a parking spot among stationary vehicles.

    Paper: 105 start positions at 0.5 m spacing; goal is the red spot.
    Layout (top-down):
        Parked cars on both sides of the target slot.

    Parameters
    ----------
    n_starts : int or None
        Number of uniformly-spaced start positions.
        None → 105 starts (paper default).
        1   → single representative start.
    """
    # Parked-car dimensions (same as ego)
    car_l, car_w = 4.0, 1.7

    # Parking slot width just fits one car + margin
    slot_w = car_w + 0.6       # 2.3 m total slot width
    slot_depth = car_l + 0.5   # 4.5 m

    # Target slot centre  (vehicle backs in along -Y)
    slot_cx, slot_cy = 0.0, -slot_depth / 2.0

    # Parked cars flanking the slot
    parked_left  = _box(-(slot_w / 2 + car_w / 2 + 0.15), -car_l / 2,
                        car_w / 2, car_l / 2)
    parked_right = _box( (slot_w / 2 + car_w / 2 + 0.15), -car_l / 2,
                         car_w / 2, car_l / 2)

    # Wall behind the slot
    back_wall = _box(0.0, -slot_depth - 0.25, slot_w + car_w + 1.0, 0.25)

    obstacles = [parked_left, parked_right, back_wall]

    # Goal: centred in slot, heading = π/2 (nose up, so it backs into the spot)
    goal = np.array([0.0, slot_cy, 0.0, np.pi / 2, 0.0])

    # Start positions (on the road above the slot)
    if n_starts is not None and n_starts <= 1:
        starts = [np.array([0.0, 3.0, 0.0, np.pi, 0.0])]
    else:
        # Paper default: 105 starts at 0.5m spacing
        n = n_starts if n_starts is not None else 105
        xs = np.linspace(-26.0, 26.0, n)
        starts = [np.array([x, 3.0, 0.0, np.pi, 0.0]) for x in xs]

    return dict(
        name="Reverse Parking",
        obstacles=obstacles,
        start=starts[0],
        goal=goal,
        starts=starts,
    )


# ======================================================================
# 2.  Parallel Parking  (Paper Fig. 6 right)
# ======================================================================

def parallel_parking_mpc(n_starts: int | None = None):
    """Ego vehicle parallel-parks between two stationary vehicles.

    Paper: 66 start positions at 0.2 m spacing.
    """
    car_l, car_w = 4.0, 1.7

    # Two parked cars along the curb (y = 0 is the curb line)
    gap = car_l + 1.4           # length of available space (5.4 m)
    front_car = _box(gap / 2 + car_l / 2 + 0.2, car_w / 2,
                     car_l / 2, car_w / 2)
    rear_car  = _box(-(gap / 2 + car_l / 2 + 0.2), car_w / 2,
                     car_l / 2, car_w / 2)

    # Curb
    curb = _box(0.0, -0.15, gap + car_l + 2.0, 0.15)

    obstacles = [front_car, rear_car, curb]

    # Goal: centred in the gap
    goal = np.array([-1.0, car_w/2, 0.0, 0.0, 0.0])

    # Start positions (in the lane beside the gap)
    lane_y = car_w + 1.0       # ~2.7 m from curb
    if n_starts is not None and n_starts <= 1:
        starts = [np.array([-6.0, lane_y, 0.0, 0.0, 0.0])]
    else:
        # Paper default: 66 starts at 0.2m spacing
        n = n_starts if n_starts is not None else 66
        xs = np.linspace(-6.5, 6.5, n)
        starts = [np.array([x, lane_y, 0.0, 0.0, 0.0]) for x in xs]

    return dict(
        name="Parallel Parking",
        obstacles=obstacles,
        start=starts[0],
        goal=goal,
        starts=starts,
    )


# ======================================================================
# 3.  Polygon Obstacle Avoidance  (Paper Fig. 7 bottom-left)
# ======================================================================

def polygon_obstacle():
    """Navigate through a tight course with polygon-shaped obstacles.

    Staggered rectangular obstacles force the vehicle to weave
    left-right through a chicane.  Clearances are tight but feasible
    for the 1.7 m wide rectangle.
    """
    # Obstacles alternate above / below the path
    obs1 = _box( 2.0,  2.0, 1.2, 0.8)
    obs2 = _box( 6.0, -2.5, 0.8, 1.2)
    obs3 = _box(12.0,  1.0, 1.0, 1.0, theta=np.pi / 6)

    # Corridor walls at +/- 4 m
    wall_top = _box(6.0,  4.25, 10.0, 0.25)
    wall_bot = _box(6.0, -4.25, 10.0, 0.25)

    obstacles = [obs1, obs2, obs3, wall_top, wall_bot]

    start = np.array([-4.0, 0.0, 0.0, 0.0, 0.0])
    goal  = np.array([15.0, -0.3, 0.0, 0.0, 0.0])

    return dict(
        name="Polygon Obstacle Avoidance",
        obstacles=obstacles,
        start=start,
        goal=goal,
        starts=[start],
    )


# ======================================================================
# 4.  Circle Obstacle Avoidance  (Paper Fig. 7 bottom-right)
# ======================================================================

def circle_obstacle():
    """Same chicane layout but with true circular obstacles.

    This matches the paper's circular-obstacle scenario, using actual circle
    primitives instead of polygon approximations.
    """
    obs1 = _circle(2.0,  2.0, 0.5)
    obs2 = _circle(6.0, -2.5, 0.4)
    obs3 = _circle(12.0, 1.5, 0.8)

    # Corridor walls remain polygonal
    wall_top = _box(6.0,  4.25, 10.0, 0.25)
    wall_bot = _box(6.0, -4.25, 10.0, 0.25)

    obstacles = [obs1, obs2, obs3, wall_top, wall_bot]

    start = np.array([-4.0, 0.0, 0.0, 0.0, 0.0])
    goal  = np.array([14.0, 0.0, 0.0, 0.0, 0.0])

    return dict(
        name="Circle Obstacle Avoidance",
        obstacles=obstacles,
        start=start,
        goal=goal,
        starts=[start],
    )


# ======================================================================
# Registry — all MPC scenarios
# ======================================================================

ALL_MPC_SCENARIOS = {
    "reverse_parking":  reverse_parking,
    "parallel_parking": parallel_parking_mpc,
    "polygon_obstacle": polygon_obstacle,
    "circle_obstacle":  circle_obstacle,
}


# ======================================================================
# Legacy demo scenarios (circle-approximation failure)
# ======================================================================

def narrow_corridor(gap: float = 2.2):
    """Two long parallel walls with a gap barely wider than the vehicle."""
    wall_len, wall_thick = 16.0, 0.5
    half_gap = gap / 2.0
    top_wall = _box(8.0,  half_gap + wall_thick / 2, wall_len / 2, wall_thick / 2)
    bot_wall = _box(8.0, -half_gap - wall_thick / 2, wall_len / 2, wall_thick / 2)
    start = np.array([1.0, 0.0, 0.0, 0.0, 0.0])
    goal  = np.array([15.0, 0.0, 0.0, 0.0, 0.0])
    xs = np.linspace(1.0, 15.0, 60)
    waypoints = np.column_stack([xs, np.zeros_like(xs), np.zeros_like(xs)])
    return dict(name="Narrow Corridor", walls=[top_wall, bot_wall],
                start=start, goal=goal, waypoints=waypoints)


def tight_gap(gap: float = 2.2):
    """Two large square obstacles leaving a gap."""
    obs_size = 3.0
    half_gap = gap / 2.0
    left_obs  = _box(0.0,  half_gap + obs_size / 2, obs_size / 2, obs_size / 2)
    right_obs = _box(0.0, -half_gap - obs_size / 2, obs_size / 2, obs_size / 2)
    start = np.array([-8.0, 0.0, 0.0, 0.0, 0.0])
    goal  = np.array([ 8.0, 0.0, 0.0, 0.0, 0.0])
    xs = np.linspace(-8.0, 8.0, 60)
    waypoints = np.column_stack([xs, np.zeros_like(xs), np.zeros_like(xs)])
    return dict(name="Tight Gap", walls=[left_obs, right_obs],
                start=start, goal=goal, waypoints=waypoints)


def parallel_parking():
    """Drive beside parked cars (legacy demo)."""
    car_len, car_w = 4.0, 1.7
    parked1 = _box(-5.0, 0.0, car_len / 2, car_w / 2)
    parked2 = _box( 0.0, 0.0, car_len / 2, car_w / 2)
    parked3 = _box( 5.0, 0.0, car_len / 2, car_w / 2)
    lane_y = car_w / 2 + 0.85 + 0.30
    curb_y = lane_y + car_w / 2 + 0.5 + 0.25
    curb   = _box(0.0, curb_y, 12.0, 0.25)
    start = np.array([-10.0, lane_y, 0.0, 0.0, 0.0])
    goal  = np.array([ 10.0, lane_y, 0.0, 0.0, 0.0])
    xs = np.linspace(-10.0, 10.0, 60)
    waypoints = np.column_stack([xs, np.full_like(xs, lane_y), np.zeros_like(xs)])
    return dict(name="Driving Beside Parked Cars",
                walls=[parked1, parked2, parked3, curb],
                start=start, goal=goal, waypoints=waypoints)


# ======================================================================
# 5. Dynamic Lane Merge (Moving Parallel Parking)
# ======================================================================

def _dynamic_box(cx, cy, hw, hh, vx, vy, theta=0.0):
    """Return a dynamic rectangular obstacle descriptor."""
    return {
        "type": "dynamic_polygon",
        "initial_center": np.array([cx, cy], dtype=float),
        "hw": float(hw),
        "hh": float(hh),
        "theta": float(theta),
        "velocity": np.array([vx, vy], dtype=float),
    }

def dynamic_lane_merge(n_starts: int | None = None):
    """Ego vehicle merges into a moving gap between two vehicles.

    Scenario: A "moving parallel parking" situation where the ego vehicle 
    is in the right lane and must merge into a gap between two vehicles 
    in the left lane. Both obstacle vehicles move at a constant velocity.
    """
    car_l, car_w = 4.0, 1.7
    
    # Lane setup
    lane_width = car_w 
    right_lane_y = 0.0
    left_lane_y = lane_width

    # Dynamics of the moving gap
    merge_velocity = 8.0 # 10 m/s
    gap_size = car_l + 10.0 # 14.0 m gap between cars

    # Obstacles moving in the left lane
    front_car = _dynamic_box(
        cx=gap_size / 2 + car_l / 2, 
        cy=left_lane_y, 
        hw=car_l / 2, 
        hh=car_w / 2, 
        vx=merge_velocity, 
        vy=0.0
    )
    
    rear_car = _dynamic_box(
        cx=-(gap_size / 2 + car_l / 2), 
        cy=left_lane_y, 
        hw=car_l / 2, 
        hh=car_w / 2, 
        vx=merge_velocity, 
        vy=0.0
    )

    # Static boundaries (e.g., road edges) can still be defined using _box
    road_top = _box(0.0, left_lane_y + lane_width, 50.0, 0.25)
    road_bottom = _box(0.0, right_lane_y - lane_width, 50.0, 0.25)

    obstacles = [front_car, rear_car, road_top, road_bottom]

    # Dynamic target reference (the center of the moving gap)
    dynamic_target = {
        "initial_center": np.array([0.0, left_lane_y], dtype=float),
        "velocity": np.array([merge_velocity, 0.0], dtype=float)
    }

    # Start positions (trailing behind in the right lane)
    if n_starts is not None and n_starts <= 1:
        # [x, y, v, theta, delta]
        starts = [np.array([-15.0, right_lane_y, 10.0, 0.0, 0.0])]
    else:
        n = n_starts if n_starts is not None else 20
        xs = np.linspace(-40.0, -25.0, n)
        starts = [np.array([x, right_lane_y, merge_velocity, 0.0, 0.0]) for x in xs]

    return dict(
        name="Dynamic Lane Merge",
        obstacles=obstacles,
        start=starts[-1], 
        dynamic_target=dynamic_target,
        starts=starts,
    )


def dynamic_lane_merge_behind_second(n_starts: int | None = None):
    """Dynamic lane merge starting behind the second dynamic obstacle."""
    base = dynamic_lane_merge(n_starts=None)
    dyn_obstacles = [o for o in base['obstacles']
                     if isinstance(o, dict) and o.get('type') == 'dynamic_polygon']
    second_obs = dyn_obstacles[1] if len(dyn_obstacles) > 1 else dyn_obstacles[0]

    # Start behind the second obstacle by one vehicle length plus margin.
    start_x = float(second_obs['initial_center'][0]) - (
        float(second_obs['hw']) + 4.0 + 2.0
    )
    start = np.array([start_x, 0.0,
                      float(base['dynamic_target']['velocity'][0]),
                      0.0, 0.0])

    return dict(
        name="Dynamic Lane Merge Behind Second Obstacle",
        obstacles=base['obstacles'],
        dynamic_target=base['dynamic_target'],
        start=start,
        starts=[start],
    )
