"""
Patch for roundabout-v0 continuous action handling in reward calculation.

The highway_env roundabout_env.py has a bug where it assumes discrete actions
in the _rewards method, even when continuous actions are configured. This module
patches the RoundaboutEnv class at import time to handle continuous actions.
"""

import numpy as np
from highway_env.envs.roundabout_env import RoundaboutEnv
from highway_env.vehicle.controller import MDPVehicle


# Save the original _rewards method
_original_roundabout_rewards = RoundaboutEnv._rewards


def _patched_roundabout_rewards(self, action):
    """Patched reward method that handles both discrete and continuous actions."""
    # Check if action is discrete (int or scalar) or continuous (array)
    is_discrete = isinstance(action, (int, np.integer)) or (
        isinstance(action, np.ndarray) and action.ndim == 0
    )
    
    rewards = {
        "collision_reward": self.vehicle.crashed,
        "high_speed_reward": MDPVehicle.get_speed_index(self.vehicle)
        / (MDPVehicle.DEFAULT_TARGET_SPEEDS.size - 1),
        "on_road_reward": self.vehicle.on_road,
    }
    
    # Only check lane_change_reward for discrete actions
    if is_discrete:
        rewards["lane_change_reward"] = action in [0, 2]
    else:
        # For continuous actions, skip the discrete-action check
        rewards["lane_change_reward"] = 0.0
    
    return rewards


# Monkey-patch the RoundaboutEnv class at import time
RoundaboutEnv._rewards = _patched_roundabout_rewards
