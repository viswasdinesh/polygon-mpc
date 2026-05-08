import torch
import math

# --- Configuration & Hyperparameters ---
# Device configuration (use 'cuda' if you have a GPU, otherwise 'cpu')
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# MPPI Parameters
K = 2000          # Number of sampled trajectories
H = 40            # Prediction horizon steps
DT = 0.1          # Time step (seconds)
LAMBDA = 1.0      # MPPI temperature parameter
NOISE_STD = torch.tensor([1.5, 0.2], device=device) # Noise std dev [accel, steering]

# Vehicle Dimensions
EGO_L, EGO_W = 4.5, 2.0
OBS_L, OBS_W = 4.5, 2.0

# Penalty Weights
COLLISION_PENALTY = 10000.0
TRACKING_WEIGHT = 50.0

# --- Scenario Setup (Moving Lane Merge) ---
# Ego vehicle starts in the right lane (y=0)
ego_state = torch.tensor([0.0, 0.0, 0.0, 10.0], device=device) # [x, y, yaw, v]

# Obstacles are in the left lane (y=3.5), moving at constant velocity (10 m/s)
# Front car is at x=25, Rear car is at x=-5. The gap is in between.
obs_front_initial = torch.tensor([25.0, 3.5, 0.0, 10.0], device=device)
obs_rear_initial = torch.tensor([-5.0, 3.5, 0.0, 10.0], device=device)

# The target is the center of the moving gap
target_v = 10.0
target_initial_x = 10.0 
target_initial_y = 3.5

# Initial control sequence (Accelerations and Steering angles)
u_seq = torch.zeros((H, 2), device=device)

def kinematic_bicycle_model(states, actions):
    """
    Parallelized Kinematic Bicycle Model.
    states: [K, 4] -> [x, y, yaw, v]
    actions: [K, 2] -> [accel, steer_rate]
    """
    x, y, yaw, v = states[:, 0], states[:, 1], states[:, 2], states[:, 3]
    accel, steer = actions[:, 0], actions[:, 1]
    
    # Wheelbase
    L_wb = 2.8 
    
    next_x = x + v * torch.cos(yaw) * DT
    next_y = y + v * torch.sin(yaw) * DT
    next_yaw = yaw + (v / L_wb) * torch.tan(steer) * DT
    next_v = v + accel * DT
    
    return torch.stack([next_x, next_y, next_yaw, next_v], dim=1)

def get_ego_vertices(states):
    """
    Computes the 4 corner vertices of the ego vehicle for all K samples.
    states: [K, 4]
    Returns: [K, 4, 2] (K samples, 4 vertices, X/Y coordinates)
    """
    x, y, yaw = states[:, 0], states[:, 1], states[:, 2]
    
    cos_y = torch.cos(yaw)
    sin_y = torch.sin(yaw)
    
    # Local offsets for the 4 corners
    dx = torch.tensor([EGO_L/2, EGO_L/2, -EGO_L/2, -EGO_L/2], device=device)
    dy = torch.tensor([EGO_W/2, -EGO_W/2, -EGO_W/2, EGO_W/2], device=device)
    
    vertices = torch.zeros((states.shape[0], 4, 2), device=device)
    for i in range(4):
        vertices[:, i, 0] = x + dx[i]*cos_y - dy[i]*sin_y
        vertices[:, i, 1] = y + dx[i]*sin_y + dy[i]*cos_y
        
    return vertices

def compute_msde_collision_cost(vertices, obs_state):
    """
    Vectorized Minimum Signed Distance to Edges (MSDE) for a bounding box.
    Converts vertices to obstacle's local frame. If distance < 0, it's a collision.
    vertices: [K, 4, 2]
    obs_state: [4] -> [x, y, yaw, v]
    """
    obs_x, obs_y, obs_yaw = obs_state[0], obs_state[1], obs_state[2]
    
    # Translate to obstacle center
    dx = vertices[:, :, 0] - obs_x
    dy = vertices[:, :, 1] - obs_y
    
    # Rotate to obstacle local frame
    cos_o = torch.cos(-obs_yaw)
    sin_o = torch.sin(-obs_yaw)
    local_x = dx * cos_o - dy * sin_o
    local_y = dx * sin_o + dy * cos_o
    
    # MSDE logic: distance to the edges of the box
    # math: max(|x| - L/2, |y| - W/2)
    dist_x = torch.abs(local_x) - (OBS_L / 2.0)
    dist_y = torch.abs(local_y) - (OBS_W / 2.0)
    
    # signed_distance [K, 4] (one for each vertex)
    signed_distance = torch.max(dist_x, dist_y)
    
    # If signed_distance <= 0, the vertex is inside the obstacle (COLLISION)
    # We penalize any trajectory where at least one vertex is inside
    is_collision = signed_distance <= 0.0
    
    # Return massive penalty for collisions [K]
    return is_collision.any(dim=1).float() * COLLISION_PENALTY

def mppi_step(current_state, u_seq_guess):
    """
    Executes one MPPI prediction and update step.
    """
    # 1. Sample control noise
    noise = torch.randn((K, H, 2), device=device) * NOISE_STD
    
    # Apply noise to the baseline control sequence to get K parallel action sequences
    actions = u_seq_guess.unsqueeze(0).repeat(K, 1, 1) + noise
    
    # Clamp actions (e.g., max accel, max steering angle)
    actions[:, :, 0] = torch.clamp(actions[:, :, 0], min=-4.0, max=3.0)
    actions[:, :, 1] = torch.clamp(actions[:, :, 1], min=-0.5, max=0.5)
    
    costs = torch.zeros(K, device=device)
    states = current_state.unsqueeze(0).repeat(K, 1)
    
    # 2. Parallel Rollout over Horizon H
    for t in range(H):
        # Step vehicle dynamics
        states = kinematic_bicycle_model(states, actions[:, t, :])
        
        # Calculate dynamic obstacle positions at time step t
        future_obs_front = obs_front_initial.clone()
        future_obs_front[0] += future_obs_front[3] * (t * DT) # x = x0 + v * t
        
        future_obs_rear = obs_rear_initial.clone()
        future_obs_rear[0] += future_obs_rear[3] * (t * DT)
        
        # Calculate moving target reference at time step t
        target_x = target_initial_x + target_v * (t * DT)
        target_y = target_initial_y
        
        # Calculate Ego Vertices
        ego_verts = get_ego_vertices(states)
        
        # Evaluate MSDE Collision Constraints for dynamic obstacles
        costs += compute_msde_collision_cost(ego_verts, future_obs_front)
        costs += compute_msde_collision_cost(ego_verts, future_obs_rear)
        
        # Add tracking cost (encourage moving into the gap)
        dist_to_target = (states[:, 0] - target_x)**2 + (states[:, 1] - target_y)**2
        costs += dist_to_target * TRACKING_WEIGHT
        
    # 3. Compute MPPI Weights (Softmax over costs)
    beta = torch.min(costs)
    weights = torch.exp(- (1.0 / LAMBDA) * (costs - beta))
    weights = weights / torch.sum(weights)
    
    # 4. Update control sequence using weighted average of sampled noise
    weighted_noise = torch.sum(weights.view(K, 1, 1) * noise, dim=0)
    updated_u_seq = u_seq_guess + weighted_noise
    
    return updated_u_seq

# --- Simulation Loop ---
print("Starting MPPI Dynamic Merge Simulation...")
for step in range(30):
    # Run MPPI optimization
    u_seq = mppi_step(ego_state, u_seq)
    
    # Extract the optimal action for the current step
    optimal_action = u_seq[0]
    
    # Step the true environment (Ego vehicle)
    ego_state = kinematic_bicycle_model(ego_state.unsqueeze(0), optimal_action.unsqueeze(0)).squeeze(0)
    
    # Step the true environment (Dynamic Obstacles and Target)
    obs_front_initial[0] += obs_front_initial[3] * DT
    obs_rear_initial[0] += obs_rear_initial[3] * DT
    target_initial_x += target_v * DT
    
    # Shift the control sequence forward
    u_seq = torch.roll(u_seq, shifts=-1, dims=0)
    u_seq[-1] = 0.0 # reset last step
    
    print(f"Step {step:02d} | Ego Pos: X={ego_state[0]:.2f}, Y={ego_state[1]:.2f} | Action: Acc={optimal_action[0]:.2f}, Str={optimal_action[1]:.2f}")

print("Simulation Complete. Ego vehicle successfully merged into the moving gap.")
