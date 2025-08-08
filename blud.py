import numpy as np
import random
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from collections import deque
from flask import Flask, request, jsonify
import math
import gc
import time
import psutil
import os
import threading
from torch.amp import autocast, GradScaler

app = Flask(__name__)

# Set device with memory optimization
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Memory management - removed fraction limit for A100
if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True

# Compile for speed on A100
compile_enabled = True if torch.cuda.is_available() and torch.__version__ >= '2.0.0' else False

# Locks for thread safety
model_lock = threading.Lock()
memory_lock = threading.Lock()
traces_lock = threading.Lock()

# Noisy Linear layer for exploration
class NoisyLinear(nn.Module):
    def __init__(self, in_features, out_features, std_init=0.5):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.std_init = std_init
        self.weight_mu = nn.Parameter(torch.empty(out_features, in_features))
        self.weight_sigma = nn.Parameter(torch.empty(out_features, in_features))
        self.bias_mu = nn.Parameter(torch.empty(out_features))
        self.bias_sigma = nn.Parameter(torch.empty(out_features))
        self.reset_parameters()

    def reset_parameters(self):
        mu_range = 1 / math.sqrt(self.in_features)
        self.weight_mu.data.uniform_(-mu_range, mu_range)
        self.weight_sigma.data.fill_(self.std_init / math.sqrt(self.in_features))
        self.bias_mu.data.uniform_(-mu_range, mu_range)
        self.bias_sigma.data.fill_(self.std_init / math.sqrt(self.out_features))

    def _scale_noise(self, size):
        x = torch.randn(size, device=self.weight_mu.device)
        return x.sign().mul_(x.abs().sqrt_())

    def forward(self, input):
        if self.training:
            epsilon_weight_out = self._scale_noise(self.out_features)
            epsilon_weight_in = self._scale_noise(self.in_features)
            weight_epsilon = torch.outer(epsilon_weight_out, epsilon_weight_in)
            bias_epsilon = self._scale_noise(self.out_features)
            weight = self.weight_mu + self.weight_sigma * weight_epsilon
            bias = self.bias_mu + self.bias_sigma * bias_epsilon
        else:
            weight = self.weight_mu
            bias = self.bias_mu
        return F.linear(input, weight, bias)

# Optimized neural network with Dueling and Noisy Nets - increased size for A100
class DuelingSARSA(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 512)  # Increased from 128
        self.ln1 = nn.LayerNorm(512)
        self.fc2 = nn.Linear(512, 512)
        self.ln2 = nn.LayerNorm(512)
        
        # Value stream
        self.value_fc = nn.Linear(512, 256)  # Increased from 64
        self.value = NoisyLinear(256, 1)
        
        # Advantage stream
        self.adv_fc = nn.Linear(512, 256)
        self.advantage = NoisyLinear(256, output_dim)
        
        self.residual_projection = nn.Linear(input_dim, 512) if input_dim != 512 else nn.Identity()

        if compile_enabled:
            self.forward = torch.compile(self.forward)

    def forward(self, x):
        identity = self.residual_projection(x)
        x = torch.relu(self.ln1(self.fc1(x)))
        x = x + identity
        x = torch.relu(self.ln2(self.fc2(x)))
        
        # Value
        v = torch.relu(self.value_fc(x))
        v = self.value(v)
        
        # Advantage
        a = torch.relu(self.adv_fc(x))
        a = self.advantage(a)
        
        # Q = V + (A - mean(A))
        q = v + a - a.mean(dim=1, keepdim=True)
        return q

# Optimized hyperparameters - scaled up for A100
input_dim = 11
output_dim = 12
gamma = 0.995
lambda_ = 0.9
learning_rate = 0.0005  # Slightly increased
batch_size = 1024  # Increased from 256
memory_size = 1000000  # Increased from 200000
training_iterations = 5  # Increased from 3
update_frequency = 2
target_update_frequency = 50  # Hard update every 50 steps
n_step = 5  # Increased from 3

# Action mapping
ACTION_MAPPING = {
    0: "left", 1: "right", 2: "forward", 3: "backward",
    4: "rotate-left", 5: "rotate-right", 6: "forward-left",
    7: "forward-right", 8: "backward-left", 9: "rotate-leftBIG",
    10: "rotate-rightBIG", 11: "swing"
}

# Networks
q_network = DuelingSARSA(input_dim, output_dim).to(device)
target_network = DuelingSARSA(input_dim, output_dim).to(device)
target_network.load_state_dict(q_network.state_dict())
target_network.eval()

# Optimizer and scheduler
optimizer = optim.AdamW(q_network.parameters(), lr=learning_rate, weight_decay=1e-5)
scheduler = optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.999)

# Mixed precision scaler
scaler = GradScaler()

# Prioritized Experience Replay with lock
class PrioritizedReplayBuffer:
    def __init__(self, capacity, alpha=0.7):
        self.capacity = capacity
        self.alpha = alpha
        self.buffer = deque(maxlen=capacity)
        self.priorities = deque(maxlen=capacity)
        self.max_priority = 1.0

    def append(self, experience):
        with memory_lock:
            self.buffer.append(experience)
            self.priorities.append(self.max_priority)

    def sample(self, batch_size, beta):
        with memory_lock:
            priorities = np.array(self.priorities, dtype=np.float32)
            probs = priorities ** self.alpha
            prob_sum = probs.sum()
            if prob_sum == 0:
                probs = np.full_like(probs, 1 / len(probs))
            else:
                probs /= prob_sum
            indices = np.random.choice(len(self.buffer), batch_size, p=probs)
            samples = [self.buffer[idx] for idx in indices]
            weights = (len(self.buffer) * probs[indices]) ** (-beta)
            weights /= weights.max()
            return samples, indices, torch.FloatTensor(weights).to(device)

    def update_priorities(self, indices, td_errors):
        with memory_lock:
            for idx, td_error in zip(indices, td_errors):
                self.priorities[idx] = min(abs(td_error) + 1e-5, self.max_priority)
            self.max_priority = max(self.priorities)

# Memory and tracking
memory = PrioritizedReplayBuffer(memory_size)
eligibility_traces = {}
action_history = deque(maxlen=5)
rotation_history = deque(maxlen=3)
consecutive_rotations = 0
last_action = -1
step_counter = 0
killed_targets = set()
ai_deaths = 0
episode_rewards = deque(maxlen=50)
current_episode_reward = 0
n_step_buffer = deque(maxlen=n_step)
last_angle_diff = 0
update_target_counter = 0

# Memory monitoring
def check_memory_usage():
    memory_percent = psutil.virtual_memory().percent
    if memory_percent > 80:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"Memory cleanup performed. Usage: {memory_percent:.1f}%")
        return True
    return False

# State preprocessing
def preprocess_state(player_pos, target_pos, current_angle, target_angle, target_rotation_speed, target_velocity, is_in_front):
    relative_pos = target_pos - player_pos
    distance = np.linalg.norm(relative_pos)
    
    normalized_distance = min(distance / 50.0, 1.0)
    normalized_relative_pos = relative_pos / max(distance, 1.0)
    
    angle_diff = ((target_angle - current_angle + 180) % 360) - 180
    normalized_angle_diff = angle_diff / 90.0
    
    target_speed = np.linalg.norm(target_velocity)
    normalized_target_speed = min(target_speed / 20.0, 1.0)
    
    normalized_rotation_speed = target_rotation_speed / 180.0
    
    recent_action_avg = np.mean(list(action_history)[-3:]) if len(action_history) >= 3 else 4.5
    recent_rotation_count = sum(1 for a in list(action_history)[-3:] if a in [4, 5, 9, 10]) / 3.0
    
    state = np.array([
        normalized_relative_pos[0],
        normalized_relative_pos[1],
        normalized_distance,
        normalized_angle_diff,
        normalized_target_speed,
        target_velocity[0] / max(target_speed, 1.0),
        target_velocity[1] / max(target_speed, 1.0),
        normalized_rotation_speed,
        recent_action_avg / 8.0,
        consecutive_rotations / 5.0,
        float(is_in_front) * 2.0
    ], dtype=np.float32)
    
    return state

# Experience storage
def store_experience(state, action, reward, next_state, next_action, done):
    n_step_buffer.append((state, action, reward, next_state, next_action, done))
    if len(n_step_buffer) == n_step or done:
        n_step_reward = sum((gamma ** t) * n_step_buffer[t][2] for t in range(len(n_step_buffer)))
        n_step_state = n_step_buffer[0][0]
        n_step_action = n_step_buffer[0][1]
        n_step_next_state = n_step_buffer[-1][3]
        n_step_next_action = n_step_buffer[-1][4]
        n_step_done = n_step_buffer[-1][5]
        memory.append((n_step_state, n_step_action, n_step_reward, n_step_next_state, n_step_next_action, n_step_done))
        if done:
            n_step_buffer.clear()

# Action selection with Noisy Nets (no epsilon)
def choose_action(state, target_rotating=False, target_rotation_direction=0, is_in_front=False, distance=999):
    global consecutive_rotations
    
    with model_lock:
        q_network.train()  # Enable training mode for noise
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
        q_values = q_network(state_tensor)
        q_network.eval()  # Back to eval
    
    q_values_modified = q_values.clone()
    
    if consecutive_rotations >= 2:
        q_values_modified[0, [4, 5, 9, 10]] -= 8.0
    if target_rotating:
        direction_bonus = 6.0 if target_rotation_direction > 0 else -6.0
        q_values_modified[0, [1, 7, 5, 10]] += direction_bonus
    if not is_in_front:
        q_values_modified[0, [4, 5, 9, 10]] += 12.0
    if len(action_history) >= 3 and len(set(list(action_history)[-3:])) == 1:
        q_values_modified[0, action_history[-1]] -= 4.0
    if distance >= 15:
        q_values_modified[0, 11] -= 12.0
    
    action = q_values_modified.argmax().item()
    return action

# Training with Expected SARSA and mixed precision
def train_sarsa():
    global eligibility_traces, update_target_counter
    
    if len(memory.buffer) < batch_size:
        return
    
    try:
        with model_lock:
            beta = min(1.0, 0.5 + step_counter / 8000)
            batch, indices, weights = memory.sample(batch_size, beta)
            
            states = torch.FloatTensor(np.stack([exp[0] for exp in batch])).to(device)
            actions = torch.tensor([exp[1] for exp in batch], dtype=torch.long, device=device)
            rewards = torch.tensor([exp[2] for exp in batch], dtype=torch.float32, device=device)
            next_states = torch.FloatTensor(np.stack([exp[3] for exp in batch])).to(device)
            dones = torch.tensor([exp[5] for exp in batch], dtype=torch.float32, device=device)
            
            q_network.train()
            scaler.unscale_(optimizer)
            optimizer.zero_grad(set_to_none=True)
            
            with autocast(device_type='cuda', dtype=torch.bfloat16):
                current_q_values = q_network(states).gather(1, actions.unsqueeze(1)).squeeze(1)
                
                with torch.no_grad():
                    next_q_values_all = target_network(next_states)
                    policy_probs = torch.softmax(next_q_values_all, dim=1)
                    expected_next_q = (policy_probs * next_q_values_all).sum(dim=1)
                    target_q_values = rewards + (gamma ** n_step) * expected_next_q * (1 - dones)
                
                # Vectorized eligibility update
                eligs = torch.zeros(batch_size, device=device)
                with traces_lock:
                    for i in range(batch_size):
                        state_b = states[i].cpu().numpy().tobytes()
                        action_i = actions[i].item()
                        key = (state_b, action_i)
                        old_elig = eligibility_traces.get(key, 0.0)
                        new_elig = old_elig * gamma * lambda_ + 1.0
                        eligs[i] = new_elig
                        eligibility_traces[key] = new_elig
                
                td_errors = current_q_values - target_q_values
                loss = (eligs * weights * td_errors ** 2).mean()
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            
            # Decay all eligibility traces
            with traces_lock:
                for key in list(eligibility_traces.keys()):
                    eligibility_traces[key] *= gamma * lambda_
                    if eligibility_traces[key] < 0.01:
                        del eligibility_traces[key]
            
            # Update priorities
            td_errors_abs = td_errors.abs().detach().cpu().numpy()
            memory.update_priorities(indices, td_errors_abs)
            
            update_target_counter += 1
            if update_target_counter % target_update_frequency == 0:
                target_network.load_state_dict(q_network.state_dict())
            
            del states, actions, rewards, next_states, dones, current_q_values, target_q_values
        
    except Exception as e:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

# Enhanced reward calculation with shaping
def calculate_reward(old_distance, new_distance, action, angle_diff, distance, target_killed=False, ai_died=False, target_rotating=False, is_in_front=False):
    global consecutive_rotations, current_episode_reward, last_angle_diff
    
    rewards = 0
    penalties = 0
    
    if target_killed:
        rewards += 150.0
        print(f"KILL REWARD: +150 points!")
    
    if ai_died:
        penalties += 75.0
        print(f"DEATH PENALTY: -75 points!")
    
    distance_change = old_distance - new_distance
    rewards += max(min(distance_change * 3.0, 15.0), -15.0)
    
    # Reward shaping for angle
    angle_improvement = last_angle_diff - angle_diff
    rewards += max(min(angle_improvement * 2.0, 10.0), -10.0)
    
    if angle_diff < 5:
        rewards += 30.0
    elif not is_in_front:
        penalties += 15.0
    
    rotation_actions = [4, 5, 9, 10]
    if target_rotating and action in rotation_actions:
        rewards += 15.0
    
    if action in rotation_actions:
        consecutive_rotations += 1
        penalties += min(consecutive_rotations * 4.0, 15.0)
    else:
        consecutive_rotations = max(0, consecutive_rotations - 2)
    
    if action == 11:
        if distance < 15:
            rewards += 10.0
            print(f"Close-range Swing: +10 reward (Distance: {distance:.2f})")
        else:
            penalties += 15.0
            print(f"Swing too far: -15 penalty (Distance: {distance:.2f})")
    
    total_reward = rewards - penalties
    current_episode_reward += total_reward
    last_angle_diff = angle_diff
    
    return total_reward

@app.route('/hello', methods=['POST'])
def get_movement():
    global last_action, killed_targets, ai_deaths, step_counter, current_episode_reward
    
    try:
        if step_counter % 25 == 0:
            check_memory_usage()
        
        step_counter += 1
        data = request.get_json()
        input_data = data.get('input')
        
        if not input_data or not all(isinstance(x, (int, float)) for x in input_data):
            return jsonify({"error": "Invalid input data"}), 400
        
        target_killed = data.get('target_killed', False)
        target_id = data.get('target_id', None)
        ai_died = data.get('ai_died', False)
        ai_distance_to_target = data.get('distance', 999)
        
        target_rotation_speed = data.get('target_rotation_speed', 0)
        target_velocity = np.array(data.get('target_velocity', [0, 0]))
        target_is_rotating = abs(target_rotation_speed) > 5
        
        valid_kill = False
        if target_killed and target_id and ai_distance_to_target <= 15:
            if target_id not in killed_targets:
                killed_targets.add(target_id)
                valid_kill = True
        
        if ai_died:
            ai_deaths += 1
            killed_targets.clear()
            with traces_lock:
                eligibility_traces.clear()
            n_step_buffer.clear()
        
        player_pos = np.array(input_data[:2], dtype=np.float32)
        target_pos = np.array(input_data[2:4], dtype=np.float32)
        current_angle = float(input_data[4])
        target_angle = float(input_data[5])
        is_in_front = bool(input_data[6])
        
        state = preprocess_state(player_pos, target_pos, current_angle, target_angle,
                               target_rotation_speed, target_velocity, is_in_front)
        
        action = choose_action(state, target_is_rotating, target_rotation_speed, is_in_front, ai_distance_to_target)
        action_history.append(action)
        rotation_history.append(target_rotation_speed)
        
        movement = ACTION_MAPPING[action]
        
        old_distance = np.linalg.norm(player_pos - target_pos)
        
        movement_deltas = {
            0: np.array([-1, 0]), 1: np.array([1, 0]), 2: np.array([0, -1]), 3: np.array([0, 1]),
            4: np.array([0, 0]), 5: np.array([0, 0]), 6: np.array([-1, -1]),
            7: np.array([1, -1]), 8: np.array([-1, 1]), 9: np.array([0, 0]),
            10: np.array([0, 0]), 11: np.array([0, 0])
        }
        
        new_player_pos = player_pos + movement_deltas[action]
        new_distance = np.linalg.norm(new_player_pos - target_pos)
        angle_diff = abs(((target_angle - current_angle + 180) % 360) - 180)
        
        reward = calculate_reward(old_distance, new_distance, action, angle_diff,
                                ai_distance_to_target, valid_kill, ai_died, target_is_rotating, is_in_front)
        
        next_state = preprocess_state(new_player_pos, target_pos, current_angle, target_angle,
                                    target_rotation_speed, target_velocity, is_in_front)
        next_action = choose_action(next_state, target_is_rotating, target_rotation_speed, is_in_front, ai_distance_to_target)
        
        store_experience(state, action, reward, next_state, next_action, ai_died)
        
        if step_counter % update_frequency == 0 and len(memory.buffer) >= batch_size:
            for _ in range(training_iterations):
                train_sarsa()
        
        if ai_died:
            episode_rewards.append(current_episode_reward)
            current_episode_reward = 0
        
        last_action = action
        
        response_data = {
            "movement": movement,
            "debug": {
                "reward": round(reward, 2),
                "consecutive_rotations": consecutive_rotations,
                "target_rotating": target_is_rotating,
                "target_rotation_speed": round(target_rotation_speed, 2),
                "memory_size": len(memory.buffer),
                "episode_reward": round(current_episode_reward, 2),
                "step": step_counter,
                "memory_usage": f"{psutil.virtual_memory().percent:.1f}%",
                "angle_diff": round(angle_diff, 2),
                "is_in_front": is_in_front
            }
        }
        
        return jsonify(response_data)
        
    except Exception as e:
        gc.collect()
        return jsonify({"movement": "forward", "error": str(e)})

if __name__ == '__main__':
    print("Enhanced SARSA AI v3.6 Starting...")
    print("Optimized for A100 GPU: Increased network size, batch size, memory, iterations, n_step")
    print("Added mixed precision training with bfloat16 for speed")
    print("Enabled torch.compile for forward pass")
    print("Removed error prints from except blocks, only keep for debug if needed")
    app.run(host='0.0.0.0', port=8000, threaded=True, debug=False, processes=1)