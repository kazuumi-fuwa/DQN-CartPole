import gymnasium as gym
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import math
from collections import deque

from plot import plot_training
from record import record_agent

# 1. Q-Network

class QNetwork(nn.Module):
    def __init__(self, state_dim = 4, action_dim = 2, hidden_dim = 64):
        super().__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, action_dim)
        self.relu = nn.ReLU()
    
    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        return self.fc3(x)

# 2. Replay Buffer

class ReplayBuffer:
    def __init__(self, capacity = 10_000):
        self.buffer = deque(maxlen = capacity) # auto-drops old entries
    
    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.array(states),
            np.array(actions),
            np.array(rewards, dtype=np.float32),
            np.array(next_states),
            np.array(dones, dtype=np.float32)
        )
    
    def __len__(self):
        return len(self.buffer)
    

def select_action(state, net, epsilon, n_actions = 2):
    if random.random() < epsilon:
        return random.randint(0, n_actions - 1) # explore
    else:
        with torch.no_grad():
            state_t = torch.FloatTensor(state).unsqueeze(0) # (1, state_dim)
            q_values = net(state_t) # (1, action_dim)
            return q_values.argmax().item() # exploit

def get_epsilon(episode, eps_start = 1.0, eps_end = 0.01, eps_decay = 200):
    # Exponential decay
    return eps_end + (eps_start - eps_end) * math.exp(-episode / eps_decay)

# 3. Hyperparameters
GAMMA = 0.99 # discount factor
LR = 1e-3 # Adam learning rate
BATCH_SIZE = 64 # mini-batch size for each gradient update
BUFFER_SIZE = 10_000 # max transitions in replay buffer
MIN_BUFFER = 500 # wait until buffer has this many before training
EPS_START = 1.0 # initial epsilon
EPS_END = 0.01 # minimum epsilon
EPS_DECAY = 200 # decay speed (in episodes)
N_EPISODES = 500 # total training episodes

# 4. Setup
env = gym.make("CartPole-v1")
net = QNetwork()
opt = optim.Adam(net.parameters(), lr = LR)
buf = ReplayBuffer(BUFFER_SIZE)
loss_fn = nn.MSELoss()
rewards_history = []

# 5. Training loop

for episode in range(N_EPISODES):
    state, _ = env.reset()
    epsilon = EPS_END + (EPS_START - EPS_END) * math.exp(-episode / EPS_DECAY)
    total_r = 0
    done = False

    while not done:
        # (a) select action: explore or exploit
        if random.random() < epsilon:
            action = env.action_space.sample() # explore
        else:
            with torch.no_grad():
                q = net(torch.FloatTensor(state).unsqueeze(0))
                action = q.argmax(dim = 1).item()
        
        # (b) step environment
        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        
        # (c) store transition
        buf.push(state, action, reward, next_state, float(done))
        state = next_state
        total_r += reward

        # (d) train (only when buffer has enough transitions)
        if len(buf) >= MIN_BUFFER:
            s, a, r, s2, d = buf.sample(BATCH_SIZE)

            s_t = torch.FloatTensor(s)
            a_t = torch.LongTensor(a)
            r_t = torch.FloatTensor(r)
            s2_t = torch.FloatTensor(s2)
            d_t = torch.FloatTensor(d)

            # Current Q values for the actions actually taken
            q_vals = net(s_t).gather(1, a_t.unsqueeze(1)).squeeze(1)

            # Bellman target
            with torch.no_grad():
                next_q = net(s2_t).max(dim = 1).values
                target = r_t + GAMMA * next_q * (1 - d_t)
            
            loss = loss_fn(q_vals, target)
            
            opt.zero_grad()
            loss.backward()
            opt.step()
    
    rewards_history.append(total_r)
    avg = np.mean(rewards_history[-20:])
    if (episode + 1) % 50 == 0:
        print(f"Episode {episode+1:4d} | "
              f"Reward: {total_r: 6.1f} |"
              f"Avg(20): {avg: 6.1f} |"
              f"Eps: {epsilon: .3f}")

env.close()
print("Training complete.")

plot_training(rewards_history)
record_agent(net)