"""DQN-family agents and reference agents."""
import random
from copy import deepcopy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

DEVICE = torch.device("cpu")


def set_seed(seed):
    # Gym Trading Env draws start indices and initial positions with np.random.
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class DQNetwork(nn.Module):
    def __init__(self, state_size, n_actions, hidden_size=128):
        super().__init__()
        self.fc1 = nn.Linear(state_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, n_actions)

    def forward(self, state):
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


class ReplayBuffer:
    """Uniform experience replay stored in pre-allocated NumPy arrays (ring buffer)."""

    def __init__(self, capacity, state_size):
        self.capacity = capacity
        self.states = np.zeros((capacity, state_size), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_states = np.zeros((capacity, state_size), dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def add(self, state, action, reward, next_state, done):
        i = self.ptr
        self.states[i], self.actions[i], self.rewards[i] = state, action, reward
        self.next_states[i], self.dones[i] = next_state, done
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        idx = np.random.randint(0, self.size, size=batch_size)
        return (self.states[idx], self.actions[idx], self.rewards[idx],
                self.next_states[idx], self.dones[idx])

    def __len__(self):
        return self.size


class DQNAgent:
    """DQN with target network and experience replay (TD3), adapted to trading (see notebook 01)."""

    name = "DQN"

    def __init__(self, state_size, n_actions, obs_mean, obs_std,
                 lr=1e-4, gamma=0.99, batch_size=64, hidden_size=128,
                 buffer_size=100_000, learning_starts=5_000, train_freq=1,
                 target_update_freq=1_000, max_grad_norm=10.0,
                 epsilon_start=1.0, epsilon_end=0.05, epsilon_decay_steps=100_000,
                 device=DEVICE):
        self.state_size, self.n_actions = state_size, n_actions
        self.gamma, self.batch_size = gamma, batch_size
        self.learning_starts, self.train_freq = learning_starts, train_freq
        self.target_update_freq, self.max_grad_norm = target_update_freq, max_grad_norm
        self.epsilon_start, self.epsilon_end = epsilon_start, epsilon_end
        self.epsilon_decay_steps = epsilon_decay_steps
        self.device = device

        self.obs_mean = np.asarray(obs_mean, dtype=np.float32)
        self.obs_std = np.asarray(obs_std, dtype=np.float32)

        self.q_network = DQNetwork(state_size, n_actions, hidden_size).to(device)
        self.target_q_network = deepcopy(self.q_network).eval()
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=lr)

        self.buffer = ReplayBuffer(buffer_size, state_size)
        self.total_steps = 0      # environment steps (drives epsilon)
        self.n_updates = 0        # gradient steps (drives target sync)
        self.last_q_mean = None   # mean Q(s, a) of the last batch (overestimation diagnostic)

    # ---------- helpers ----------
    def preprocess(self, state):
        return (np.asarray(state, dtype=np.float32) - self.obs_mean) / self.obs_std

    @property
    def epsilon(self):
        frac = min(1.0, self.total_steps / self.epsilon_decay_steps)
        return self.epsilon_start + frac * (self.epsilon_end - self.epsilon_start)

    def greedy_action(self, state):
        state_tensor = torch.as_tensor(self.preprocess(state), device=self.device).unsqueeze(0)
        with torch.no_grad():
            return int(torch.argmax(self.q_network(state_tensor), dim=1).item())

    def q_values(self, states):
        """Q-values of raw observations (n, state_size) -> (n, n_actions), for diagnostics."""
        x = torch.as_tensor(self.preprocess(states), device=self.device)
        with torch.no_grad():
            return self.q_network(x).cpu().numpy()

    # ---------- acting ----------
    def choose_action(self, state):
        if np.random.random() < self.epsilon:
            return np.random.randint(self.n_actions)
        return self.greedy_action(state)

    def choose_action_eval(self, state):
        return self.greedy_action(state)

    # ---------- learning ----------
    def store_experience(self, state, action, reward, next_state, done):
        self.buffer.add(self.preprocess(state), action, reward, self.preprocess(next_state), done)
        self.total_steps += 1

    def next_state_value(self, next_states):
        # DQN target: max_a' Q_target(s', a')  (the target network both selects and evaluates)
        return self.target_q_network(next_states).max(dim=1).values

    def train_step(self):
        if len(self.buffer) < max(self.batch_size, self.learning_starts):
            return None
        if self.total_steps % self.train_freq != 0:
            return None

        states, actions, rewards, next_states, dones = (
            torch.as_tensor(x, device=self.device) for x in self.buffer.sample(self.batch_size))

        current_q = self.q_network(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            target_q = rewards + self.gamma * (1.0 - dones) * self.next_state_value(next_states)

        loss = F.mse_loss(current_q, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_network.parameters(), self.max_grad_norm)
        self.optimizer.step()

        self.last_q_mean = current_q.detach().mean().item()
        self.n_updates += 1
        if self.n_updates % self.target_update_freq == 0:
            self.target_q_network.load_state_dict(self.q_network.state_dict())
        return loss.item()

    # ---------- persistence ----------
    def save_model(self, path, extra=None):
        torch.save({"state_dict": self.q_network.state_dict(), "obs_mean": self.obs_mean,
                    "obs_std": self.obs_std, "agent": self.name, "extra": extra or {}}, path)

    def load_model(self, path):
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.q_network.load_state_dict(ckpt["state_dict"])
        self.target_q_network.load_state_dict(ckpt["state_dict"])
        self.obs_mean, self.obs_std = ckpt["obs_mean"], ckpt["obs_std"]
        return ckpt.get("extra", {})


class DoubleDQNAgent(DQNAgent):
    """Double DQN (course session 2 / TD3 bonus): the online network SELECTS a', the target network EVALUATES it."""

    name = "Double DQN"

    def next_state_value(self, next_states):
        next_actions = self.q_network(next_states).argmax(dim=1, keepdim=True)
        return self.target_q_network(next_states).gather(1, next_actions).squeeze(1)


class RandomAgent:
    name = "random"

    def __init__(self, n_actions):
        self.n_actions = n_actions

    def choose_action_eval(self, state):
        return np.random.randint(self.n_actions)


class ConstantAgent:
    """Always holds the same position (buy & hold = index of position 1)."""

    def __init__(self, action_index, name="constant"):
        self.action_index = action_index
        self.name = name

    def choose_action_eval(self, state):
        return self.action_index
