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


class ThresholdAgent:
    """Confidence threshold on top of a trained Q-agent (no retraining):
    leave the default action (e.g. cash) only if the best action's Q-value beats it by more than `delta`."""

    def __init__(self, agent, delta, default_action):
        self.agent, self.delta, self.default_action = agent, delta, default_action
        self.name = f"{getattr(agent, 'name', 'agent')} + threshold {delta:g}"

    def choose_action_eval(self, state):
        q = self.agent.q_values(np.asarray(state, dtype=np.float32)[None, :])[0]
        best = int(np.argmax(q))
        return best if q[best] - q[self.default_action] > self.delta else self.default_action


class ActorCriticNetwork(nn.Module):
    """Actor-critic network of TD6: shared Tanh layers, an actor head (action logits) and a critic head V(s)."""

    def __init__(self, state_size, n_actions, hidden_size=128):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(state_size, hidden_size), nn.Tanh(),
            nn.Linear(hidden_size, hidden_size), nn.Tanh(),
        )
        self.actor = nn.Linear(hidden_size, n_actions)
        self.critic = nn.Linear(hidden_size, 1)

    def forward(self, x):
        features = self.shared(x)
        return self.actor(features), self.critic(features).squeeze(-1)   # logits (B, A), value (B,)


class PPOAgent:
    """PPO with clipped surrogate objective, GAE and entropy bonus (TD6), adapted to trading:
    same observation normalisation as the DQN agents, and choose_action_eval = most probable action."""

    name = "PPO"

    def __init__(self, state_size, n_actions, obs_mean, obs_std,
                 lr=3e-4, gamma=0.99, gae_lambda=0.95, entropy_beta=0.005, clip_epsilon=0.2,
                 ppo_epochs=10, batch_size=64, value_coef=0.5, max_grad_norm=0.5,
                 hidden_size=128, rollout_length=2048, device=DEVICE):
        self.state_size, self.n_actions = state_size, n_actions
        self.gamma, self.gae_lambda = gamma, gae_lambda
        self.entropy_beta, self.clip_epsilon = entropy_beta, clip_epsilon
        self.ppo_epochs, self.batch_size = ppo_epochs, batch_size
        self.value_coef, self.max_grad_norm = value_coef, max_grad_norm
        self.rollout_length = rollout_length
        self.device = device

        self.obs_mean = np.asarray(obs_mean, dtype=np.float32)
        self.obs_std = np.asarray(obs_std, dtype=np.float32)

        self.network = ActorCriticNetwork(state_size, n_actions, hidden_size).to(device)
        self.optimizer = optim.Adam(self.network.parameters(), lr=lr)
        self.n_updates = 0
        self.reset_memory()

    # ---------- helpers ----------
    def preprocess(self, state):
        return (np.asarray(state, dtype=np.float32) - self.obs_mean) / self.obs_std

    def _tensor(self, state):
        return torch.as_tensor(self.preprocess(state), device=self.device).unsqueeze(0)

    def reset_memory(self):
        self.states, self.actions, self.rewards = [], [], []
        self.values, self.dones, self.log_probs = [], [], []

    # ---------- acting ----------
    def act(self, state):
        """Sample an action from the current policy. Returns (action, value, log_prob)."""
        with torch.no_grad():
            logits, value = self.network(self._tensor(state))
        dist = torch.distributions.Categorical(logits=logits)
        action = dist.sample()
        return int(action.item()), float(value.item()), float(dist.log_prob(action).item())

    def value(self, state):
        with torch.no_grad():
            return float(self.network(self._tensor(state))[1].item())

    def choose_action_eval(self, state):
        # Most probable action (deterministic), called by the course's evaluate_agent
        with torch.no_grad():
            logits, _ = self.network(self._tensor(state))
        return int(torch.argmax(logits, dim=1).item())

    def action_probs(self, states):
        """Policy probabilities of raw observations (n, state_size) -> (n, n_actions), for diagnostics."""
        x = torch.as_tensor(self.preprocess(states), device=self.device)
        with torch.no_grad():
            return torch.softmax(self.network(x)[0], dim=-1).cpu().numpy()

    # ---------- learning ----------
    def store(self, state, action, reward, value, done, log_prob):
        """`done` marks an episode boundary (bankruptcy or end of window); for a time-limit end,
        the training loop has already added gamma * V(s') to the reward, as in TD6."""
        self.states.append(self.preprocess(state))
        self.actions.append(action)
        self.rewards.append(reward)
        self.values.append(value)
        self.dones.append(float(done))
        self.log_probs.append(log_prob)

    def compute_gae(self, next_value):
        rewards = np.asarray(self.rewards, dtype=np.float32)
        values = np.asarray(self.values + [next_value], dtype=np.float32)
        dones = np.asarray(self.dones, dtype=np.float32)
        advantages = np.zeros(len(rewards), dtype=np.float32)
        gae = 0.0
        for t in reversed(range(len(rewards))):
            delta = rewards[t] + self.gamma * values[t + 1] * (1.0 - dones[t]) - values[t]
            gae = delta + self.gamma * self.gae_lambda * (1.0 - dones[t]) * gae
            advantages[t] = gae
        returns = advantages + values[:-1]
        return returns, advantages

    def update(self, next_value):
        if not self.states:
            return {}
        returns, advantages = self.compute_gae(next_value)
        dev = self.device
        states = torch.as_tensor(np.asarray(self.states), device=dev)
        actions = torch.as_tensor(np.asarray(self.actions), dtype=torch.int64, device=dev)
        old_log_probs = torch.as_tensor(np.asarray(self.log_probs, dtype=np.float32), device=dev)
        returns = torch.as_tensor(returns, device=dev)
        advantages = torch.as_tensor(advantages, device=dev)
        if advantages.numel() > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        stats = {"actor_loss": [], "critic_loss": [], "entropy": [], "approx_kl": [], "clip_frac": []}
        n = len(states)
        for _ in range(self.ppo_epochs):
            indices = torch.randperm(n, device=dev)
            for start in range(0, n, self.batch_size):
                idx = indices[start:start + self.batch_size]
                logits, values = self.network(states[idx])
                dist = torch.distributions.Categorical(logits=logits)
                log_probs = dist.log_prob(actions[idx])
                entropy = dist.entropy().mean()

                ratio = torch.exp(log_probs - old_log_probs[idx])
                surr1 = ratio * advantages[idx]
                surr2 = torch.clamp(ratio, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon) * advantages[idx]
                actor_loss = -torch.min(surr1, surr2).mean()
                critic_loss = F.mse_loss(values, returns[idx])
                loss = actor_loss + self.value_coef * critic_loss - self.entropy_beta * entropy

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.network.parameters(), self.max_grad_norm)
                self.optimizer.step()

                with torch.no_grad():
                    stats["actor_loss"].append(actor_loss.item())
                    stats["critic_loss"].append(critic_loss.item())
                    stats["entropy"].append(entropy.item())
                    stats["approx_kl"].append((old_log_probs[idx] - log_probs).mean().item())
                    stats["clip_frac"].append(((ratio - 1.0).abs() > self.clip_epsilon).float().mean().item())
        self.n_updates += 1
        self.reset_memory()
        return {k: float(np.mean(v)) for k, v in stats.items()}

    # ---------- persistence ----------
    def save_model(self, path, extra=None):
        torch.save({"state_dict": self.network.state_dict(), "obs_mean": self.obs_mean,
                    "obs_std": self.obs_std, "agent": self.name, "extra": extra or {}}, path)

    def load_model(self, path):
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.network.load_state_dict(ckpt["state_dict"])
        self.obs_mean, self.obs_std = ckpt["obs_mean"], ckpt["obs_std"]
        return ckpt.get("extra", {})
