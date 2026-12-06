import collections
import math
import os
import random
import time
from collections import deque
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from wrappers import make_pixel_doodle_env


@dataclass
class RainbowConfig:
    seed: int = 42
    cuda: bool = True
    total_timesteps: int = 300_000
    learning_rate: float = 1e-4
    buffer_size: int = 100_000
    gamma: float = 0.99
    target_network_frequency: int = 2000
    batch_size: int = 32
    learning_starts: int = 10_000
    train_frequency: int = 4
    n_step: int = 3
    prioritized_replay_alpha: float = 0.5
    prioritized_replay_beta: float = 0.4
    prioritized_replay_eps: float = 1e-6
    n_atoms: int = 51
    v_min: float = -40.0
    v_max: float = 120.0
    save_dir: str = "checkpoints"


class NoisyLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, std_init: float = 0.5):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.std_init = std_init

        self.weight_mu = nn.Parameter(torch.empty(out_features, in_features))
        self.weight_sigma = nn.Parameter(torch.empty(out_features, in_features))
        self.register_buffer("weight_epsilon", torch.empty(out_features, in_features))

        self.bias_mu = nn.Parameter(torch.empty(out_features))
        self.bias_sigma = nn.Parameter(torch.empty(out_features))
        self.register_buffer("bias_epsilon", torch.empty(out_features))

        self.reset_parameters()
        self.reset_noise()

    def reset_parameters(self):
        mu_range = 1.0 / math.sqrt(self.in_features)
        self.weight_mu.data.uniform_(-mu_range, mu_range)
        self.weight_sigma.data.fill_(self.std_init / math.sqrt(self.in_features))
        self.bias_mu.data.uniform_(-mu_range, mu_range)
        self.bias_sigma.data.fill_(self.std_init / math.sqrt(self.out_features))

    @staticmethod
    def _scale_noise(size: int, device: torch.device) -> torch.Tensor:
        x = torch.randn(size, device=device)
        return x.sign().mul_(x.abs().sqrt_())

    def reset_noise(self):
        eps_in = self._scale_noise(self.in_features, self.weight_mu.device)
        eps_out = self._scale_noise(self.out_features, self.weight_mu.device)
        self.weight_epsilon.copy_(eps_out.ger(eps_in))
        self.bias_epsilon.copy_(eps_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training:
            weight = self.weight_mu + self.weight_sigma * self.weight_epsilon
            bias = self.bias_mu + self.bias_sigma * self.bias_epsilon
        else:
            weight = self.weight_mu
            bias = self.bias_mu
        return F.linear(x, weight, bias)


class NoisyDuelingDistributionalNetwork(nn.Module):
    def __init__(self, in_channels: int, n_actions: int, n_atoms: int = 51, v_min: float = -40.0, v_max: float = 120.0):
        super().__init__()
        self.n_atoms = n_atoms
        self.v_min = v_min
        self.v_max = v_max
        self.delta_z = (v_max - v_min) / (n_atoms - 1)
        self.n_actions = n_actions
        self.register_buffer("support", torch.linspace(v_min, v_max, n_atoms))

        self.network = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.Flatten(),
        )
        conv_output_size = 3136

        self.value_head = nn.Sequential(
            NoisyLinear(conv_output_size, 512),
            nn.ReLU(),
            NoisyLinear(512, n_atoms),
        )
        self.advantage_head = nn.Sequential(
            NoisyLinear(conv_output_size, 512),
            nn.ReLU(),
            NoisyLinear(512, n_atoms * n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.network(x.float() / 255.0)
        value = self.value_head(h).view(-1, 1, self.n_atoms)
        advantage = self.advantage_head(h).view(-1, self.n_actions, self.n_atoms)
        q_atoms = value + advantage - advantage.mean(dim=1, keepdim=True)
        return F.softmax(q_atoms, dim=2)

    def reset_noise(self):
        for layer in self.value_head:
            if isinstance(layer, NoisyLinear):
                layer.reset_noise()
        for layer in self.advantage_head:
            if isinstance(layer, NoisyLinear):
                layer.reset_noise()


PrioritizedBatch = collections.namedtuple(
    "PrioritizedBatch", ["observations", "actions", "rewards", "next_observations", "dones", "indices", "weights"]
)


class SumSegmentTree:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.tree_size = 2 * capacity - 1
        self.tree = np.zeros(self.tree_size, dtype=np.float32)

    def _propagate(self, idx: int):
        parent = (idx - 1) // 2
        while parent >= 0:
            self.tree[parent] = self.tree[parent * 2 + 1] + self.tree[parent * 2 + 2]
            parent = (parent - 1) // 2

    def update(self, idx: int, value: float):
        tree_idx = idx + self.capacity - 1
        self.tree[tree_idx] = value
        self._propagate(tree_idx)

    def total(self) -> float:
        return float(self.tree[0])

    def retrieve(self, value: float) -> int:
        idx = 0
        while idx * 2 + 1 < self.tree_size:
            left = idx * 2 + 1
            right = left + 1
            if value <= self.tree[left]:
                idx = left
            else:
                value -= self.tree[left]
                idx = right
        return idx - (self.capacity - 1)


class PrioritizedReplayBuffer:
    def __init__(self, capacity, obs_shape, device, n_step, gamma, alpha=0.5, beta=0.4, eps=1e-6):
        self.capacity = capacity
        self.device = device
        self.n_step = n_step
        self.gamma = gamma
        self.alpha = alpha
        self.beta = beta
        self.eps = eps

        self.buffer_obs = np.zeros((capacity, *obs_shape), dtype=np.uint8)
        self.buffer_next_obs = np.zeros((capacity, *obs_shape), dtype=np.uint8)
        self.buffer_actions = np.zeros(capacity, dtype=np.int64)
        self.buffer_rewards = np.zeros(capacity, dtype=np.float32)
        self.buffer_dones = np.zeros(capacity, dtype=np.bool_)

        self.pos = 0
        self.size = 0
        self.max_priority = 1.0
        self.sum_tree = SumSegmentTree(capacity)
        self.n_step_buffer = deque(maxlen=n_step)

    def _get_n_step_info(self):
        reward = 0.0
        next_obs = self.n_step_buffer[-1][3]
        done = self.n_step_buffer[-1][4]
        for i in range(len(self.n_step_buffer)):
            reward += (self.gamma ** i) * self.n_step_buffer[i][2]
            if self.n_step_buffer[i][4]:
                next_obs = self.n_step_buffer[i][3]
                done = True
                break
        return reward, next_obs, done

    def add(self, obs, action, reward, next_obs, done, episode_end=False):
        self.n_step_buffer.append((obs, action, reward, next_obs, done))
        if len(self.n_step_buffer) < self.n_step:
            if episode_end:
                self.n_step_buffer.clear()
            return

        n_reward, n_next_obs, n_done = self._get_n_step_info()
        first_obs, first_action = self.n_step_buffer[0][0], self.n_step_buffer[0][1]

        idx = self.pos
        self.buffer_obs[idx] = first_obs
        self.buffer_next_obs[idx] = n_next_obs
        self.buffer_actions[idx] = first_action
        self.buffer_rewards[idx] = n_reward
        self.buffer_dones[idx] = n_done

        priority = self.max_priority ** self.alpha
        self.sum_tree.update(idx, priority)

        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

        if episode_end:
            self.n_step_buffer.clear()

    def sample(self, batch_size: int) -> PrioritizedBatch:
        indices = []
        p_total = self.sum_tree.total()
        segment = p_total / batch_size

        for i in range(batch_size):
            upperbound = np.random.uniform(segment * i, segment * (i + 1))
            idx = min(self.sum_tree.retrieve(upperbound), self.size - 1)
            indices.append(idx)

        probs = np.array([self.sum_tree.tree[idx + self.capacity - 1] for idx in indices])
        weights = (self.size * probs / p_total) ** (-self.beta)
        weights = weights / weights.max()

        return PrioritizedBatch(
            observations=torch.from_numpy(self.buffer_obs[indices]).to(self.device),
            actions=torch.from_numpy(self.buffer_actions[indices]).to(self.device).unsqueeze(1),
            rewards=torch.from_numpy(self.buffer_rewards[indices]).to(self.device).unsqueeze(1),
            next_observations=torch.from_numpy(self.buffer_next_obs[indices]).to(self.device),
            dones=torch.from_numpy(self.buffer_dones[indices]).to(self.device).unsqueeze(1),
            indices=indices,
            weights=torch.from_numpy(weights.astype(np.float32)).to(self.device).unsqueeze(1),
        )

    def update_priorities(self, indices, priorities):
        priorities = np.abs(priorities) + self.eps
        self.max_priority = max(self.max_priority, float(priorities.max()))
        for idx, priority in zip(indices, priorities):
            self.sum_tree.update(idx, float(priority ** self.alpha))


def train_rainbow(cfg: RainbowConfig = RainbowConfig()):
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() and cfg.cuda else "cpu")
    env = make_pixel_doodle_env(seed=cfg.seed)

    obs_shape = env.observation_space.shape
    n_actions = env.action_space.n

    q_network = NoisyDuelingDistributionalNetwork(
        obs_shape[0], n_actions, cfg.n_atoms, cfg.v_min, cfg.v_max
    ).to(device)
    target_network = NoisyDuelingDistributionalNetwork(
        obs_shape[0], n_actions, cfg.n_atoms, cfg.v_min, cfg.v_max
    ).to(device)
    target_network.load_state_dict(q_network.state_dict())
    optimizer = optim.Adam(q_network.parameters(), lr=cfg.learning_rate, eps=1.5e-4)

    rb = PrioritizedReplayBuffer(
        cfg.buffer_size,
        obs_shape,
        device,
        cfg.n_step,
        cfg.gamma,
        cfg.prioritized_replay_alpha,
        cfg.prioritized_replay_beta,
        cfg.prioritized_replay_eps,
    )

    history = {"steps": [], "rewards": [], "heights": [], "lengths": [], "losses": []}
    obs, _ = env.reset(seed=cfg.seed)
    ep_reward = 0.0
    ep_len = 0
    start_time = time.time()

    for global_step in range(1, cfg.total_timesteps + 1):
        rb.beta = min(
            1.0,
            cfg.prioritized_replay_beta
            + global_step * (1.0 - cfg.prioritized_replay_beta) / cfg.total_timesteps,
        )

        # Исследование идёт через NoisyLinear (до learning_starts делаем random для быстрого заполнения)
        if global_step < cfg.learning_starts:
            action = env.action_space.sample()
        else:
            with torch.no_grad():
                q_dist = q_network(torch.from_numpy(obs).unsqueeze(0).to(device))
                q_values = torch.sum(q_dist * q_network.support, dim=2)
                action = int(torch.argmax(q_values, dim=1).item())

        next_obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        ep_reward += reward
        ep_len += 1

        rb.add(obs, action, reward, next_obs, terminated, episode_end=done)
        obs = next_obs

        if done:
            history["steps"].append(global_step)
            history["rewards"].append(ep_reward)
            history["heights"].append(info.get("height", 0))
            history["lengths"].append(ep_len)

            if len(history["rewards"]) % 25 == 0:
                mean_r = np.mean(history["rewards"][-25:])
                sps = int(global_step / (time.time() - start_time))
                print(
                    f"[Rainbow] Step {global_step}/{cfg.total_timesteps} | "
                    f"Episodes: {len(history['rewards'])} | Mean25 Reward: {mean_r:.2f} | "
                    f"Beta: {rb.beta:.2f} | SPS: {sps}"
                )

            obs, _ = env.reset()
            ep_reward = 0.0
            ep_len = 0

        if global_step > cfg.learning_starts and global_step % cfg.train_frequency == 0:
            q_network.reset_noise()
            target_network.reset_noise()
            data = rb.sample(cfg.batch_size)

            with torch.no_grad():
                next_dist = target_network(data.next_observations)
                support = target_network.support

                # Double Q-Learning выбор лучшего действия через online-сеть
                next_dist_online = q_network(data.next_observations)
                next_q_online = torch.sum(next_dist_online * support, dim=2)
                best_actions = torch.argmax(next_q_online, dim=1)
                next_pmfs = next_dist[torch.arange(cfg.batch_size), best_actions]

                # N-step Bellman + проекция C51
                gamma_n = cfg.gamma ** cfg.n_step
                next_atoms = data.rewards + gamma_n * support * (1.0 - data.dones.float())
                tz = next_atoms.clamp(q_network.v_min, q_network.v_max)

                delta_z = q_network.delta_z
                b = (tz - q_network.v_min) / delta_z
                l = b.floor().clamp(0, cfg.n_atoms - 1)
                u = b.ceil().clamp(0, cfg.n_atoms - 1)

                d_m_l = (u.float() + (l == b).float() - b) * next_pmfs
                d_m_u = (b - l) * next_pmfs

                target_pmfs = torch.zeros_like(next_pmfs)
                for i in range(target_pmfs.size(0)):
                    target_pmfs[i].index_add_(0, l[i].long(), d_m_l[i])
                    target_pmfs[i].index_add_(0, u[i].long(), d_m_u[i])

            dist = q_network(data.observations)
            pred_dist = dist.gather(1, data.actions.unsqueeze(-1).expand(-1, -1, cfg.n_atoms)).squeeze(1)
            log_pred = torch.log(pred_dist.clamp(min=1e-5, max=1.0 - 1e-5))

            loss_per_sample = -(target_pmfs * log_pred).sum(dim=1)
            loss = (loss_per_sample * data.weights.squeeze()).mean()

            rb.update_priorities(data.indices, loss_per_sample.detach().cpu().numpy())

            if global_step % 500 == 0:
                history["losses"].append((global_step, loss.item()))

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(q_network.parameters(), 10.0)
            optimizer.step()

        if global_step % cfg.target_network_frequency == 0:
            target_network.load_state_dict(q_network.state_dict())

    os.makedirs(cfg.save_dir, exist_ok=True)
    model_path = os.path.join(cfg.save_dir, "rainbow_doodle.pt")
    torch.save(q_network.state_dict(), model_path)
    env.close()
    return q_network, history


if __name__ == "__main__":
    train_rainbow()