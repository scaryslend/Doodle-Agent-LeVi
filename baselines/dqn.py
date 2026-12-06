import os
import random
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from wrappers import make_pixel_doodle_env


@dataclass
class DQNConfig:
    seed: int = 42
    cuda: bool = True
    total_timesteps: int = 300_000
    learning_rate: float = 1e-4
    buffer_size: int = 100_000
    gamma: float = 0.99
    tau: float = 1.0
    target_network_frequency: int = 1000
    batch_size: int = 64
    start_e: float = 1.0
    end_e: float = 0.01
    exploration_fraction: float = 0.15
    learning_starts: int = 10_000
    train_frequency: int = 4
    save_dir: str = "checkpoints"


class ReplayBuffer:
    def __init__(self, capacity: int, obs_shape: tuple, device: torch.device):
        self.capacity = capacity
        self.device = device
        self.obs = np.zeros((capacity, *obs_shape), dtype=np.uint8)
        self.next_obs = np.zeros((capacity, *obs_shape), dtype=np.uint8)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.pos = 0
        self.size = 0

    def add(self, obs, next_obs, action, reward, done):
        self.obs[self.pos] = obs
        self.next_obs[self.pos] = next_obs
        self.actions[self.pos] = action
        self.rewards[self.pos] = reward
        self.dones[self.pos] = float(done)
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int):
        idxs = np.random.randint(0, self.size, size=batch_size)
        return (
            torch.from_numpy(self.obs[idxs]).to(self.device),
            torch.from_numpy(self.next_obs[idxs]).to(self.device),
            torch.from_numpy(self.actions[idxs]).to(self.device).unsqueeze(1),
            torch.from_numpy(self.rewards[idxs]).to(self.device),
            torch.from_numpy(self.dones[idxs]).to(self.device),
        )


class QNetwork(nn.Module):
    def __init__(self, in_channels: int, n_actions: int):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(3136, 512),
            nn.ReLU(),
            nn.Linear(512, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x.float() / 255.0)


def linear_schedule(start_e: float, end_e: float, duration: int, t: int) -> float:
    slope = (end_e - start_e) / duration
    return max(slope * t + start_e, end_e)


def train_dqn(cfg: DQNConfig = DQNConfig()):
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() and cfg.cuda else "cpu")
    env = make_pixel_doodle_env(seed=cfg.seed)

    obs_shape = env.observation_space.shape
    n_actions = env.action_space.n

    q_network = QNetwork(obs_shape[0], n_actions).to(device)
    target_network = QNetwork(obs_shape[0], n_actions).to(device)
    target_network.load_state_dict(q_network.state_dict())
    optimizer = optim.Adam(q_network.parameters(), lr=cfg.learning_rate)

    rb = ReplayBuffer(cfg.buffer_size, obs_shape, device)

    history = {"steps": [], "rewards": [], "heights": [], "lengths": [], "losses": []}
    obs, _ = env.reset(seed=cfg.seed)
    ep_reward = 0.0
    ep_len = 0
    start_time = time.time()

    for global_step in range(1, cfg.total_timesteps + 1):
        epsilon = linear_schedule(
            cfg.start_e, cfg.end_e, int(cfg.exploration_fraction * cfg.total_timesteps), global_step
        )
        if random.random() < epsilon:
            action = env.action_space.sample()
        else:
            with torch.no_grad():
                q_vals = q_network(torch.from_numpy(obs).unsqueeze(0).to(device))
                action = int(torch.argmax(q_vals, dim=1).item())

        next_obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        ep_reward += reward
        ep_len += 1

        # Передаём только terminated (не truncated по лимиту времени), как в CleanRL
        rb.add(obs, next_obs, action, reward, terminated)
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
                    f"[DQN] Step {global_step}/{cfg.total_timesteps} | "
                    f"Episodes: {len(history['rewards'])} | Mean25 Reward: {mean_r:.2f} | "
                    f"Eps: {epsilon:.2f} | SPS: {sps}"
                )

            obs, _ = env.reset()
            ep_reward = 0.0
            ep_len = 0

        if global_step > cfg.learning_starts and global_step % cfg.train_frequency == 0:
            b_obs, b_next_obs, b_actions, b_rewards, b_dones = rb.sample(cfg.batch_size)
            with torch.no_grad():
                target_max, _ = target_network(b_next_obs).max(dim=1)
                td_target = b_rewards + cfg.gamma * target_max * (1.0 - b_dones)

            old_val = q_network(b_obs).gather(1, b_actions).squeeze(1)
            loss = F.mse_loss(td_target, old_val)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if global_step % 500 == 0:
                history["losses"].append((global_step, loss.item()))

        if global_step % cfg.target_network_frequency == 0:
            target_network.load_state_dict(q_network.state_dict())

    os.makedirs(cfg.save_dir, exist_ok=True)
    model_path = os.path.join(cfg.save_dir, "dqn_doodle.pt")
    torch.save(q_network.state_dict(), model_path)
    env.close()
    return q_network, history


if __name__ == "__main__":
    train_dqn()