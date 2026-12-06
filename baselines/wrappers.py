import os
import sys
from collections import deque
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pygame

# Добавляем корень репозитория в путь, чтобы импортировать env.py
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from env import SB3DoodleJumpEnv


class PixelDoodleJumpEnv(gym.Wrapper):
    """
    Переводит SB3DoodleJumpEnv на пиксельные наблюдения (84x84 grayscale)
    с пропуском кадров (frame_skip) и ограничением длины эпизода.
    """

    def __init__(self, env: SB3DoodleJumpEnv, img_size: int = 84, frame_skip: int = 2, max_steps: int = 2000):
        super().__init__(env)
        self.img_size = img_size
        self.frame_skip = frame_skip
        self.max_steps = max_steps
        self.elapsed_steps = 0

        if not pygame.get_init():
            pygame.init()
        self.surface = pygame.Surface((env.WIDTH, env.HEIGHT))

        self.observation_space = spaces.Box(
            low=0, high=255, shape=(img_size, img_size), dtype=np.uint8
        )

    def _render_frame(self) -> np.ndarray:
        """Рендерит текущее состояние в grayscale массив (img_size, img_size)."""
        self.surface.fill((247, 245, 235))
        for plat in self.env.platforms:
            pygame.draw.rect(
                self.surface,
                (106, 191, 75),
                (plat[0] - 30, plat[1], 60, 12),
                border_radius=4,
            )
        if 0 <= self.env.player_y <= self.env.HEIGHT:
            pygame.draw.circle(
                self.surface,
                (222, 100, 80),
                (int(self.env.player_x), int(self.env.player_y)),
                15,
            )

        scaled = pygame.transform.smoothscale(self.surface, (self.img_size, self.img_size))
        # pygame хранит массив в формате (W, H, 3) -> транспонируем в (H, W, 3)
        rgb = np.transpose(pygame.surfarray.array3d(scaled), (1, 0, 2))
        # Стандартные веса перевода RGB -> Grayscale
        gray = np.dot(rgb[..., :3], [0.299, 0.587, 0.114]).astype(np.uint8)
        return gray

    def render_rgb(self) -> np.ndarray:
        """Возвращает полноразмерный цветной кадр (H, W, 3) для записи GIF/видео."""
        self._render_frame()
        return np.transpose(pygame.surfarray.array3d(self.surface), (1, 0, 2))

    def reset(self, seed=None, options=None):
        _, info = self.env.reset(seed=seed, options=options)
        self.elapsed_steps = 0
        return self._render_frame(), info

    def step(self, action):
        total_reward = 0.0
        terminated = False
        truncated = False
        info = {}

        for _ in range(self.frame_skip):
            _, reward, term, trunc, info = self.env.step(action)
            total_reward += reward
            self.elapsed_steps += 1
            if term or trunc:
                terminated = term
                truncated = trunc
                break

        if not terminated and self.elapsed_steps >= self.max_steps:
            truncated = True

        return self._render_frame(), total_reward, terminated, truncated, info


class FrameStackWrapper(gym.Wrapper):
    """Склеивает k последних кадров в тензор формы (k, H, W) типа uint8."""

    def __init__(self, env: gym.Env, num_stack: int = 4):
        super().__init__(env)
        self.num_stack = num_stack
        self.frames = deque(maxlen=num_stack)

        h, w = env.observation_space.shape
        self.observation_space = spaces.Box(
            low=0, high=255, shape=(num_stack, h, w), dtype=np.uint8
        )

    def reset(self, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        for _ in range(self.num_stack):
            self.frames.append(obs)
        return np.stack(self.frames, axis=0), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.frames.append(obs)
        return np.stack(self.frames, axis=0), reward, terminated, truncated, info


def make_pixel_doodle_env(seed: int = 42, frame_skip: int = 2, max_steps: int = 2000):
    base_env = SB3DoodleJumpEnv(render_mode=None)
    env = PixelDoodleJumpEnv(base_env, img_size=84, frame_skip=frame_skip, max_steps=max_steps)
    env = FrameStackWrapper(env, num_stack=4)
    env.action_space.seed(seed)
    return env