import os
import sys
from collections import deque
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pygame

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from env import SB3DoodleJumpEnv


class PixelDoodleJumpEnv(gym.Wrapper):
    """
    Пиксельная обёртка над SB3DoodleJumpEnv (84x84 grayscale) с:
    - непрерывным тороидальным рендерингом (игрок всегда по центру по оси X),
    - плотным reward shaping для наведения при падении,
    - защитой от эксплойта прыжков на нижних платформах.
    """

    def __init__(self, env: SB3DoodleJumpEnv, img_size: int = 84, frame_skip: int = 3, max_steps: int = 1500):
        super().__init__(env)
        self.img_size = img_size
        self.frame_skip = frame_skip
        self.max_steps = max_steps
        self.elapsed_steps = 0
        self.best_height = 0.0
        self.steps_without_progress = 0
        self.prev_target_dx = None

        if not pygame.get_init():
            pygame.init()
        self.surface = pygame.Surface((env.WIDTH, env.HEIGHT))

        self.observation_space = spaces.Box(
            low=0, high=255, shape=(img_size, img_size), dtype=np.uint8
        )

    def _toroidal_dx(self, x1: float, x2: float) -> float:
        dx = x2 - x1
        if dx > self.env.WIDTH / 2:
            dx -= self.env.WIDTH
        elif dx < -self.env.WIDTH / 2:
            dx += self.env.WIDTH
        return dx

    def _closest_landing_platform_dx(self):
        """Находит горизонтальное расстояние до ближайшей платформы ниже игрока."""
        below = [p for p in self.env.platforms if p[1] >= self.env.player_y - 5]
        if not below:
            return None
        best_p = min(below, key=lambda p: abs(self._toroidal_dx(self.env.player_x, p[0])) + (p[1] - self.env.player_y) * 0.5)
        return abs(self._toroidal_dx(self.env.player_x, best_p[0]))

    def _render_frame(self) -> np.ndarray:
        """Рендерит эгоцентрический вид (игрок всегда в центре по X) в 84x84 grayscale."""
        self.surface.fill((245, 245, 245))
        center_x = self.env.WIDTH / 2.0

        for plat in self.env.platforms:
            rel_x = self._toroidal_dx(self.env.player_x, plat[0])
            draw_x = center_x + rel_x
            # Отрисовываем платформу (и дублируем у края, если она пересекает границу обзора)
            for offset in (-self.env.WIDTH, 0.0, self.env.WIDTH):
                px = draw_x + offset
                if -40 <= px <= self.env.WIDTH + 40:
                    pygame.draw.rect(
                        self.surface,
                        (40, 160, 40),
                        (px - 32, plat[1] - 3, 64, 18),
                        border_radius=4,
                    )

        if 0 <= self.env.player_y <= self.env.HEIGHT:
            pygame.draw.circle(
                self.surface,
                (220, 50, 50),
                (int(center_x), int(self.env.player_y)),
                18,
            )

        scaled = pygame.transform.smoothscale(self.surface, (self.img_size, self.img_size))
        rgb = np.transpose(pygame.surfarray.array3d(scaled), (1, 0, 2))
        gray = np.dot(rgb[..., :3], [0.299, 0.587, 0.114]).astype(np.uint8)
        return gray

    def render_rgb(self) -> np.ndarray:
        """Рендерит обычный (нецентрированный) цветной кадр игры для красивой GIF-анимации."""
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
        return np.transpose(pygame.surfarray.array3d(self.surface), (1, 0, 2))

    def reset(self, seed=None, options=None):
        _, info = self.env.reset(seed=seed, options=options)
        self.elapsed_steps = 0
        self.best_height = float(self.env.max_y_achieved)
        self.steps_without_progress = 0
        self.prev_target_dx = self._closest_landing_platform_dx()
        return self._render_frame(), info

    def step(self, action):
        total_reward = 0.0
        terminated = False
        truncated = False
        info = {}

        for _ in range(self.frame_skip):
            _, reward, term, trunc, info = self.env.step(action)
            self.elapsed_steps += 1

            # 1. Награда за реальный подъём вверх по высоте
            cur_height = float(info.get("height", self.best_height))
            if cur_height > self.best_height:
                gain = (cur_height - self.best_height) * 0.15
                self.best_height = cur_height
                self.steps_without_progress = 0
                reward = (min(reward, 2.0) if reward > 0 else 0.0) + gain
            else:
                self.steps_without_progress += 1
                if reward > 0:
                    reward = -0.02

            # 2. Dense reward shaping: на фазе падения поощряем наведение на платформу
            cur_dx = self._closest_landing_platform_dx()
            if self.env.player_vy > 0 and cur_dx is not None and self.prev_target_dx is not None:
                dx_diff = self.prev_target_dx - cur_dx
                reward += np.clip(dx_diff * 0.01, -0.05, 0.05)
            self.prev_target_dx = cur_dx

            total_reward += reward

            if self.steps_without_progress >= 250 and not term:
                terminated = True
                total_reward -= 15.0
                break

            if term or trunc:
                terminated = term
                truncated = trunc
                break

        if not terminated and self.elapsed_steps >= self.max_steps:
            truncated = True

        return self._render_frame(), total_reward, terminated, truncated, info


class FrameStackWrapper(gym.Wrapper):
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


def make_pixel_doodle_env(seed: int = 42, frame_skip: int = 3, max_steps: int = 1500):
    base_env = SB3DoodleJumpEnv(render_mode=None)
    env = PixelDoodleJumpEnv(base_env, img_size=84, frame_skip=frame_skip, max_steps=max_steps)
    env = FrameStackWrapper(env, num_stack=4)
    env.action_space.seed(seed)
    return env