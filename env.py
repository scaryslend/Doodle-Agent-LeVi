import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pygame

class SB3DoodleJumpEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 60}

    def __init__(self, render_mode=None, screen_width=400, screen_height=600):
        super().__init__()
        self.WIDTH = screen_width
        self.HEIGHT = screen_height
        self.render_mode = render_mode
        self.GRAVITY = 0.4
        self.JUMP_FORCE = 10
        self.PLAYER_SPEED = 7
        self.MAX_PLATFORMS = 8
        
        self.action_space = spaces.Discrete(3)
        self.observation_space = spaces.Box(
            low=np.array([-self.WIDTH, -self.HEIGHT, -self.PLAYER_SPEED, -20.0], dtype=np.float32),
            high=np.array([self.WIDTH, self.HEIGHT, self.PLAYER_SPEED, 20.0], dtype=np.float32),
            dtype=np.float32
        )
        
        self.screen = None
        self.clock = None
        self.last_platform_y = None
        self.jump_count_on_platform = 0
        
        if self.render_mode == "human":
            pygame.init()
            self.screen = pygame.display.set_mode((self.WIDTH, self.HEIGHT))
            pygame.display.set_caption("Doodle Jump AI (SB3)")
            self.clock = pygame.time.Clock()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.player_x = self.WIDTH / 2
        self.player_y = self.HEIGHT - 150
        self.player_vx = 0.0
        self.player_vy = 0.0
        self.max_y_achieved = self.HEIGHT - 150
        
        self.last_platform_y = None
        self.jump_count_on_platform = 0
        
        self.platforms = [[self.WIDTH / 2, self.HEIGHT - 100]]
        while len(self.platforms) < self.MAX_PLATFORMS:
            self._generate_platform()
            
        return self._get_obs(), {}

    def _generate_platform(self):
        lowest_y = self.platforms[-1][1] if self.platforms else self.HEIGHT
        x = np.random.randint(40, self.WIDTH - 40)
        y = lowest_y - np.random.randint(70, 110) 
        self.platforms.append([x, y])

    def _get_obs(self):
        if self.platforms:
            def toroid_dist(p):
                dx = p[0] - self.player_x
                if dx > self.WIDTH / 2: dx -= self.WIDTH
                elif dx < -self.WIDTH / 2: dx += self.WIDTH
                return dx**2 + (p[1] - self.player_y)**2

            closest_plat = min(self.platforms, key=toroid_dist)
        else:
            closest_plat = [self.WIDTH / 2, self.HEIGHT / 2]
            
        dx = closest_plat[0] - self.player_x
        if dx > self.WIDTH / 2: dx -= self.WIDTH
        elif dx < -self.WIDTH / 2: dx += self.WIDTH
        
        dy = closest_plat[1] - self.player_y
        
        return np.array([dx, dy, self.player_vx, self.player_vy], dtype=np.float32)

    def step(self, action):
        reward = -0.05
        terminated = False
        truncated = False
        old_player_y = self.player_y
        
        if action == 1: 
            self.player_vx = -self.PLAYER_SPEED
        elif action == 2: 
            self.player_vx = self.PLAYER_SPEED
        else: 
            self.player_vx *= 0.75
        
        self.player_vy += self.GRAVITY 
        self.player_x += self.player_vx
        self.player_y += self.player_vy
        
        if self.player_x < 0: self.player_x = self.WIDTH
        elif self.player_x > self.WIDTH: self.player_x = 0
        
        if self.player_vy > 0:
            for plat in self.platforms:
                if (plat[0] - 35 < self.player_x < plat[0] + 35):
                    if old_player_y <= plat[1] <= self.player_y + 2:
                        self.player_vy = -self.JUMP_FORCE
                        self.player_y = plat[1]
                        
                        if self.last_platform_y == plat[1]:
                            self.jump_count_on_platform += 1
                            if self.jump_count_on_platform > 1:
                                terminated = True
                                reward = -20.0
                                return self._get_obs(), reward, terminated, truncated, {"height": int(self.max_y_achieved)}
                        else:
                            self.last_platform_y = plat[1]
                            self.jump_count_on_platform = 1
                            reward += 10.0
                        break
                    
        if self.player_y < self.HEIGHT / 2:
            diff = self.HEIGHT / 2 - self.player_y
            self.player_y = self.HEIGHT / 2
            for plat in self.platforms:
                plat[1] += diff
            if self.last_platform_y is not None:
                self.last_platform_y += diff
            self.max_y_achieved += diff
            reward += np.clip(diff * 0.1, 0, 10.0)
            
        self.platforms = [p for p in self.platforms if p[1] < self.HEIGHT]
        while len(self.platforms) < self.MAX_PLATFORMS:
            self._generate_platform()
            
        if self.player_y > self.HEIGHT + 20:
            terminated = True
            reward = -30.0
            return self._get_obs(), reward, terminated, truncated, {"height": int(self.max_y_achieved)}
            
        if self.render_mode == "human":
            self.render()
            
        return self._get_obs(), reward, terminated, truncated, {"height": int(self.max_y_achieved)}

    def render(self):
        if self.screen is None: return
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit(); self.screen = None; return
        if self.screen is not None:
            self.screen.fill((247, 245, 235))
            for plat in self.platforms:
                pygame.draw.rect(self.screen, (106, 191, 75), (plat[0] - 30, plat[1], 60, 12), border_radius=4)
            if 0 <= self.player_y <= self.HEIGHT:
                pygame.draw.circle(self.screen, (222, 100, 80), (int(self.player_x), int(self.player_y)), 15)
            pygame.display.flip()
            self.clock.tick(self.metadata["render_fps"])

    def close(self):
        if self.screen is not None: pygame.quit(); self.screen = None