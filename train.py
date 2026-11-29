from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from env import SB3DoodleJumpEnv  # Импортируем наше окружение

if __name__ == "__main__":
    env = SB3DoodleJumpEnv()
    check_env(env, warn=True)
    
    model = PPO(
        "MlpPolicy", 
        env, 
        verbose=1, 
        learning_rate=1e-4,
        n_steps=4096,
        batch_size=128,
        gamma=0.99,
        ent_coef=0.02,
        gae_lambda=0.95
    )
    
    print("Запуск обучения...")
    model.learn(total_timesteps=350000)
    model.save("ppo_doodle_jump")
    print("Модель сохранена в ppo_doodle_jump.zip")