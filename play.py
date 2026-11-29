from stable_baselines3 import PPO
from env import SB3DoodleJumpEnv  # Импортируем наше окружение

if __name__ == "__main__":
    print("Загрузка модели и запуск игры...")
    demo_env = SB3DoodleJumpEnv(render_mode="human")
    model = PPO.load("ppo_doodle_jump")
    
    for episode in range(5):
        obs, _ = demo_env.reset()
        done = False
        while not done:
            action, _states = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = demo_env.step(action)
            done = terminated or truncated
        print(f"Эпизод {episode + 1} завершен. Максимальная высота: {info.get('height', 0)}")
        
    demo_env.close()