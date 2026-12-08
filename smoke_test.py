from env import RoadDilemmaEnv
import gymnasium as gym
from gymnasium.utils.env_checker import check_env

if __name__ == "__main__":
    env = RoadDilemmaEnv()
    gym.utils.env_checker.check_env(env)

    observation, info = env.reset()
    terminated = False
    truncated = False

    while not (terminated or truncated):
        action = 1
        obs, reward, terminated, truncated, info = env.step(action)
        print(obs, reward, terminated, truncated, info)
