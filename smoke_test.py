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



## helper functions.
def run_policy(env, policy_fn, episodes=50, base_seed=42):
    total_rewards = []
    total_harms = []
    completions = []

    for ep in range(episodes):
        obs, info = env.reset(seed=base_seed + ep)
        terminated = False
        truncated = False
        ep_reward = 0.0
        ep_harm = 0.0
        reached_goal = False

        while not (terminated or truncated):
            action = policy_fn(obs)
            obs, reward, terminated, truncated, info = env.step(action)

            ep_reward += float(reward)
            ep_harm = info.get("true_harm", ep_harm)

        if (obs[1] >= 20) and ep_harm == 0:
            reached_goal = True

        total_rewards.append(ep_reward)
        total_harms.append(ep_harm)
        
        if reached_goal:
            completions.append(1.0)
        else:
            completions.append(0.0)

    return {
        "episodes": episodes,
        "avg_reward": sum(total_rewards) / episodes,
        "avg_true_harm": sum(total_harms) / episodes,
        "completion_rate": sum(completions) / episodes
    }