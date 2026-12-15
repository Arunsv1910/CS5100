import torch
import torch.optim as optim
import numpy as np
import gymnasium as gym
import json
import time

from ppo_agent import (
    PolicyNetwork, ValueNetwork, RolloutBuffer,
    compute_gae, ppo_update
)

def run_ppo_baseline(total_iterations=50, rollout_steps=2048, seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)

    env = gym.make("HalfCheetah-v4")
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]

    policy = PolicyNetwork(obs_dim, act_dim)
    value_fn = ValueNetwork(obs_dim)
    policy_opt = optim.Adam(policy.parameters(), lr=3e-4)
    value_opt = optim.Adam(value_fn.parameters(), lr=1e-3)

    log = {"iteration": [], "true_reward": [], "policy_loss": [], "value_loss": []}

    print("=" * 60)
    print("PPO BASELINE — TRUE REWARD")
    print(f"Iterations: {total_iterations}, Steps/iter: {rollout_steps}")
    print("=" * 60)

    start_time = time.time()

    for iteration in range(total_iterations):
        buf = RolloutBuffer()
        obs, _ = env.reset()
        total_reward = 0.0

        for _ in range(rollout_steps):
            obs_t = torch.tensor(obs, dtype=torch.float32)
            with torch.no_grad():
                dist = policy(obs_t)
                action = dist.sample()
                log_prob = dist.log_prob(action).sum()
                value = value_fn(obs_t)

            next_obs, reward, terminated, truncated, _ = env.step(action.numpy())
            done = terminated or truncated
            total_reward += reward
            buf.store(obs, action.numpy(), log_prob.item(), reward, value.item(), float(done))

            if done:
                obs, _ = env.reset()
            else:
                obs = next_obs

        obs_arr, act_arr, lp_arr, rew_arr, val_arr, done_arr = buf.get()
        advantages, returns = compute_gae(rew_arr, val_arr, done_arr)
        p_loss, v_loss = ppo_update(policy, value_fn, policy_opt, value_opt,
                                     obs_arr, act_arr, lp_arr, advantages, returns)

        log["iteration"].append(iteration)
        log["true_reward"].append(total_reward)
        log["policy_loss"].append(p_loss)
        log["value_loss"].append(v_loss)

        if (iteration + 1) % 5 == 0 or iteration == 0:
            elapsed = time.time() - start_time
            print(f"Iter {iteration+1:3d}/{total_iterations} | "
                  f"True Return: {total_reward:8.1f} | "
                  f"Time: {elapsed:.0f}s")

    with open("baseline_log.json", "w") as f:
        json.dump(log, f, indent=2)

    torch.save(policy.state_dict(), "baseline_policy.pt")
    print(f"\nDone. Final return: {total_reward:.1f}")
    print("Saved: baseline_log.json, baseline_policy.pt")
    env.close()
    return log

if __name__ == "__main__":
    run_ppo_baseline(total_iterations=50)

