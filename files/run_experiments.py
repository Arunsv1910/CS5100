import torch
import torch.optim as optim
import numpy as np
import gymnasium as gym
import json
import time

from reward_model import (
    RewardModel, Segment, SegmentBuffer,
    PreferenceDatabase, synthetic_oracle, preference_loss
)
from ppo_agent import (
    PolicyNetwork, ValueNetwork, RolloutBuffer,
    compute_gae, ppo_update
)


def evaluate_policy(env_name, policy, num_episodes=10):
    """Run policy without exploration noise and return mean true return."""
    env = gym.make(env_name)
    returns = []

    for _ in range(num_episodes):
        obs, _ = env.reset()
        total_reward = 0.0
        done = False

        while not done:
            obs_t = torch.tensor(obs, dtype=torch.float32)
            with torch.no_grad():
                dist = policy(obs_t)
                action = dist.mean  # deterministic — no sampling noise
            next_obs, reward, terminated, truncated, _ = env.step(action.numpy())
            total_reward += reward
            done = terminated or truncated
            obs = next_obs

        returns.append(total_reward)

    env.close()
    return np.mean(returns), np.std(returns)


def extract_segments(rollout_buffer, seg_length=25):
    obs_arr, act_arr, _, rew_arr, _, _ = rollout_buffer.get()
    segments = []
    num_full = len(obs_arr) // seg_length
    for i in range(num_full):
        s = i * seg_length
        e = s + seg_length
        segments.append(Segment(
            observations=obs_arr[s:e],
            actions=act_arr[s:e],
            rewards=rew_arr[s:e]
        ))
    return segments


def collect_rollout(env, policy, value_fn, reward_model, rollout_steps=2048, use_learned_reward=True):
    buf = RolloutBuffer()
    true_rewards = []
    obs, _ = env.reset()

    for _ in range(rollout_steps):
        obs_t = torch.tensor(obs, dtype=torch.float32)
        with torch.no_grad():
            dist = policy(obs_t)
            action = dist.sample()
            log_prob = dist.log_prob(action).sum()
            value = value_fn(obs_t)

        next_obs, true_reward, terminated, truncated, _ = env.step(action.numpy())
        done = terminated or truncated
        true_rewards.append(true_reward)

        if use_learned_reward:
            with torch.no_grad():
                learned_reward = reward_model(obs_t.unsqueeze(0)).item()
        else:
            learned_reward = true_reward

        buf.store(obs, action.numpy(), log_prob.item(), learned_reward, value.item(), float(done))

        if done:
            obs, _ = env.reset()
        else:
            obs = next_obs

    return buf, np.sum(true_rewards)


def train_reward_model_step(reward_model, reward_optimizer, pref_db, batch_size=32, train_epochs=10):
    if len(pref_db) < batch_size:
        return 0.0
    total_loss = 0.0
    for _ in range(train_epochs):
        batch = pref_db.sample_batch(batch_size)
        loss = preference_loss(reward_model, batch)
        reward_optimizer.zero_grad()
        loss.backward()
        reward_optimizer.step()
        total_loss += loss.item()
    return total_loss / train_epochs


def compute_reward_correlation(reward_model, seg_buffer, num_samples=200):
    """Pearson correlation between predicted and true segment rewards."""
    if len(seg_buffer) < 2:
        return 0.0
    n = min(num_samples, len(seg_buffer))
    indices = np.random.choice(len(seg_buffer), size=n, replace=False)
    true_sums = []
    pred_sums = []
    for idx in indices:
        seg = seg_buffer.segments[idx]
        true_sums.append(seg.rewards.sum())
        with torch.no_grad():
            obs_t = torch.tensor(seg.observations, dtype=torch.float32)
            pred_sums.append(reward_model(obs_t).sum().item())
    if np.std(true_sums) < 1e-8 or np.std(pred_sums) < 1e-8:
        return 0.0
    return float(np.corrcoef(true_sums, pred_sums)[0, 1])


def run_pbrl_experiment(seed, total_iterations=500, rollout_steps=2048, eval_interval=10):
    np.random.seed(seed)
    torch.manual_seed(seed)

    env = gym.make("HalfCheetah-v4")
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]

    policy = PolicyNetwork(obs_dim, act_dim)
    value_fn = ValueNetwork(obs_dim)
    reward_model = RewardModel(obs_dim)

    policy_opt = optim.Adam(policy.parameters(), lr=3e-4)
    value_opt = optim.Adam(value_fn.parameters(), lr=1e-3)
    reward_opt = optim.Adam(reward_model.parameters(), lr=1e-3)

    seg_buffer = SegmentBuffer()
    pref_db = PreferenceDatabase()

    log = {
        "iteration": [], "true_reward_rollout": [],
        "eval_mean": [], "eval_std": [],
        "reward_model_loss": [], "oracle_agreement": [],
        "reward_correlation": [], "num_preferences": [],
        "policy_loss": [], "value_loss": [],
    }

    start_time = time.time()

    for iteration in range(total_iterations):
        use_learned = len(pref_db) >= 32
        rollout_buf, true_return = collect_rollout(
            env, policy, value_fn, reward_model,
            rollout_steps=rollout_steps, use_learned_reward=use_learned
        )

        new_segments = extract_segments(rollout_buf, seg_length=25)
        for seg in new_segments:
            seg_buffer.add(seg)

        if len(seg_buffer) >= 2:
            for _ in range(20):
                s1, s2 = seg_buffer.sample_pair()
                label = synthetic_oracle(s1, s2)
                pref_db.add(s1, s2, label)

        rm_loss = train_reward_model_step(reward_model, reward_opt, pref_db)

        obs_arr, act_arr, lp_arr, rew_arr, val_arr, done_arr = rollout_buf.get()
        advantages, returns = compute_gae(rew_arr, val_arr, done_arr)
        p_loss, v_loss = ppo_update(policy, value_fn, policy_opt, value_opt,
                                     obs_arr, act_arr, lp_arr, advantages, returns)

        # Evaluate and compute diagnostics at intervals
        if (iteration + 1) % eval_interval == 0 or iteration == 0:
            eval_mean, eval_std = evaluate_policy("HalfCheetah-v4", policy, num_episodes=10)
            agreement = 0.0
            if len(seg_buffer) >= 2:
                correct = 0
                eval_n = min(100, len(seg_buffer) // 2)
                for _ in range(eval_n):
                    s1, s2 = seg_buffer.sample_pair()
                    ol = synthetic_oracle(s1, s2)
                    with torch.no_grad():
                        o1 = torch.tensor(s1.observations, dtype=torch.float32)
                        o2 = torch.tensor(s2.observations, dtype=torch.float32)
                        r1 = reward_model(o1).sum().item()
                        r2 = reward_model(o2).sum().item()
                    pred = (1.0, 0.0) if r1 > r2 else ((0.0, 1.0) if r2 > r1 else (0.5, 0.5))
                    if pred == ol:
                        correct += 1
                agreement = correct / eval_n * 100

            corr = compute_reward_correlation(reward_model, seg_buffer)

            log["iteration"].append(iteration)
            log["true_reward_rollout"].append(true_return)
            log["eval_mean"].append(eval_mean)
            log["eval_std"].append(eval_std)
            log["reward_model_loss"].append(rm_loss)
            log["oracle_agreement"].append(agreement)
            log["reward_correlation"].append(corr)
            log["num_preferences"].append(len(pref_db))
            log["policy_loss"].append(p_loss)
            log["value_loss"].append(v_loss)

            elapsed = time.time() - start_time
            print(f"  [PbRL seed={seed}] Iter {iteration+1:4d}/{total_iterations} | "
                  f"Eval: {eval_mean:8.1f} ± {eval_std:6.1f} | "
                  f"Agreement: {agreement:5.1f}% | Corr: {corr:.3f} | "
                  f"Time: {elapsed:.0f}s")

    env.close()
    torch.save(policy.state_dict(), f"pbrl_policy_seed{seed}.pt")
    torch.save(reward_model.state_dict(), f"pbrl_reward_model_seed{seed}.pt")
    return log


def run_baseline_experiment(seed, total_iterations=500, rollout_steps=2048, eval_interval=10):
    np.random.seed(seed)
    torch.manual_seed(seed)

    env = gym.make("HalfCheetah-v4")
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]

    policy = PolicyNetwork(obs_dim, act_dim)
    value_fn = ValueNetwork(obs_dim)
    policy_opt = optim.Adam(policy.parameters(), lr=3e-4)
    value_opt = optim.Adam(value_fn.parameters(), lr=1e-3)

    log = {"iteration": [], "true_reward_rollout": [],
           "eval_mean": [], "eval_std": [],
           "policy_loss": [], "value_loss": []}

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

        if (iteration + 1) % eval_interval == 0 or iteration == 0:
            eval_mean, eval_std = evaluate_policy("HalfCheetah-v4", policy, num_episodes=10)

            log["iteration"].append(iteration)
            log["true_reward_rollout"].append(total_reward)
            log["eval_mean"].append(eval_mean)
            log["eval_std"].append(eval_std)
            log["policy_loss"].append(p_loss)
            log["value_loss"].append(v_loss)

            elapsed = time.time() - start_time
            print(f"  [Baseline seed={seed}] Iter {iteration+1:4d}/{total_iterations} | "
                  f"Eval: {eval_mean:8.1f} ± {eval_std:6.1f} | "
                  f"Time: {elapsed:.0f}s")

    env.close()
    torch.save(policy.state_dict(), f"baseline_policy_seed{seed}.pt")
    return log


if __name__ == "__main__":
    SEEDS = [42, 123, 456]
    TOTAL_ITERS = 500
    EVAL_INTERVAL = 10

    all_results = {"pbrl": {}, "baseline": {}}

    print("=" * 70)
    print("FULL EXPERIMENT SUITE")
    print(f"Seeds: {SEEDS}")
    print(f"Iterations per run: {TOTAL_ITERS}")
    print(f"Total runs: {len(SEEDS)} PbRL + {len(SEEDS)} Baseline = {2*len(SEEDS)}")
    print("=" * 70)

    overall_start = time.time()

    for seed in SEEDS:
        print(f"\n{'='*70}")
        print(f"BASELINE — Seed {seed}")
        print(f"{'='*70}")
        all_results["baseline"][seed] = run_baseline_experiment(
            seed, total_iterations=TOTAL_ITERS, eval_interval=EVAL_INTERVAL
        )

    for seed in SEEDS:
        print(f"\n{'='*70}")
        print(f"PbRL — Seed {seed}")
        print(f"{'='*70}")
        all_results["pbrl"][seed] = run_pbrl_experiment(
            seed, total_iterations=TOTAL_ITERS, eval_interval=EVAL_INTERVAL
        )

    # Save all results
    # Convert int keys to string for JSON
    save_data = {
        "pbrl": {str(k): v for k, v in all_results["pbrl"].items()},
        "baseline": {str(k): v for k, v in all_results["baseline"].items()},
    }
    with open("full_experiment_results.json", "w") as f:
        json.dump(save_data, f, indent=2)

    total_time = time.time() - overall_start
    print(f"\n{'='*70}")
    print(f"ALL EXPERIMENTS COMPLETE — Total time: {total_time/60:.1f} minutes")
    print(f"Saved: full_experiment_results.json")
    print(f"{'='*70}")

