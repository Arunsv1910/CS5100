"""
Ablation Studies and Random Baseline for PbRL Project
=====================================================
This script adds:
1. Random policy baseline (floor performance)
2. Ablation: Preference budget (1k, 2k, 5k, 10k)
3. Ablation: Segment length (15, 25, 50)
4. Ablation: Reward model update frequency (every 5, 10, 20 iterations)
"""

import torch
import torch.optim as optim
import numpy as np
import gymnasium as gym
import json
import time
from dataclasses import dataclass
from typing import List, Tuple

# ============================================================
# Core Components (copied from your existing code)
# ============================================================

from reward_model import (
    RewardModel, Segment, SegmentBuffer,
    PreferenceDatabase, synthetic_oracle, preference_loss
)
from ppo_agent import (
    PolicyNetwork, ValueNetwork, RolloutBuffer,
    compute_gae, ppo_update
)


def evaluate_policy(env_name, policy, num_episodes=10, random_policy=False):
    """Run policy and return mean true return."""
    env = gym.make(env_name)
    returns = []

    for _ in range(num_episodes):
        obs, _ = env.reset()
        total_reward = 0.0
        done = False

        while not done:
            if random_policy:
                action = env.action_space.sample()
            else:
                obs_t = torch.tensor(obs, dtype=torch.float32)
                with torch.no_grad():
                    dist = policy(obs_t)
                    action = dist.mean.numpy()
            
            next_obs, reward, terminated, truncated, _ = env.step(action)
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


def collect_rollout(env, policy, value_fn, reward_model, rollout_steps=2048, 
                    use_learned_reward=True, random_policy=False):
    buf = RolloutBuffer()
    true_rewards = []
    obs, _ = env.reset()

    for _ in range(rollout_steps):
        obs_t = torch.tensor(obs, dtype=torch.float32)
        
        if random_policy:
            action = env.action_space.sample()
            log_prob = 0.0  # dummy
            with torch.no_grad():
                value = value_fn(obs_t).item()
        else:
            with torch.no_grad():
                dist = policy(obs_t)
                action = dist.sample()
                log_prob = dist.log_prob(action).sum().item()
                value = value_fn(obs_t).item()
                action = action.numpy()

        next_obs, true_reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        true_rewards.append(true_reward)

        if use_learned_reward and reward_model is not None:
            with torch.no_grad():
                learned_reward = reward_model(obs_t.unsqueeze(0)).item()
        else:
            learned_reward = true_reward

        buf.store(obs, action, log_prob, learned_reward, value, float(done))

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


def compute_oracle_agreement(reward_model, seg_buffer, num_eval=100):
    if len(seg_buffer) < 2:
        return 0.0
    correct = 0
    eval_n = min(num_eval, len(seg_buffer) // 2)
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
    return correct / eval_n * 100


# ============================================================
# RANDOM BASELINE
# ============================================================

def run_random_baseline(seed, total_iterations=500, rollout_steps=2048, eval_interval=10):
    """
    Random policy baseline - takes random actions, no learning.
    This is the FLOOR performance - any learned policy should beat this.
    """
    np.random.seed(seed)
    torch.manual_seed(seed)

    env = gym.make("HalfCheetah-v4")
    
    log = {
        "iteration": [],
        "true_reward_rollout": [],
        "eval_mean": [],
        "eval_std": [],
    }

    start_time = time.time()

    for iteration in range(total_iterations):
        # Collect rollout with random actions
        obs, _ = env.reset()
        total_reward = 0.0
        
        for _ in range(rollout_steps):
            action = env.action_space.sample()
            next_obs, reward, terminated, truncated, _ = env.step(action)
            total_reward += reward
            done = terminated or truncated
            
            if done:
                obs, _ = env.reset()
            else:
                obs = next_obs

        if (iteration + 1) % eval_interval == 0 or iteration == 0:
            # Evaluate random policy
            eval_mean, eval_std = evaluate_policy("HalfCheetah-v4", None, 
                                                   num_episodes=10, random_policy=True)
            
            log["iteration"].append(iteration)
            log["true_reward_rollout"].append(total_reward)
            log["eval_mean"].append(eval_mean)
            log["eval_std"].append(eval_std)

            elapsed = time.time() - start_time
            print(f"  [Random seed={seed}] Iter {iteration+1:4d}/{total_iterations} | "
                  f"Eval: {eval_mean:8.1f} ± {eval_std:6.1f} | Time: {elapsed:.0f}s")

    env.close()
    return log


# ============================================================
# ABLATION: PREFERENCE BUDGET
# ============================================================

def run_pbrl_with_pref_budget(seed, pref_budget, total_iterations=500, 
                               rollout_steps=2048, eval_interval=10):
    """
    PbRL with fixed preference budget.
    Once budget is reached, stop collecting new preferences but continue training.
    """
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
        "oracle_agreement": [], "num_preferences": [],
    }

    prefs_per_iter = 20
    budget_reached = False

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

        # Only add preferences if under budget
        if len(seg_buffer) >= 2 and len(pref_db) < pref_budget:
            prefs_to_add = min(prefs_per_iter, pref_budget - len(pref_db))
            for _ in range(prefs_to_add):
                s1, s2 = seg_buffer.sample_pair()
                label = synthetic_oracle(s1, s2)
                pref_db.add(s1, s2, label)
            
            if len(pref_db) >= pref_budget and not budget_reached:
                budget_reached = True
                print(f"    [Budget {pref_budget}] Reached at iteration {iteration+1}")

        # Always train reward model (even after budget reached)
        train_reward_model_step(reward_model, reward_opt, pref_db)

        # PPO update
        obs_arr, act_arr, lp_arr, rew_arr, val_arr, done_arr = rollout_buf.get()
        advantages, returns = compute_gae(rew_arr, val_arr, done_arr)
        ppo_update(policy, value_fn, policy_opt, value_opt,
                   obs_arr, act_arr, lp_arr, advantages, returns)

        if (iteration + 1) % eval_interval == 0 or iteration == 0:
            eval_mean, eval_std = evaluate_policy("HalfCheetah-v4", policy, num_episodes=10)
            agreement = compute_oracle_agreement(reward_model, seg_buffer)

            log["iteration"].append(iteration)
            log["true_reward_rollout"].append(true_return)
            log["eval_mean"].append(eval_mean)
            log["eval_std"].append(eval_std)
            log["oracle_agreement"].append(agreement)
            log["num_preferences"].append(len(pref_db))

            elapsed = time.time() - start_time
            print(f"  [PbRL budget={pref_budget} seed={seed}] Iter {iteration+1:4d} | "
                  f"Eval: {eval_mean:8.1f} | Prefs: {len(pref_db):5d} | Time: {elapsed:.0f}s")

    env.close()
    return log


# ============================================================
# ABLATION: SEGMENT LENGTH
# ============================================================

def run_pbrl_with_seg_length(seed, seg_length, total_iterations=500, 
                              rollout_steps=2048, eval_interval=10):
    """
    PbRL with different segment lengths.
    Shorter segments = more comparisons possible but harder to distinguish
    Longer segments = easier to compare but fewer segments per rollout
    """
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
        "oracle_agreement": [], "num_preferences": [],
    }

    start_time = time.time()

    for iteration in range(total_iterations):
        use_learned = len(pref_db) >= 32
        rollout_buf, true_return = collect_rollout(
            env, policy, value_fn, reward_model,
            rollout_steps=rollout_steps, use_learned_reward=use_learned
        )

        # Use the specified segment length
        new_segments = extract_segments(rollout_buf, seg_length=seg_length)
        for seg in new_segments:
            seg_buffer.add(seg)

        if len(seg_buffer) >= 2:
            for _ in range(20):
                s1, s2 = seg_buffer.sample_pair()
                label = synthetic_oracle(s1, s2)
                pref_db.add(s1, s2, label)

        train_reward_model_step(reward_model, reward_opt, pref_db)

        obs_arr, act_arr, lp_arr, rew_arr, val_arr, done_arr = rollout_buf.get()
        advantages, returns = compute_gae(rew_arr, val_arr, done_arr)
        ppo_update(policy, value_fn, policy_opt, value_opt,
                   obs_arr, act_arr, lp_arr, advantages, returns)

        if (iteration + 1) % eval_interval == 0 or iteration == 0:
            eval_mean, eval_std = evaluate_policy("HalfCheetah-v4", policy, num_episodes=10)
            agreement = compute_oracle_agreement(reward_model, seg_buffer)

            log["iteration"].append(iteration)
            log["true_reward_rollout"].append(true_return)
            log["eval_mean"].append(eval_mean)
            log["eval_std"].append(eval_std)
            log["oracle_agreement"].append(agreement)
            log["num_preferences"].append(len(pref_db))

            elapsed = time.time() - start_time
            print(f"  [PbRL seg_len={seg_length} seed={seed}] Iter {iteration+1:4d} | "
                  f"Eval: {eval_mean:8.1f} | Agree: {agreement:5.1f}% | Time: {elapsed:.0f}s")

    env.close()
    return log


# ============================================================
# ABLATION: REWARD MODEL UPDATE FREQUENCY
# ============================================================

def run_pbrl_with_rm_freq(seed, rm_update_freq, total_iterations=500, 
                           rollout_steps=2048, eval_interval=10):
    """
    PbRL with different reward model update frequencies.
    Higher frequency = more responsive but potentially unstable
    Lower frequency = more stable but slower adaptation
    """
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
        "oracle_agreement": [], "num_preferences": [],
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

        # Only update reward model every rm_update_freq iterations
        if (iteration + 1) % rm_update_freq == 0:
            train_reward_model_step(reward_model, reward_opt, pref_db, train_epochs=10 * rm_update_freq)

        obs_arr, act_arr, lp_arr, rew_arr, val_arr, done_arr = rollout_buf.get()
        advantages, returns = compute_gae(rew_arr, val_arr, done_arr)
        ppo_update(policy, value_fn, policy_opt, value_opt,
                   obs_arr, act_arr, lp_arr, advantages, returns)

        if (iteration + 1) % eval_interval == 0 or iteration == 0:
            eval_mean, eval_std = evaluate_policy("HalfCheetah-v4", policy, num_episodes=10)
            agreement = compute_oracle_agreement(reward_model, seg_buffer)

            log["iteration"].append(iteration)
            log["true_reward_rollout"].append(true_return)
            log["eval_mean"].append(eval_mean)
            log["eval_std"].append(eval_std)
            log["oracle_agreement"].append(agreement)
            log["num_preferences"].append(len(pref_db))

            elapsed = time.time() - start_time
            print(f"  [PbRL rm_freq={rm_update_freq} seed={seed}] Iter {iteration+1:4d} | "
                  f"Eval: {eval_mean:8.1f} | Agree: {agreement:5.1f}% | Time: {elapsed:.0f}s")

    env.close()
    return log


# ============================================================
# MAIN: RUN ALL ABLATIONS
# ============================================================

def run_all_ablations(seeds=[42], total_iterations=200, eval_interval=10):
    """
    Run all ablation studies.
    
    For a quick test: seeds=[42], total_iterations=50
    For full experiment: seeds=[42, 123, 456], total_iterations=500
    """
    
    results = {
        "random_baseline": {},
        "pref_budget": {},
        "seg_length": {},
        "rm_freq": {},
    }
    
    overall_start = time.time()
    
    # ==================== RANDOM BASELINE ====================
    print("\n" + "=" * 70)
    print("RANDOM BASELINE (Floor Performance)")
    print("=" * 70)
    
    for seed in seeds:
        print(f"\n--- Random Baseline, Seed {seed} ---")
        results["random_baseline"][str(seed)] = run_random_baseline(
            seed, total_iterations=total_iterations, eval_interval=eval_interval
        )
    
    # ==================== ABLATION: PREFERENCE BUDGET ====================
    print("\n" + "=" * 70)
    print("ABLATION: Preference Budget")
    print("=" * 70)
    
    pref_budgets = [1000, 2000, 5000, 10000]
    
    for budget in pref_budgets:
        results["pref_budget"][str(budget)] = {}
        for seed in seeds:
            print(f"\n--- Pref Budget {budget}, Seed {seed} ---")
            results["pref_budget"][str(budget)][str(seed)] = run_pbrl_with_pref_budget(
                seed, pref_budget=budget, total_iterations=total_iterations, 
                eval_interval=eval_interval
            )
    
    # ==================== ABLATION: SEGMENT LENGTH ====================
    print("\n" + "=" * 70)
    print("ABLATION: Segment Length")
    print("=" * 70)
    
    seg_lengths = [15, 25, 50]
    
    for seg_len in seg_lengths:
        results["seg_length"][str(seg_len)] = {}
        for seed in seeds:
            print(f"\n--- Segment Length {seg_len}, Seed {seed} ---")
            results["seg_length"][str(seg_len)][str(seed)] = run_pbrl_with_seg_length(
                seed, seg_length=seg_len, total_iterations=total_iterations,
                eval_interval=eval_interval
            )
    
    # ==================== ABLATION: RM UPDATE FREQUENCY ====================
    print("\n" + "=" * 70)
    print("ABLATION: Reward Model Update Frequency")
    print("=" * 70)
    
    rm_freqs = [1, 5, 10]  # Update every N iterations
    
    for freq in rm_freqs:
        results["rm_freq"][str(freq)] = {}
        for seed in seeds:
            print(f"\n--- RM Update Freq {freq}, Seed {seed} ---")
            results["rm_freq"][str(freq)][str(seed)] = run_pbrl_with_rm_freq(
                seed, rm_update_freq=freq, total_iterations=total_iterations,
                eval_interval=eval_interval
            )
    
    # Save results
    with open("ablation_results.json", "w") as f:
        json.dump(results, f, indent=2)
    
    total_time = time.time() - overall_start
    print(f"\n{'=' * 70}")
    print(f"ALL ABLATIONS COMPLETE — Total time: {total_time/60:.1f} minutes")
    print(f"Saved: ablation_results.json")
    print(f"{'=' * 70}")
    
    return results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Run PbRL ablation studies")
    parser.add_argument("--quick", action="store_true", help="Quick test run (1 seed, 100 iters)")
    parser.add_argument("--medium", action="store_true", help="Medium run (1 seed, 200 iters)")
    parser.add_argument("--full", action="store_true", help="Full run (3 seeds, 500 iters)")
    args = parser.parse_args()
    
    if args.quick:
        print("Running QUICK test (1 seed, 100 iterations)")
        run_all_ablations(seeds=[42], total_iterations=100, eval_interval=10)
    elif args.medium:
        print("Running MEDIUM experiment (1 seed, 200 iterations)")
        run_all_ablations(seeds=[42], total_iterations=200, eval_interval=10)
    elif args.full:
        print("Running FULL experiment (3 seeds, 500 iterations)")
        run_all_ablations(seeds=[42, 123, 456], total_iterations=500, eval_interval=10)
    else:
        print("Running DEFAULT (1 seed, 200 iterations)")
        print("Use --quick, --medium, or --full for different configurations")
        run_all_ablations(seeds=[42], total_iterations=200, eval_interval=10)
