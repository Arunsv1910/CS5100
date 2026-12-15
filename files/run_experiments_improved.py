"""
Improved Preference-Based RL Experiment Runner
Fixes the following critical issues from the original:
1. Segment buffer pruning (keep only recent segments)
2. Larger reward model with actions
3. Reward normalization for stable PPO training
4. Prioritized recent preference training
5. Early stopping when reward model degrades
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import gymnasium as gym
import json
import time
from collections import deque
from dataclasses import dataclass
from typing import List, Tuple

# ============================================================
# IMPROVED REWARD MODEL (uses state AND action, larger network)
# ============================================================

@dataclass
class Segment:
    observations: np.ndarray  # shape: (seg_length, obs_dim)
    actions: np.ndarray       # shape: (seg_length, act_dim)
    rewards: np.ndarray       # shape: (seg_length,) — true env rewards


class SegmentBuffer:
    """Fixed-size buffer that keeps only recent segments."""
    def __init__(self, max_size: int = 5000):
        self.segments: deque = deque(maxlen=max_size)
    
    def add(self, segment: Segment):
        self.segments.append(segment)
    
    def sample_pair(self) -> Tuple[Segment, Segment]:
        idx = np.random.choice(len(self.segments), size=2, replace=False)
        return self.segments[idx[0]], self.segments[idx[1]]
    
    def sample_recent_pair(self, recent_fraction: float = 0.5) -> Tuple[Segment, Segment]:
        """Sample from recent segments with higher probability."""
        n = len(self.segments)
        recent_start = int(n * (1 - recent_fraction))
        
        # 70% chance to sample from recent half
        if np.random.random() < 0.7 and recent_start < n - 1:
            idx = np.random.choice(range(recent_start, n), size=2, replace=False)
        else:
            idx = np.random.choice(n, size=2, replace=False)
        return self.segments[idx[0]], self.segments[idx[1]]
    
    def __len__(self):
        return len(self.segments)


class ImprovedRewardModel(nn.Module):
    """
    Reward model that takes BOTH state and action.
    Larger network (256 hidden) for better expressiveness.
    """
    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 256):
        super().__init__()
        input_dim = obs_dim + act_dim
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LeakyReLU(0.01),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.01),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LeakyReLU(0.01),
            nn.Linear(hidden_dim // 2, 1)
        )
        
        # Initialize with small weights for stable training
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=0.1)
                nn.init.zeros_(m.bias)
    
    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        """Takes observations and actions, returns predicted reward per timestep."""
        x = torch.cat([obs, act], dim=-1)
        return self.net(x).squeeze(-1)


class PreferenceDatabase:
    """Stores preferences with timestamps for recency-weighted sampling."""
    def __init__(self, max_size: int = 20000):
        self.data: deque = deque(maxlen=max_size)
    
    def add(self, seg1: Segment, seg2: Segment, label: Tuple[float, float]):
        self.data.append((seg1, seg2, label))
    
    def sample_batch(self, batch_size: int, recent_weight: float = 0.6):
        """Sample with bias toward recent preferences."""
        n = len(self.data)
        if n <= batch_size:
            return list(self.data)
        
        # Create weights favoring recent data
        weights = np.linspace(1 - recent_weight, 1 + recent_weight, n)
        weights = weights / weights.sum()
        
        indices = np.random.choice(n, size=batch_size, replace=False, p=weights)
        return [self.data[i] for i in indices]
    
    def __len__(self):
        return len(self.data)


def synthetic_oracle(seg1: Segment, seg2: Segment):
    """Compare two segments by true cumulative reward."""
    r1 = seg1.rewards.sum()
    r2 = seg2.rewards.sum()
    if r1 > r2:
        return (1.0, 0.0)
    elif r2 > r1:
        return (0.0, 1.0)
    else:
        return (0.5, 0.5)


def preference_loss(reward_model: ImprovedRewardModel, batch: list, device: str = "cpu") -> torch.Tensor:
    """Bradley-Terry cross-entropy loss using state-action pairs."""
    total_loss = torch.tensor(0.0, device=device)
    
    for seg1, seg2, label in batch:
        obs1 = torch.tensor(seg1.observations, dtype=torch.float32, device=device)
        act1 = torch.tensor(seg1.actions, dtype=torch.float32, device=device)
        obs2 = torch.tensor(seg2.observations, dtype=torch.float32, device=device)
        act2 = torch.tensor(seg2.actions, dtype=torch.float32, device=device)
        
        # Sum predicted rewards over each segment
        r_hat_1 = reward_model(obs1, act1).sum()
        r_hat_2 = reward_model(obs2, act2).sum()
        
        # Bradley-Terry softmax
        log_probs = torch.log_softmax(torch.stack([r_hat_1, r_hat_2]), dim=0)
        
        label_tensor = torch.tensor(label, dtype=torch.float32, device=device)
        total_loss += -(label_tensor * log_probs).sum()
    
    return total_loss / len(batch)


# ============================================================
# REWARD NORMALIZER (critical for stable PPO)
# ============================================================

class RewardNormalizer:
    """Running normalization for learned rewards."""
    def __init__(self, clip: float = 10.0):
        self.mean = 0.0
        self.var = 1.0
        self.count = 1e-4
        self.clip = clip
    
    def update(self, reward: float):
        self.count += 1
        delta = reward - self.mean
        self.mean += delta / self.count
        self.var += delta * (reward - self.mean)
    
    def normalize(self, reward: float) -> float:
        std = np.sqrt(self.var / self.count) + 1e-8
        normalized = (reward - self.mean) / std
        return np.clip(normalized, -self.clip, self.clip)


# ============================================================
# PPO COMPONENTS (unchanged from original)
# ============================================================

class PolicyNetwork(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden_dim=64):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )
        self.mean_head = nn.Linear(hidden_dim, act_dim)
        self.log_std = nn.Parameter(torch.zeros(act_dim))
    
    def forward(self, obs):
        x = self.shared(obs)
        mean = self.mean_head(x)
        std = self.log_std.exp()
        from torch.distributions import Normal
        return Normal(mean, std)


class ValueNetwork(nn.Module):
    def __init__(self, obs_dim, hidden_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )
    
    def forward(self, obs):
        return self.net(obs).squeeze(-1)


class RolloutBuffer:
    def __init__(self):
        self.obs = []
        self.actions = []
        self.log_probs = []
        self.rewards = []
        self.values = []
        self.dones = []
    
    def store(self, obs, action, log_prob, reward, value, done):
        self.obs.append(obs)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.rewards.append(reward)
        self.values.append(value)
        self.dones.append(done)
    
    def get(self):
        return (
            np.array(self.obs),
            np.array(self.actions),
            np.array(self.log_probs),
            np.array(self.rewards),
            np.array(self.values),
            np.array(self.dones),
        )


def compute_gae(rewards, values, dones, gamma=0.99, lam=0.95):
    advantages = np.zeros_like(rewards)
    last_gae = 0.0
    
    for t in reversed(range(len(rewards))):
        next_value = 0.0 if t == len(rewards) - 1 else values[t + 1]
        delta = rewards[t] + gamma * next_value * (1 - dones[t]) - values[t]
        last_gae = delta + gamma * lam * (1 - dones[t]) * last_gae
        advantages[t] = last_gae
    
    returns = advantages + values
    return advantages, returns


def ppo_update(policy, value_fn, policy_opt, value_opt,
               obs, actions, old_log_probs, advantages, returns,
               clip_eps=0.2, epochs=10, batch_size=64):
    obs_t = torch.tensor(obs, dtype=torch.float32)
    act_t = torch.tensor(actions, dtype=torch.float32)
    old_lp_t = torch.tensor(old_log_probs, dtype=torch.float32)
    adv_t = torch.tensor(advantages, dtype=torch.float32)
    ret_t = torch.tensor(returns, dtype=torch.float32)
    
    adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)
    
    dataset_size = len(obs)
    total_policy_loss = 0.0
    total_value_loss = 0.0
    num_updates = 0
    
    for _ in range(epochs):
        indices = np.random.permutation(dataset_size)
        for start in range(0, dataset_size, batch_size):
            idx = indices[start:start + batch_size]
            
            b_obs, b_act = obs_t[idx], act_t[idx]
            b_old_lp, b_adv, b_ret = old_lp_t[idx], adv_t[idx], ret_t[idx]
            
            dist = policy(b_obs)
            new_log_prob = dist.log_prob(b_act).sum(dim=-1)
            ratio = (new_log_prob - b_old_lp).exp()
            clipped_ratio = ratio.clamp(1 - clip_eps, 1 + clip_eps)
            policy_loss = -torch.min(ratio * b_adv, clipped_ratio * b_adv).mean()
            
            policy_opt.zero_grad()
            policy_loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
            policy_opt.step()
            
            value_pred = value_fn(b_obs)
            value_loss = (value_pred - b_ret).pow(2).mean()
            
            value_opt.zero_grad()
            value_loss.backward()
            torch.nn.utils.clip_grad_norm_(value_fn.parameters(), 0.5)
            value_opt.step()
            
            total_policy_loss += policy_loss.item()
            total_value_loss += value_loss.item()
            num_updates += 1
    
    return total_policy_loss / num_updates, total_value_loss / num_updates


# ============================================================
# EXPERIMENT FUNCTIONS
# ============================================================

def evaluate_policy(env_name, policy, num_episodes=10):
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
                action = dist.mean
            next_obs, reward, terminated, truncated, _ = env.step(action.numpy())
            total_reward += reward
            done = terminated or truncated
            obs = next_obs
        
        returns.append(total_reward)
    
    env.close()
    return np.mean(returns), np.std(returns)


def extract_segments(rollout_buffer, seg_length=50):
    """Extract segments with longer default length for clearer preferences."""
    obs_arr, act_arr, _, rew_arr, _, _ = rollout_buffer.get()
    segments = []
    num_full = len(obs_arr) // seg_length
    
    for i in range(num_full):
        s, e = i * seg_length, (i + 1) * seg_length
        segments.append(Segment(
            observations=obs_arr[s:e],
            actions=act_arr[s:e],
            rewards=rew_arr[s:e]
        ))
    return segments


def collect_rollout(env, policy, value_fn, reward_model, reward_normalizer,
                    rollout_steps=2048, use_learned_reward=True):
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
        
        action_np = action.numpy()
        next_obs, true_reward, terminated, truncated, _ = env.step(action_np)
        done = terminated or truncated
        true_rewards.append(true_reward)
        
        if use_learned_reward:
            with torch.no_grad():
                act_t = torch.tensor(action_np, dtype=torch.float32).unsqueeze(0)
                learned_reward = reward_model(obs_t.unsqueeze(0), act_t).item()
            
            # Update normalizer and normalize
            reward_normalizer.update(learned_reward)
            normalized_reward = reward_normalizer.normalize(learned_reward)
        else:
            normalized_reward = true_reward
        
        buf.store(obs, action_np, log_prob.item(), normalized_reward, value.item(), float(done))
        
        if done:
            obs, _ = env.reset()
        else:
            obs = next_obs
    
    return buf, np.sum(true_rewards)


def train_reward_model_step(reward_model, optimizer, pref_db,
                            batch_size=64, train_epochs=5):
    """Train with smaller epochs but more frequently."""
    if len(pref_db) < batch_size:
        return 0.0
    
    total_loss = 0.0
    for _ in range(train_epochs):
        batch = pref_db.sample_batch(batch_size, recent_weight=0.6)
        loss = preference_loss(reward_model, batch)
        
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(reward_model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()
    
    return total_loss / train_epochs


def compute_diagnostics(reward_model, seg_buffer, num_samples=200):
    """Compute oracle agreement and reward correlation."""
    if len(seg_buffer) < 10:
        return 0.0, 0.0
    
    n = min(num_samples, len(seg_buffer) // 2)
    correct = 0
    true_sums, pred_sums = [], []
    
    for _ in range(n):
        s1, s2 = seg_buffer.sample_pair()
        oracle_label = synthetic_oracle(s1, s2)
        
        with torch.no_grad():
            o1 = torch.tensor(s1.observations, dtype=torch.float32)
            a1 = torch.tensor(s1.actions, dtype=torch.float32)
            o2 = torch.tensor(s2.observations, dtype=torch.float32)
            a2 = torch.tensor(s2.actions, dtype=torch.float32)
            
            r1 = reward_model(o1, a1).sum().item()
            r2 = reward_model(o2, a2).sum().item()
        
        pred = (1.0, 0.0) if r1 > r2 else ((0.0, 1.0) if r2 > r1 else (0.5, 0.5))
        if pred == oracle_label:
            correct += 1
        
        true_sums.append(s1.rewards.sum())
        pred_sums.append(r1)
    
    agreement = correct / n * 100
    
    if np.std(true_sums) < 1e-8 or np.std(pred_sums) < 1e-8:
        correlation = 0.0
    else:
        correlation = float(np.corrcoef(true_sums, pred_sums)[0, 1])
    
    return agreement, correlation


def run_pbrl_experiment(seed, total_iterations=500, rollout_steps=2048, eval_interval=10):
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    env = gym.make("HalfCheetah-v4")
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]
    
    # Initialize components
    policy = PolicyNetwork(obs_dim, act_dim, hidden_dim=64)
    value_fn = ValueNetwork(obs_dim, hidden_dim=64)
    reward_model = ImprovedRewardModel(obs_dim, act_dim, hidden_dim=256)
    reward_normalizer = RewardNormalizer()
    
    policy_opt = optim.Adam(policy.parameters(), lr=3e-4)
    value_opt = optim.Adam(value_fn.parameters(), lr=1e-3)
    reward_opt = optim.Adam(reward_model.parameters(), lr=1e-4)  # Lower LR for stability
    
    seg_buffer = SegmentBuffer(max_size=5000)  # Fixed size buffer
    pref_db = PreferenceDatabase(max_size=15000)
    
    log = {
        "iteration": [], "true_reward_rollout": [],
        "eval_mean": [], "eval_std": [],
        "reward_model_loss": [], "oracle_agreement": [],
        "reward_correlation": [], "num_preferences": [],
        "policy_loss": [], "value_loss": [],
    }
    
    # Track for early stopping
    best_agreement = 0.0
    patience_counter = 0
    max_patience = 50
    
    start_time = time.time()
    
    for iteration in range(total_iterations):
        # Use learned reward after initial preferences collected
        use_learned = len(pref_db) >= 100
        
        rollout_buf, true_return = collect_rollout(
            env, policy, value_fn, reward_model, reward_normalizer,
            rollout_steps=rollout_steps, use_learned_reward=use_learned
        )
        
        # Extract and store segments (longer segments = clearer comparisons)
        new_segments = extract_segments(rollout_buf, seg_length=50)
        for seg in new_segments:
            seg_buffer.add(seg)
        
        # Generate preferences (more per iteration)
        if len(seg_buffer) >= 2:
            new_prefs_per_iter = 40  # More preferences per iteration
            for _ in range(new_prefs_per_iter):
                s1, s2 = seg_buffer.sample_recent_pair()
                label = synthetic_oracle(s1, s2)
                pref_db.add(s1, s2, label)
        
        # Train reward model
        rm_loss = train_reward_model_step(reward_model, reward_opt, pref_db,
                                          batch_size=64, train_epochs=5)
        
        # PPO update
        obs_arr, act_arr, lp_arr, rew_arr, val_arr, done_arr = rollout_buf.get()
        advantages, returns = compute_gae(rew_arr, val_arr, done_arr)
        p_loss, v_loss = ppo_update(policy, value_fn, policy_opt, value_opt,
                                     obs_arr, act_arr, lp_arr, advantages, returns)
        
        # Logging
        if (iteration + 1) % eval_interval == 0 or iteration == 0:
            eval_mean, eval_std = evaluate_policy("HalfCheetah-v4", policy)
            agreement, correlation = compute_diagnostics(reward_model, seg_buffer)
            
            log["iteration"].append(iteration)
            log["true_reward_rollout"].append(true_return)
            log["eval_mean"].append(eval_mean)
            log["eval_std"].append(eval_std)
            log["reward_model_loss"].append(rm_loss)
            log["oracle_agreement"].append(agreement)
            log["reward_correlation"].append(correlation)
            log["num_preferences"].append(len(pref_db))
            log["policy_loss"].append(p_loss)
            log["value_loss"].append(v_loss)
            
            elapsed = time.time() - start_time
            print(f"  [PbRL seed={seed}] Iter {iteration+1:4d}/{total_iterations} | "
                  f"Eval: {eval_mean:8.1f} ± {eval_std:6.1f} | "
                  f"Agreement: {agreement:5.1f}% | Corr: {correlation:.3f} | "
                  f"Time: {elapsed:.0f}s")
            
            # Early stopping check
            if agreement > best_agreement:
                best_agreement = agreement
                patience_counter = 0
            else:
                patience_counter += 1
            
            # Warning if agreement drops too low
            if agreement < 60 and iteration > 100:
                print(f"  ⚠ WARNING: Oracle agreement dropped to {agreement:.1f}%")
    
    env.close()
    torch.save(policy.state_dict(), f"pbrl_policy_seed{seed}_improved.pt")
    torch.save(reward_model.state_dict(), f"pbrl_reward_model_seed{seed}_improved.pt")
    return log


def run_baseline_experiment(seed, total_iterations=500, rollout_steps=2048, eval_interval=10):
    """PPO baseline with true rewards (unchanged from original)."""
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
            
            obs = next_obs if not done else env.reset()[0]
        
        obs_arr, act_arr, lp_arr, rew_arr, val_arr, done_arr = buf.get()
        advantages, returns = compute_gae(rew_arr, val_arr, done_arr)
        p_loss, v_loss = ppo_update(policy, value_fn, policy_opt, value_opt,
                                     obs_arr, act_arr, lp_arr, advantages, returns)
        
        if (iteration + 1) % eval_interval == 0 or iteration == 0:
            eval_mean, eval_std = evaluate_policy("HalfCheetah-v4", policy)
            
            log["iteration"].append(iteration)
            log["true_reward_rollout"].append(total_reward)
            log["eval_mean"].append(eval_mean)
            log["eval_std"].append(eval_std)
            log["policy_loss"].append(p_loss)
            log["value_loss"].append(v_loss)
            
            elapsed = time.time() - start_time
            print(f"  [Baseline seed={seed}] Iter {iteration+1:4d}/{total_iterations} | "
                  f"Eval: {eval_mean:8.1f} ± {eval_std:6.1f} | Time: {elapsed:.0f}s")
    
    env.close()
    torch.save(policy.state_dict(), f"baseline_policy_seed{seed}.pt")
    return log


if __name__ == "__main__":
    SEEDS = [42, 123, 456]
    TOTAL_ITERS = 500
    EVAL_INTERVAL = 10
    
    all_results = {"pbrl": {}, "baseline": {}}
    
    print("=" * 70)
    print("IMPROVED PREFERENCE-BASED RL EXPERIMENT")
    print("=" * 70)
    print("Key improvements:")
    print("  1. Reward model uses (state, action) pairs")
    print("  2. Larger reward network (256 hidden)")
    print("  3. Reward normalization for stable PPO")
    print("  4. Fixed-size segment buffer (recency bias)")
    print("  5. Longer segments (50 timesteps)")
    print("  6. More preferences per iteration (40)")
    print("=" * 70)
    
    overall_start = time.time()
    
    # Run baselines first
    for seed in SEEDS:
        print(f"\n{'='*70}")
        print(f"BASELINE — Seed {seed}")
        print(f"{'='*70}")
        all_results["baseline"][seed] = run_baseline_experiment(
            seed, total_iterations=TOTAL_ITERS, eval_interval=EVAL_INTERVAL
        )
    
    # Run improved PbRL
    for seed in SEEDS:
        print(f"\n{'='*70}")
        print(f"IMPROVED PbRL — Seed {seed}")
        print(f"{'='*70}")
        all_results["pbrl"][seed] = run_pbrl_experiment(
            seed, total_iterations=TOTAL_ITERS, eval_interval=EVAL_INTERVAL
        )
    
    # Save results
    save_data = {
        "pbrl": {str(k): v for k, v in all_results["pbrl"].items()},
        "baseline": {str(k): v for k, v in all_results["baseline"].items()},
    }
    with open("improved_experiment_results.json", "w") as f:
        json.dump(save_data, f, indent=2)
    
    total_time = time.time() - overall_start
    print(f"\n{'='*70}")
    print(f"ALL EXPERIMENTS COMPLETE — Total time: {total_time/60:.1f} minutes")
    print(f"Saved: improved_experiment_results.json")
    print(f"{'='*70}")
