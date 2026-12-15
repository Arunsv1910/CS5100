"""
Preference-Based RL Experiment - Version 2
Key changes from v1:
1. MUCH smaller segment buffer (1000 max, ~12 iterations of data)
2. Only sample preferences from RECENT segments
3. Periodically clear old preferences (sliding window)
4. More aggressive reward model updates
5. Lower learning rate with warmup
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
# SEGMENT AND PREFERENCE STORAGE - MUCH MORE AGGRESSIVE PRUNING
# ============================================================

@dataclass
class Segment:
    observations: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray


class SegmentBuffer:
    """Very small buffer - only keep recent segments."""
    def __init__(self, max_size: int = 800):  # Much smaller!
        self.segments: deque = deque(maxlen=max_size)
    
    def add(self, segment: Segment):
        self.segments.append(segment)
    
    def sample_pair(self) -> Tuple[Segment, Segment]:
        # Only sample from last 50% of buffer
        n = len(self.segments)
        start = max(0, n // 2)
        if n - start < 2:
            start = 0
        idx = np.random.choice(range(start, n), size=2, replace=False)
        return self.segments[idx[0]], self.segments[idx[1]]
    
    def __len__(self):
        return len(self.segments)


class SlidingPreferenceDatabase:
    """Keep only recent preferences - old ones become stale."""
    def __init__(self, max_size: int = 5000):  # Smaller preference buffer
        self.data: deque = deque(maxlen=max_size)
    
    def add(self, seg1: Segment, seg2: Segment, label: Tuple[float, float]):
        self.data.append((seg1, seg2, label))
    
    def sample_batch(self, batch_size: int):
        n = len(self.data)
        if n <= batch_size:
            return list(self.data)
        
        # Sample ONLY from recent 70% of preferences
        recent_start = int(n * 0.3)
        indices = np.random.choice(range(recent_start, n), size=min(batch_size, n - recent_start), replace=False)
        return [self.data[i] for i in indices]
    
    def clear_old(self, keep_fraction: float = 0.5):
        """Remove oldest preferences."""
        keep_n = int(len(self.data) * keep_fraction)
        while len(self.data) > keep_n:
            self.data.popleft()
    
    def __len__(self):
        return len(self.data)


# ============================================================
# REWARD MODEL - Simpler but more stable
# ============================================================

class RewardModel(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 128):
        super().__init__()
        input_dim = obs_dim + act_dim
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        
        # Small initialization
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=0.5)
                nn.init.zeros_(m.bias)
    
    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        x = torch.cat([obs, act], dim=-1)
        return self.net(x).squeeze(-1)


def synthetic_oracle(seg1: Segment, seg2: Segment):
    r1 = seg1.rewards.sum()
    r2 = seg2.rewards.sum()
    if r1 > r2:
        return (1.0, 0.0)
    elif r2 > r1:
        return (0.0, 1.0)
    else:
        return (0.5, 0.5)


def preference_loss(reward_model: RewardModel, batch: list, device: str = "cpu") -> torch.Tensor:
    total_loss = torch.tensor(0.0, device=device)
    
    for seg1, seg2, label in batch:
        obs1 = torch.tensor(seg1.observations, dtype=torch.float32, device=device)
        act1 = torch.tensor(seg1.actions, dtype=torch.float32, device=device)
        obs2 = torch.tensor(seg2.observations, dtype=torch.float32, device=device)
        act2 = torch.tensor(seg2.actions, dtype=torch.float32, device=device)
        
        r_hat_1 = reward_model(obs1, act1).sum()
        r_hat_2 = reward_model(obs2, act2).sum()
        
        log_probs = torch.log_softmax(torch.stack([r_hat_1, r_hat_2]), dim=0)
        label_tensor = torch.tensor(label, dtype=torch.float32, device=device)
        total_loss += -(label_tensor * log_probs).sum()
    
    return total_loss / len(batch)


# ============================================================
# REWARD NORMALIZER
# ============================================================

class RewardNormalizer:
    def __init__(self, clip: float = 5.0):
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
# PPO COMPONENTS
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


def train_reward_model(reward_model, optimizer, pref_db, batch_size=32, train_epochs=3):
    """Fewer epochs, more frequent updates."""
    if len(pref_db) < batch_size:
        return 0.0
    
    total_loss = 0.0
    for _ in range(train_epochs):
        batch = pref_db.sample_batch(batch_size)
        loss = preference_loss(reward_model, batch)
        
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(reward_model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()
    
    return total_loss / train_epochs


def compute_recent_agreement(reward_model, seg_buffer, num_samples=100):
    """Compute agreement ONLY on recent segments."""
    if len(seg_buffer) < 10:
        return 0.0, 0.0
    
    n = len(seg_buffer)
    # Only sample from last 50% of buffer
    recent_start = max(0, n // 2)
    if n - recent_start < 4:
        recent_start = 0
    
    correct = 0
    true_sums, pred_sums = [], []
    
    actual_samples = min(num_samples, (n - recent_start) // 2)
    
    for _ in range(actual_samples):
        idx = np.random.choice(range(recent_start, n), size=2, replace=False)
        s1, s2 = seg_buffer.segments[idx[0]], seg_buffer.segments[idx[1]]
        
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
    
    agreement = correct / actual_samples * 100 if actual_samples > 0 else 0.0
    
    if len(true_sums) < 2 or np.std(true_sums) < 1e-8 or np.std(pred_sums) < 1e-8:
        correlation = 0.0
    else:
        correlation = float(np.corrcoef(true_sums, pred_sums)[0, 1])
    
    return agreement, correlation


def run_pbrl_v2(seed, total_iterations=500, rollout_steps=2048, eval_interval=10):
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    env = gym.make("HalfCheetah-v4")
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]
    
    policy = PolicyNetwork(obs_dim, act_dim, hidden_dim=64)
    value_fn = ValueNetwork(obs_dim, hidden_dim=64)
    reward_model = RewardModel(obs_dim, act_dim, hidden_dim=128)
    reward_normalizer = RewardNormalizer()
    
    policy_opt = optim.Adam(policy.parameters(), lr=3e-4)
    value_opt = optim.Adam(value_fn.parameters(), lr=1e-3)
    reward_opt = optim.Adam(reward_model.parameters(), lr=5e-5)  # Even lower LR
    
    seg_buffer = SegmentBuffer(max_size=800)  # Very small
    pref_db = SlidingPreferenceDatabase(max_size=5000)
    
    log = {
        "iteration": [], "true_reward_rollout": [],
        "eval_mean": [], "eval_std": [],
        "reward_model_loss": [], "oracle_agreement": [],
        "reward_correlation": [], "num_preferences": [],
        "policy_loss": [], "value_loss": [],
    }
    
    # Warmup: use true reward for first N iterations
    WARMUP_ITERS = 50
    
    start_time = time.time()
    
    for iteration in range(total_iterations):
        # Use true reward during warmup, then switch to learned
        use_learned = iteration >= WARMUP_ITERS and len(pref_db) >= 200
        
        rollout_buf, true_return = collect_rollout(
            env, policy, value_fn, reward_model, reward_normalizer,
            rollout_steps=rollout_steps, use_learned_reward=use_learned
        )
        
        # Extract and store segments
        new_segments = extract_segments(rollout_buf, seg_length=50)
        for seg in new_segments:
            seg_buffer.add(seg)
        
        # Generate preferences
        if len(seg_buffer) >= 4:
            for _ in range(30):  # 30 new preferences per iteration
                s1, s2 = seg_buffer.sample_pair()
                label = synthetic_oracle(s1, s2)
                pref_db.add(s1, s2, label)
        
        # Train reward model more frequently during warmup
        train_epochs = 5 if iteration < WARMUP_ITERS else 3
        rm_loss = train_reward_model(reward_model, reward_opt, pref_db,
                                      batch_size=32, train_epochs=train_epochs)
        
        # Periodically clear old preferences
        if iteration > 0 and iteration % 100 == 0:
            pref_db.clear_old(keep_fraction=0.6)
        
        # PPO update
        obs_arr, act_arr, lp_arr, rew_arr, val_arr, done_arr = rollout_buf.get()
        advantages, returns = compute_gae(rew_arr, val_arr, done_arr)
        p_loss, v_loss = ppo_update(policy, value_fn, policy_opt, value_opt,
                                     obs_arr, act_arr, lp_arr, advantages, returns)
        
        # Logging
        if (iteration + 1) % eval_interval == 0 or iteration == 0:
            eval_mean, eval_std = evaluate_policy("HalfCheetah-v4", policy)
            agreement, correlation = compute_recent_agreement(reward_model, seg_buffer)
            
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
            mode = "WARMUP" if iteration < WARMUP_ITERS else "LEARNED"
            print(f"  [PbRL-v2 seed={seed}] Iter {iteration+1:4d}/{total_iterations} [{mode}] | "
                  f"Eval: {eval_mean:8.1f} ± {eval_std:6.1f} | "
                  f"Agreement: {agreement:5.1f}% | Corr: {correlation:.3f} | "
                  f"Time: {elapsed:.0f}s")
    
    env.close()
    torch.save(policy.state_dict(), f"pbrl_v2_policy_seed{seed}.pt")
    torch.save(reward_model.state_dict(), f"pbrl_v2_reward_model_seed{seed}.pt")
    return log


def run_baseline(seed, total_iterations=500, rollout_steps=2048, eval_interval=10):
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
    print("PREFERENCE-BASED RL - VERSION 2")
    print("=" * 70)
    print("Key changes from v1:")
    print("  1. Much smaller segment buffer (800 max)")
    print("  2. Only sample preferences from recent 50% of segments")
    print("  3. Sliding window on preferences (clear old ones)")
    print("  4. 50-iteration warmup with TRUE reward")
    print("  5. Lower reward model learning rate (5e-5)")
    print("  6. Agreement measured on RECENT segments only")
    print("=" * 70)
    
    overall_start = time.time()
    
    for seed in SEEDS:
        print(f"\n{'='*70}")
        print(f"BASELINE — Seed {seed}")
        print(f"{'='*70}")
        all_results["baseline"][seed] = run_baseline(
            seed, total_iterations=TOTAL_ITERS, eval_interval=EVAL_INTERVAL
        )
    
    for seed in SEEDS:
        print(f"\n{'='*70}")
        print(f"PbRL-v2 — Seed {seed}")
        print(f"{'='*70}")
        all_results["pbrl"][seed] = run_pbrl_v2(
            seed, total_iterations=TOTAL_ITERS, eval_interval=EVAL_INTERVAL
        )
    
    save_data = {
        "pbrl": {str(k): v for k, v in all_results["pbrl"].items()},
        "baseline": {str(k): v for k, v in all_results["baseline"].items()},
    }
    with open("v2_experiment_results.json", "w") as f:
        json.dump(save_data, f, indent=2)
    
    total_time = time.time() - overall_start
    print(f"\n{'='*70}")
    print(f"ALL EXPERIMENTS COMPLETE — Total time: {total_time/60:.1f} minutes")
    print(f"Saved: v2_experiment_results.json")
    print(f"{'='*70}")
