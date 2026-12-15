"""
CartPole PbRL Experiment - Run this on your system
Expected time: ~20-30 minutes for all 6 runs (3 baseline + 3 PbRL)

Requirements:
    pip install gymnasium torch numpy

Run:
    python run_cartpole_experiment.py

Output:
    cartpole_results.json  (send this back to me)
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import gymnasium as gym
import json
import time
from collections import deque

# ============================================================
# REWARD MODEL
# ============================================================
class RewardModel(nn.Module):
    def __init__(self, obs_dim, hidden_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim + 1, hidden_dim),  # +1 for discrete action
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
    
    def forward(self, obs, act):
        if len(act.shape) == 1:
            act = act.unsqueeze(-1)
        x = torch.cat([obs, act.float()], dim=-1)
        return self.net(x).squeeze(-1)

# ============================================================
# POLICY & VALUE NETWORKS
# ============================================================
class PolicyNetwork(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, act_dim)
        )
    
    def forward(self, obs):
        logits = self.net(obs)
        return torch.softmax(logits, dim=-1)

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

# ============================================================
# SEGMENT & ORACLE
# ============================================================
class Segment:
    def __init__(self, obs, acts, rewards):
        self.obs = np.array(obs)
        self.acts = np.array(acts)
        self.rewards = np.array(rewards)
        self.total_reward = sum(rewards)

def synthetic_oracle(seg1, seg2):
    if seg1.total_reward > seg2.total_reward:
        return 1.0
    elif seg2.total_reward > seg1.total_reward:
        return 0.0
    return 0.5

# ============================================================
# GAE & PPO
# ============================================================
def compute_gae(rewards, values, dones, gamma=0.99, lam=0.95):
    advantages = np.zeros_like(rewards)
    last_gae = 0.0
    for t in reversed(range(len(rewards))):
        next_val = 0.0 if t == len(rewards) - 1 else values[t + 1]
        delta = rewards[t] + gamma * next_val * (1 - dones[t]) - values[t]
        last_gae = delta + gamma * lam * (1 - dones[t]) * last_gae
        advantages[t] = last_gae
    return advantages, advantages + values

def ppo_update(policy, value_fn, policy_opt, value_opt, 
               obs, acts, old_log_probs, advantages, returns,
               clip_eps=0.2, epochs=4, batch_size=64):
    
    obs_t = torch.tensor(obs, dtype=torch.float32)
    acts_t = torch.tensor(acts, dtype=torch.long)
    old_lp_t = torch.tensor(old_log_probs, dtype=torch.float32)
    adv_t = torch.tensor(advantages, dtype=torch.float32)
    ret_t = torch.tensor(returns, dtype=torch.float32)
    
    adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)
    
    for _ in range(epochs):
        indices = np.random.permutation(len(obs))
        for start in range(0, len(obs), batch_size):
            idx = indices[start:start + batch_size]
            
            b_obs, b_acts = obs_t[idx], acts_t[idx]
            b_old_lp, b_adv, b_ret = old_lp_t[idx], adv_t[idx], ret_t[idx]
            
            probs = policy(b_obs)
            dist = torch.distributions.Categorical(probs)
            new_lp = dist.log_prob(b_acts)
            
            ratio = (new_lp - b_old_lp).exp()
            clipped = ratio.clamp(1 - clip_eps, 1 + clip_eps)
            policy_loss = -torch.min(ratio * b_adv, clipped * b_adv).mean()
            
            policy_opt.zero_grad()
            policy_loss.backward()
            policy_opt.step()
            
            value_loss = (value_fn(b_obs) - b_ret).pow(2).mean()
            value_opt.zero_grad()
            value_loss.backward()
            value_opt.step()

# ============================================================
# EVALUATION
# ============================================================
def evaluate_policy(policy, num_episodes=10):
    env = gym.make("CartPole-v1")
    returns = []
    for _ in range(num_episodes):
        obs, _ = env.reset()
        total = 0.0
        done = False
        while not done:
            with torch.no_grad():
                probs = policy(torch.tensor(obs, dtype=torch.float32))
                action = torch.argmax(probs).item()
            obs, reward, term, trunc, _ = env.step(action)
            total += reward
            done = term or trunc
        returns.append(total)
    env.close()
    return np.mean(returns), np.std(returns)

# ============================================================
# PBRL TRAINING
# ============================================================
def run_pbrl(seed, total_iters=150, rollout_steps=1024, seg_len=25, eval_interval=10):
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    env = gym.make("CartPole-v1")
    obs_dim, act_dim = 4, 2
    
    policy = PolicyNetwork(obs_dim, act_dim)
    value_fn = ValueNetwork(obs_dim)
    reward_model = RewardModel(obs_dim)
    
    policy_opt = optim.Adam(policy.parameters(), lr=3e-4)
    value_opt = optim.Adam(value_fn.parameters(), lr=1e-3)
    reward_opt = optim.Adam(reward_model.parameters(), lr=1e-3)
    
    seg_buffer = deque(maxlen=500)
    preferences = []
    warmup = 20
    
    log = {"iteration": [], "eval_mean": [], "eval_std": [], 
           "agreement": [], "correlation": [], "num_prefs": []}
    
    start = time.time()
    
    for it in range(total_iters):
        obs_list, act_list, rew_list, logp_list, val_list, done_list = [], [], [], [], [], []
        true_rews = []
        
        obs, _ = env.reset()
        for _ in range(rollout_steps):
            obs_t = torch.tensor(obs, dtype=torch.float32)
            with torch.no_grad():
                probs = policy(obs_t)
                dist = torch.distributions.Categorical(probs)
                action = dist.sample()
                log_prob = dist.log_prob(action)
                value = value_fn(obs_t)
            
            next_obs, true_r, term, trunc, _ = env.step(action.item())
            done = term or trunc
            true_rews.append(true_r)
            
            # Learned reward after warmup
            if it >= warmup and len(preferences) >= 50:
                with torch.no_grad():
                    act_t = torch.tensor([[action.item()]], dtype=torch.float32)
                    r = reward_model(obs_t.unsqueeze(0), act_t).item()
            else:
                r = true_r
            
            obs_list.append(obs)
            act_list.append(action.item())
            rew_list.append(r)
            logp_list.append(log_prob.item())
            val_list.append(value.item())
            done_list.append(float(done))
            
            obs = next_obs if not done else env.reset()[0]
        
        # Extract segments
        obs_arr, act_arr, true_arr = np.array(obs_list), np.array(act_list), np.array(true_rews)
        for i in range(len(obs_arr) // seg_len):
            s, e = i * seg_len, (i + 1) * seg_len
            seg_buffer.append(Segment(obs_arr[s:e], act_arr[s:e], true_arr[s:e]))
        
        # Collect preferences
        if len(seg_buffer) >= 2:
            for _ in range(10):
                idx = np.random.choice(len(seg_buffer), 2, replace=False)
                s1, s2 = seg_buffer[idx[0]], seg_buffer[idx[1]]
                preferences.append((s1, s2, synthetic_oracle(s1, s2)))
            if len(preferences) > 2000:
                preferences = preferences[-1500:]
        
        # Train reward model
        if len(preferences) >= 50:
            recent = preferences[-500:] if len(preferences) > 500 else preferences
            for _ in range(5):
                batch_idx = np.random.choice(len(recent), min(32, len(recent)), replace=False)
                batch = [recent[i] for i in batch_idx]
                
                loss = 0.0
                for s1, s2, label in batch:
                    o1 = torch.tensor(s1.obs, dtype=torch.float32)
                    o2 = torch.tensor(s2.obs, dtype=torch.float32)
                    a1 = torch.tensor(s1.acts, dtype=torch.float32).unsqueeze(-1)
                    a2 = torch.tensor(s2.acts, dtype=torch.float32).unsqueeze(-1)
                    r1, r2 = reward_model(o1, a1).sum(), reward_model(o2, a2).sum()
                    logits = torch.log_softmax(torch.stack([r1, r2]), dim=0)
                    target = torch.tensor([label, 1 - label], dtype=torch.float32)
                    loss += -(target * logits).sum()
                
                reward_opt.zero_grad()
                (loss / len(batch)).backward()
                reward_opt.step()
        
        # PPO update
        adv, ret = compute_gae(np.array(rew_list), np.array(val_list), np.array(done_list))
        ppo_update(policy, value_fn, policy_opt, value_opt,
                   np.array(obs_list), np.array(act_list), np.array(logp_list), adv, ret)
        
        # Evaluate
        if (it + 1) % eval_interval == 0 or it == 0:
            eval_m, eval_s = evaluate_policy(policy)
            
            agree, corr = 0.0, 0.0
            if len(seg_buffer) >= 10:
                correct, true_s, pred_s = 0, [], []
                for _ in range(50):
                    idx = np.random.choice(len(seg_buffer), 2, replace=False)
                    s1, s2 = seg_buffer[idx[0]], seg_buffer[idx[1]]
                    oracle = synthetic_oracle(s1, s2)
                    with torch.no_grad():
                        r1 = reward_model(torch.tensor(s1.obs, dtype=torch.float32),
                                         torch.tensor(s1.acts, dtype=torch.float32).unsqueeze(-1)).sum().item()
                        r2 = reward_model(torch.tensor(s2.obs, dtype=torch.float32),
                                         torch.tensor(s2.acts, dtype=torch.float32).unsqueeze(-1)).sum().item()
                    pred = 1.0 if r1 > r2 else (0.0 if r2 > r1 else 0.5)
                    if pred == oracle: correct += 1
                    true_s.append(s1.total_reward)
                    pred_s.append(r1)
                agree = correct / 50 * 100
                if np.std(true_s) > 0 and np.std(pred_s) > 0:
                    corr = np.corrcoef(true_s, pred_s)[0, 1]
            
            log["iteration"].append(it + 1)
            log["eval_mean"].append(eval_m)
            log["eval_std"].append(eval_s)
            log["agreement"].append(agree)
            log["correlation"].append(corr)
            log["num_prefs"].append(len(preferences))
            
            phase = "WARMUP" if it < warmup else "LEARNED"
            print(f"[PbRL {seed}] {it+1:3d}/{total_iters} [{phase}] Eval:{eval_m:6.1f}±{eval_s:4.1f} Agr:{agree:5.1f}% Corr:{corr:.3f} t:{time.time()-start:.0f}s")
    
    env.close()
    return log

# ============================================================
# BASELINE TRAINING  
# ============================================================
def run_baseline(seed, total_iters=150, rollout_steps=1024, eval_interval=10):
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    env = gym.make("CartPole-v1")
    policy = PolicyNetwork(4, 2)
    value_fn = ValueNetwork(4)
    policy_opt = optim.Adam(policy.parameters(), lr=3e-4)
    value_opt = optim.Adam(value_fn.parameters(), lr=1e-3)
    
    log = {"iteration": [], "eval_mean": [], "eval_std": []}
    start = time.time()
    
    for it in range(total_iters):
        obs_list, act_list, rew_list, logp_list, val_list, done_list = [], [], [], [], [], []
        
        obs, _ = env.reset()
        for _ in range(rollout_steps):
            obs_t = torch.tensor(obs, dtype=torch.float32)
            with torch.no_grad():
                probs = policy(obs_t)
                dist = torch.distributions.Categorical(probs)
                action = dist.sample()
                log_prob = dist.log_prob(action)
                value = value_fn(obs_t)
            
            next_obs, reward, term, trunc, _ = env.step(action.item())
            done = term or trunc
            
            obs_list.append(obs)
            act_list.append(action.item())
            rew_list.append(reward)
            logp_list.append(log_prob.item())
            val_list.append(value.item())
            done_list.append(float(done))
            
            obs = next_obs if not done else env.reset()[0]
        
        adv, ret = compute_gae(np.array(rew_list), np.array(val_list), np.array(done_list))
        ppo_update(policy, value_fn, policy_opt, value_opt,
                   np.array(obs_list), np.array(act_list), np.array(logp_list), adv, ret)
        
        if (it + 1) % eval_interval == 0 or it == 0:
            eval_m, eval_s = evaluate_policy(policy)
            log["iteration"].append(it + 1)
            log["eval_mean"].append(eval_m)
            log["eval_std"].append(eval_s)
            print(f"[Base {seed}] {it+1:3d}/{total_iters} Eval:{eval_m:6.1f}±{eval_s:4.1f} t:{time.time()-start:.0f}s")
    
    env.close()
    return log

# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    SEEDS = [42, 123, 456]
    ITERS = 150
    
    results = {"baseline": {}, "pbrl": {}}
    
    print("=" * 60)
    print("CARTPOLE: PbRL vs PPO Baseline")
    print(f"Seeds: {SEEDS}, Iterations: {ITERS}")
    print("=" * 60)
    
    t0 = time.time()
    
    for seed in SEEDS:
        print(f"\n{'='*60}\nBASELINE seed={seed}\n{'='*60}")
        results["baseline"][str(seed)] = run_baseline(seed, ITERS)
    
    for seed in SEEDS:
        print(f"\n{'='*60}\nPbRL seed={seed}\n{'='*60}")
        results["pbrl"][str(seed)] = run_pbrl(seed, ITERS)
    
    with open("cartpole_results.json", "w") as f:
        json.dump(results, f, indent=2)
    
    print(f"\n{'='*60}")
    print(f"DONE in {(time.time()-t0)/60:.1f} min")
    print("=" * 60)
    
    print("\nSUMMARY:")
    for seed in SEEDS:
        b = results["baseline"][str(seed)]["eval_mean"][-1]
        p = results["pbrl"][str(seed)]["eval_mean"][-1]
        pct = p/b*100 if b > 0 else 0
        status = "✓" if pct >= 80 else "✗"
        print(f"  Seed {seed}: Base={b:.1f}, PbRL={p:.1f} ({pct:.1f}%) {status}")
    
    print("\n>>> Send 'cartpole_results.json' back to Claude <<<")
