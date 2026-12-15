"""
Proximal Policy Optimization (PPO) with Generalized Advantage Estimation (GAE).
Paper: Schulman et al. (2017)
Proposal Section 6.1
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Optional, Tuple


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    gamma: float = 0.99,
    lam: float = 0.95,
    bootstrap_value: float = 0.0
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generalized Advantage Estimation (GAE-Lambda).
    Proposal Section 6.1: gamma = 0.99, lambda = 0.95.
    """
    n = len(rewards)
    advantages = np.zeros(n, dtype=np.float32)
    last_gae = 0.0
    
    for t in reversed(range(n)):
        if t == n - 1:
            next_val = bootstrap_value
        else:
            next_val = values[t + 1]
        non_terminal = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_val * non_terminal - values[t]
        last_gae = delta + gamma * lam * non_terminal * last_gae
        advantages[t] = last_gae
        
    returns = advantages + values
    return advantages, returns


def ppo_update(
    policy: nn.Module,
    value_fn: nn.Module,
    policy_opt: torch.optim.Optimizer,
    value_opt: torch.optim.Optimizer,
    obs: np.ndarray,
    actions: np.ndarray,
    old_log_probs: np.ndarray,
    advantages: np.ndarray,
    returns: np.ndarray,
    clip_eps: float = 0.2,
    epochs: int = 10,
    batch_size: int = 64,
    device: str = "cpu",
    old_values: Optional[np.ndarray] = None,
    value_clip_eps: Optional[float] = None
) -> Tuple[float, float]:
    """
    Executes PPO clipped surrogate objective updates and value function MSE updates.
    Returns: (mean_policy_loss, mean_value_loss)
    """
    obs_t = torch.tensor(obs, dtype=torch.float32, device=device)
    act_t = torch.tensor(actions, dtype=torch.float32, device=device)
    old_lp_t = torch.tensor(old_log_probs, dtype=torch.float32, device=device)
    adv_t = torch.tensor(advantages, dtype=torch.float32, device=device)
    ret_t = torch.tensor(returns, dtype=torch.float32, device=device)
    old_values_t = None if old_values is None else torch.tensor(
        old_values, dtype=torch.float32, device=device
    )
    if value_clip_eps is not None and old_values_t is None:
        raise ValueError("old_values are required when value clipping is enabled")
    
    # Normalize advantages over full batch
    adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)
    
    dataset_size = len(obs)
    total_policy_loss = 0.0
    total_value_loss = 0.0
    num_updates = 0
    
    for _ in range(epochs):
        indices = np.random.permutation(dataset_size)
        for start in range(0, dataset_size, batch_size):
            end = min(start + batch_size, dataset_size)
            idx = indices[start:end]
            
            b_obs = obs_t[idx]
            b_act = act_t[idx]
            b_old_lp = old_lp_t[idx]
            b_adv = adv_t[idx]
            b_ret = ret_t[idx]
            b_old_values = None if old_values_t is None else old_values_t[idx]
            
            # Policy update
            dist = policy(b_obs)
            if hasattr(dist, 'log_prob'):
                # For continuous Normal or discrete Categorical
                if len(b_act.shape) > 1 and b_act.shape[-1] > 1:
                    new_lp = dist.log_prob(b_act).sum(dim=-1)
                else:
                    new_lp = dist.log_prob(b_act.squeeze(-1) if len(b_act.shape) > 1 else b_act)
            else:
                raise ValueError("Policy output must be a torch Distribution")
                
            ratio = torch.exp(new_lp - b_old_lp)
            surr1 = ratio * b_adv
            surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * b_adv
            policy_loss = -torch.min(surr1, surr2).mean()
            
            policy_opt.zero_grad()
            policy_loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
            policy_opt.step()
            
            # Value function update
            v_pred = value_fn(b_obs)
            value_error = (v_pred - b_ret).pow(2)
            if value_clip_eps is not None:
                v_clipped = b_old_values + torch.clamp(
                    v_pred - b_old_values, -value_clip_eps, value_clip_eps
                )
                clipped_error = (v_clipped - b_ret).pow(2)
                value_error = torch.maximum(value_error, clipped_error)
            value_loss = value_error.mean()
            
            value_opt.zero_grad()
            value_loss.backward()
            torch.nn.utils.clip_grad_norm_(value_fn.parameters(), 0.5)
            value_opt.step()
            
            total_policy_loss += policy_loss.item()
            total_value_loss += value_loss.item()
            num_updates += 1
            
    return total_policy_loss / max(num_updates, 1), total_value_loss / max(num_updates, 1)
