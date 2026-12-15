"""
Evaluation and diagnostic metrics for Preference-Based RL.
Matches Proposal Section 8:
- True Return (primary)
- Oracle Agreement (%)
- Pearson Reward Correlation
- PPO Value Loss
- Ensemble Disagreement
"""

import torch
import torch.nn as nn
import numpy as np
import gymnasium as gym
from typing import Tuple, List, Optional, Union
from pbrl.buffers import Segment, SegmentBuffer
from pbrl.oracle import synthetic_oracle
from pbrl.models import RewardModel, RewardModelEnsemble


def evaluate_policy(
    env_name: str,
    policy: nn.Module,
    num_episodes: int = 10,
    random_policy: bool = False,
    device: str = "cpu",
    env=None,
    seed: Optional[int] = None,
    clip_actions: bool = True
) -> Tuple[float, float]:
    """
    Evaluates policy in environment for `num_episodes` using true environment reward.
    Returns: (mean_return, std_return)
    """
    owns_env = env is None
    if owns_env:
        env = gym.make(env_name)
    if seed is not None and random_policy:
        env.action_space.seed(seed)
    returns = []
    
    for episode in range(num_episodes):
        reset_seed = None if seed is None else seed + episode
        obs, _ = env.reset(seed=reset_seed)
        ep_reward = 0.0
        done = False
        
        while not done:
            if random_policy:
                action = env.action_space.sample()
            else:
                obs_t = torch.tensor(obs, dtype=torch.float32, device=device)
                with torch.no_grad():
                    dist = policy(obs_t)
                    if isinstance(dist, torch.distributions.Categorical):
                        # Discrete Categorical
                        action = int(dist.logits.argmax(dim=-1).cpu().item())
                    else:
                        action = dist.mean.cpu().numpy()
                        if clip_actions and isinstance(env.action_space, gym.spaces.Box):
                            action = np.clip(
                                action, env.action_space.low, env.action_space.high
                            )
            
            next_obs, reward, terminated, truncated, _ = env.step(action)
            ep_reward += reward
            done = terminated or truncated
            obs = next_obs
            
        returns.append(ep_reward)
        
    if owns_env:
        env.close()
    return float(np.mean(returns)), float(np.std(returns))


def compute_oracle_agreement(
    reward_model_or_ensemble: Union[RewardModel, RewardModelEnsemble],
    held_out_pairs: List[Tuple[Segment, Segment, Tuple[float, float]]],
    device: str = "cpu"
) -> float:
    """
    Computes percentage of held-out labeled pairs where the reward model (or ensemble)
    prefers the same segment as the oracle (Proposal Section 5 & 8).
    Vectorized over all held-out pairs.
    """
    if len(held_out_pairs) == 0:
        return 0.0
    
    is_ensemble = isinstance(reward_model_or_ensemble, RewardModelEnsemble)
    o1 = torch.tensor(np.array([s[0].observations for s in held_out_pairs]), dtype=torch.float32, device=device)
    a1 = torch.tensor(np.array([s[0].actions for s in held_out_pairs]), dtype=torch.float32, device=device)
    o2 = torch.tensor(np.array([s[1].observations for s in held_out_pairs]), dtype=torch.float32, device=device)
    a2 = torch.tensor(np.array([s[1].actions for s in held_out_pairs]), dtype=torch.float32, device=device)
    labels = np.array([s[2] for s in held_out_pairs])
    
    with torch.no_grad():
        if is_ensemble:
            r1_sum = reward_model_or_ensemble.predict_reward(o1, a1).sum(dim=-1).cpu().numpy()
            r2_sum = reward_model_or_ensemble.predict_reward(o2, a2).sum(dim=-1).cpu().numpy()
        else:
            r1_sum = reward_model_or_ensemble(o1, a1).sum(dim=-1).cpu().numpy()
            r2_sum = reward_model_or_ensemble(o2, a2).sum(dim=-1).cpu().numpy()
            
    correct = 0.0
    for r1, r2, (y1, y2) in zip(r1_sum, r2_sum, labels):
        pred = (1.0, 0.0) if r1 > r2 else ((0.0, 1.0) if r2 > r1 else (0.5, 0.5))
        if pred == (y1, y2):
            correct += 1.0
        elif pred == (0.5, 0.5) or (y1, y2) == (0.5, 0.5):
            correct += 0.5
            
    return float((correct / len(held_out_pairs)) * 100.0)


def compute_reward_correlation(
    reward_model_or_ensemble: Union[RewardModel, RewardModelEnsemble],
    obs: np.ndarray,
    actions: np.ndarray,
    true_rewards: np.ndarray,
    device: str = "cpu"
) -> float:
    """
    Computes Pearson correlation coefficient between predicted and true per-step rewards
    on recent rollout transitions (Proposal Section 8).
    """
    if len(obs) < 2:
        return 0.0
    
    is_ensemble = isinstance(reward_model_or_ensemble, RewardModelEnsemble)
    obs_t = torch.tensor(obs, dtype=torch.float32, device=device)
    act_t = torch.tensor(actions, dtype=torch.float32, device=device)
    
    with torch.no_grad():
        if is_ensemble:
            pred_r = reward_model_or_ensemble.predict_reward(obs_t, act_t).cpu().numpy()
        else:
            pred_r = reward_model_or_ensemble(obs_t, act_t).cpu().numpy()
            
    std_true = np.std(true_rewards)
    std_pred = np.std(pred_r)
    
    if std_true < 1e-8 or std_pred < 1e-8:
        return 0.0
    
    corr = np.corrcoef(true_rewards, pred_r)[0, 1]
    return float(corr) if not np.isnan(corr) else 0.0


def compute_ensemble_disagreement(
    ensemble: RewardModelEnsemble,
    obs: np.ndarray,
    actions: np.ndarray,
    device: str = "cpu"
) -> float:
    """
    Computes mean standard deviation across ensemble members on recent rollout transitions.
    Quantifies epistemic uncertainty / distribution shift (Proposal Section 6.4 & 8).
    """
    obs_t = torch.tensor(obs, dtype=torch.float32, device=device)
    act_t = torch.tensor(actions, dtype=torch.float32, device=device)
    
    with torch.no_grad():
        _, disagreement = ensemble(obs_t, act_t)
        mean_disagreement = disagreement.mean().item()
        
    return float(mean_disagreement)
