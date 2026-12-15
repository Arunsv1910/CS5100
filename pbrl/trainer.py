"""
Core Trainer supporting all experimental conditions:
  R: Random policy baseline (floor)
  O: PPO with true reward (ceiling)
  B: Baseline PbRL (no fixes: single net, unbounded DB, unnormalized rewards)
  N: Intervention 1 - Reward Normalization (targets RQ1/H1)
  F: Intervention 2 - Bounded FIFO Preference Buffer (targets RQ2/H2)
  E: Intervention 3 - Reward-Model Ensemble (targets RQ3/H3)
  A: All Three Fixes Combined (targets RQ4/H4)
"""

import os
import time
import numpy as np
import torch
import torch.optim as optim
import gymnasium as gym
from typing import Dict, Any, List, Tuple, Optional

from pbrl.models import PolicyNetwork, ValueNetwork, RewardModel, RewardModelEnsemble, RewardNormalizer
from pbrl.buffers import Segment, SegmentBuffer, PreferenceDatabase, RolloutBuffer
from pbrl.oracle import (
    synthetic_oracle, preference_loss, ensemble_active_pair,
    train_single_reward_model, train_ensemble_reward_models
)
from pbrl.ppo import compute_gae, ppo_update
from pbrl.diagnostics import (
    evaluate_policy, compute_oracle_agreement,
    compute_reward_correlation, compute_ensemble_disagreement
)


def extract_segments_from_rollout(
    rollout_buf: RolloutBuffer,
    true_rewards: np.ndarray,
    seg_length: int = 25
) -> List[Segment]:
    """Slices rollout transitions into segments carrying oracle-only rewards."""
    obs_arr, act_arr, _, _, _, _ = rollout_buf.get()
    rew_arr = np.asarray(true_rewards, dtype=np.float32)
    if len(rew_arr) != len(obs_arr):
        raise ValueError("true rewards must align with rollout transitions")
    n_full = len(obs_arr) // seg_length
    segments = []
    for i in range(n_full):
        start = i * seg_length
        end = start + seg_length
        segments.append(Segment(
            observations=obs_arr[start:end],
            actions=act_arr[start:end],
            rewards=rew_arr[start:end]
        ))
    return segments


def _segment_pair_key(seg1: Segment, seg2: Segment) -> frozenset:
    return frozenset((id(seg1), id(seg2)))


def _sample_heldout_pairs(
    segments: List[Segment],
    excluded_pair_keys: set,
    count: int = 20
) -> List[Tuple[Segment, Segment]]:
    candidates = [
        (segments[i], segments[j])
        for i in range(len(segments))
        for j in range(i + 1, len(segments))
        if _segment_pair_key(segments[i], segments[j]) not in excluded_pair_keys
    ]
    selected_count = min(count, len(candidates))
    if selected_count == 0:
        return []
    selected = np.random.choice(len(candidates), size=selected_count, replace=False)
    return [candidates[i] for i in selected]


def _prepare_continuous_action(
    sampled_action: np.ndarray,
    action_space: gym.spaces.Box,
    clip_actions: bool
) -> Tuple[np.ndarray, float]:
    """Return the executed action and the fraction of sampled components out of bounds."""
    sampled_action = np.asarray(sampled_action, dtype=np.float32)
    out_of_bounds = (sampled_action < action_space.low) | (sampled_action > action_space.high)
    executed_action = (
        np.clip(sampled_action, action_space.low, action_space.high)
        if clip_actions else sampled_action.copy()
    )
    return executed_action, float(np.mean(out_of_bounds))


def _mean_out_of_bounds_action_fraction(fractions: List[float]) -> Optional[float]:
    return float(np.mean(fractions)) if fractions else None


def run_experiment(
    condition: str,
    seed: int,
    env_name: str = "HalfCheetah-v4",
    total_iterations: int = 300,
    rollout_steps: int = 2048,
    seg_length: int = 25,
    prefs_per_iter: int = 20,
    fifo_capacity: int = 2000,
    eval_interval: int = 10,
    eval_episodes: int = 10,
    device: str = "cpu",
    verbose: bool = True,
    active_query: bool = False,
    uncertainty_beta: Optional[float] = None,
    artifact_dir: str = ".",
    squash_actions: bool = True,
    clip_actions: bool = True,
    reproduce_oracle_bug: bool = False
) -> Dict[str, Any]:
    """
    Runs a single experimental condition with the given seed.
    
    Args:
        condition: 'R', 'O', 'B', 'N', 'F', 'E', 'A', 'Q', 'U', or 'V'
        seed: random seed (e.g. 42, 123, 456)
        env_name: 'HalfCheetah-v4' or 'CartPole-v1'
        total_iterations: default 300
        rollout_steps: default 2048
        seg_length: 25 for HalfCheetah, 10 for CartPole
        prefs_per_iter: 20 for HalfCheetah, 10 for CartPole
        fifo_capacity: 2000 for bounded buffer
    """
    condition = condition.upper()
    valid_conditions = {'R', 'O', 'B', 'N', 'F', 'E', 'A', 'Q', 'U', 'V'}
    if condition not in valid_conditions:
        raise ValueError(f"Unknown condition {condition!r}; expected one of {sorted(valid_conditions)}")
    if uncertainty_beta is not None and uncertainty_beta < 0:
        raise ValueError("uncertainty_beta must be non-negative")
    if condition == 'U' and uncertainty_beta is None:
        uncertainty_beta = 1.0
    if uncertainty_beta is None:
        uncertainty_beta = 0.0
    use_true_reward = (condition == 'O')
    use_normalization = condition in ('N', 'A')
    use_fifo_buffer = condition in ('F', 'A')
    use_ensemble = condition in ('E', 'A', 'Q', 'U')
    use_active_query = active_query or condition == 'Q'
    use_value_clipping = condition == 'V'
    if use_active_query and not use_ensemble:
        raise ValueError("Active preference queries require an ensemble condition")
    if uncertainty_beta > 0 and not use_ensemble:
        raise ValueError("Uncertainty penalties require an ensemble condition")

    torch.set_num_threads(2)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    env = gym.make(env_name)
    eval_env = gym.make(env_name)
    is_continuous = isinstance(env.action_space, gym.spaces.Box)
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0] if is_continuous else env.action_space.n
    
    # -------------------------------------------------------------
    # Condition R: Random Policy Floor
    # -------------------------------------------------------------
    if condition == 'R':
        if verbose:
            print(f"[{condition} seed={seed}] Evaluating Random Policy floor...", flush=True)
        eval_mean, eval_std = evaluate_policy(
            env_name, None, num_episodes=50, random_policy=True, env=eval_env,
            seed=seed
        )
        env.close()
        eval_env.close()
        return {
            "condition": condition,
            "seed": seed,
            "eval_mean": [eval_mean],
            "eval_std": [eval_std],
            "final_return": eval_mean,
            "final_std": eval_std
        }
    
    # -------------------------------------------------------------
    # Networks & Optimizers
    # -------------------------------------------------------------
    policy = PolicyNetwork(
        obs_dim, act_dim, continuous=is_continuous, hidden_dim=64,
        squash=squash_actions
    ).to(device)
    value_fn = ValueNetwork(obs_dim, hidden_dim=64).to(device)
    
    policy_opt = optim.Adam(policy.parameters(), lr=3e-4)
    value_opt = optim.Adam(value_fn.parameters(), lr=3e-4)
    
    # Reward Model(s)
    # CartPole discrete action is represented as a single float/int index (dim 1)
    rm_act_dim = act_dim if is_continuous else 1
    
    if not use_true_reward:
        if use_ensemble:
            ensemble = RewardModelEnsemble(obs_dim, rm_act_dim, num_models=3, hidden_dim=64).to(device)
            ensemble_opts = [optim.Adam(m.parameters(), lr=1e-3) for m in ensemble.models]
            single_rm = None
            single_opt = None
        else:
            single_rm = RewardModel(obs_dim, rm_act_dim, hidden_dim=64).to(device)
            single_opt = optim.Adam(single_rm.parameters(), lr=1e-3)
            ensemble = None
            ensemble_opts = None
            
        reward_normalizer = RewardNormalizer() if use_normalization else None
        pref_db = PreferenceDatabase(bounded=use_fifo_buffer, capacity=fifo_capacity)
        seg_buffer = SegmentBuffer(max_size=3000)
    else:
        single_rm = None
        single_opt = None
        ensemble = None
        ensemble_opts = None
        reward_normalizer = None
        pref_db = None
        seg_buffer = None
        
    # Logging storage
    log = {
        "condition": condition,
        "seed": seed,
        "env_name": env_name,
        "total_iterations": total_iterations,
        "rollout_steps": rollout_steps,
        "fifo_capacity": fifo_capacity,
        "active_query": use_active_query,
        "uncertainty_beta": uncertainty_beta,
        "value_clipping": use_value_clipping,
        "artifact_dir": artifact_dir,
        "squash_actions": squash_actions,
        "clip_actions": clip_actions,
        "iteration": [],
        "eval_mean": [],
        "eval_std": [],
        "out_of_bounds_action_fraction": [],
        "policy_loss": [],
        "value_loss": [],
        "oracle_agreement": [],
        "reward_correlation": [],
        "reward_model_loss": [],
        "ensemble_disagreement": [],
        "num_preferences": [],
        "reward_mean": [],
        "reward_std": []
    }
    
    start_time = time.time()
    held_out_eval_pairs: List[Tuple[Segment, Segment, Tuple[float, float]]] = []
    
    obs, _ = env.reset(seed=seed)
    
    for iteration in range(total_iterations):
        rollout_buf = RolloutBuffer()
        true_rewards_rollout = []
        raw_learned_rewards = []
        out_of_bounds_action_fractions = []
        
        # 1. Collect Rollout
        for step in range(rollout_steps):
            obs_t = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            with torch.no_grad():
                dist = policy(obs_t)
                sampled_action = dist.sample()
                if is_continuous:
                    log_prob = dist.log_prob(sampled_action).sum(dim=-1).item()
                    policy_action_np = sampled_action.squeeze(0).cpu().numpy()
                    action_np, out_of_bounds_fraction = _prepare_continuous_action(
                        policy_action_np, env.action_space, clip_actions
                    )
                    out_of_bounds_action_fractions.append(out_of_bounds_fraction)
                    action_env = action_np
                else:
                    log_prob = dist.log_prob(sampled_action).item()
                    action_env = sampled_action.squeeze(0).cpu().item()
                    action_np = np.array([action_env], dtype=np.float32)
                    policy_action_np = action_np
                value = value_fn(obs_t).item()
                
            next_obs, true_reward, terminated, truncated, _ = env.step(action_env)
            done = terminated or truncated
            true_rewards_rollout.append(true_reward)
            
            # Determine reward signal for PPO
            if use_true_reward:
                r_for_ppo = true_reward
            else:
                # Query reward model
                with torch.no_grad():
                    o_t = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                    a_t = torch.tensor(action_np, dtype=torch.float32, device=device).unsqueeze(0)
                    if use_ensemble:
                        r_mean, r_disagreement = ensemble(o_t, a_t)
                        r_pred = (
                            r_mean - uncertainty_beta * r_disagreement
                        ).item()
                    else:
                        r_pred = single_rm(o_t, a_t).item()
                        
                raw_learned_rewards.append(r_pred)
                r_for_ppo = r_pred
                    
            rollout_buf.store(
                obs, action_np, log_prob, r_for_ppo, value, float(done),
                policy_action=policy_action_np
            )
            
            if done:
                obs, _ = env.reset()
            else:
                obs = next_obs
                
        # 2. Preference Data Collection & Oracle Labeling (for PbRL conditions)
        rm_loss = 0.0
        if not use_true_reward:
            seg_rewards = (
                rollout_buf.get()[3]
                if reproduce_oracle_bug else true_rewards_rollout
            )
            new_segs = extract_segments_from_rollout(
                rollout_buf, seg_rewards, seg_length=seg_length
            )
            for seg in new_segs:
                seg_buffer.add(seg)
                
            # Sample pairs for training
            if len(seg_buffer) >= 2:
                excluded_pair_keys = {
                    _segment_pair_key(pair[0], pair[1]) for pair in pref_db.data
                }
                for _ in range(prefs_per_iter):
                    if use_active_query and use_ensemble:
                        candidates = [seg_buffer.segments[i] for i in np.random.choice(
                            len(seg_buffer), size=min(12, len(seg_buffer)), replace=False
                        )]
                        s1, s2 = ensemble_active_pair(ensemble, candidates, device=device)
                    else:
                        s1, s2 = seg_buffer.sample_pair()
                    label = synthetic_oracle(s1, s2)
                    pref_db.add(s1, s2, label)
                    excluded_pair_keys.add(_segment_pair_key(s1, s2))
                    
                # Evaluate on unique pairs from this rollout only, excluded from training.
                selected_pairs = _sample_heldout_pairs(new_segs, excluded_pair_keys)
                held_out_eval_pairs = [
                    (seg1, seg2, synthetic_oracle(seg1, seg2))
                    for seg1, seg2 in selected_pairs
                ]
                
            # 3. Train Reward Model
            if len(pref_db) >= 32:
                if use_ensemble:
                    rm_loss = train_ensemble_reward_models(
                        ensemble, ensemble_opts, pref_db,
                        batch_size=32, epochs=10, device=device
                    )
                else:
                    rm_loss = train_single_reward_model(
                        single_rm, single_opt, pref_db,
                        batch_size=32, epochs=10, bootstrap=False, device=device
                    )
                    
        # 4. PPO Policy & Value Updates
        obs_arr, act_arr, lp_arr, rew_arr, val_arr, done_arr = rollout_buf.get()
        policy_act_arr = rollout_buf.get_policy_actions()
        
        # Apply Intervention 1: Reward Normalization across rollout states (Proposal Section 6.2)
        if use_normalization:
            reward_normalizer.update(np.asarray(raw_learned_rewards, dtype=np.float32))
            rew_arr = reward_normalizer.normalize_array(rew_arr)
            normalized_reward_mean = float(np.mean(rew_arr))
            normalized_reward_std = float(np.std(rew_arr))
        else:
            normalized_reward_mean = float(np.mean(rew_arr))
            normalized_reward_std = float(np.std(rew_arr))
            
        if done:
            bootstrap_value = 0.0
        else:
            bootstrap_obs = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            with torch.no_grad():
                bootstrap_value = value_fn(bootstrap_obs).item()
        advantages, returns = compute_gae(
            rew_arr, val_arr, done_arr, gamma=0.99, lam=0.95,
            bootstrap_value=bootstrap_value
        )
        p_loss, v_loss = ppo_update(
            policy, value_fn, policy_opt, value_opt,
            obs_arr, policy_act_arr, lp_arr, advantages, returns,
            clip_eps=0.2, epochs=10, batch_size=64, device=device,
            old_values=val_arr,
            value_clip_eps=0.2 if use_value_clipping else None
        )
        
        # 5. Periodic Diagnostics & Logging
        if (iteration + 1) % eval_interval == 0 or iteration == 0 or (iteration + 1) == total_iterations:
            eval_mean, eval_std = evaluate_policy(
                env_name, policy, num_episodes=eval_episodes, device=device,
                env=eval_env, seed=seed + (iteration + 1) * eval_episodes,
                clip_actions=clip_actions
            )
            
            # Oracle agreement & correlation
            if not use_true_reward and len(held_out_eval_pairs) > 0:
                rm_to_eval = ensemble if use_ensemble else single_rm
                agreement = compute_oracle_agreement(rm_to_eval, held_out_eval_pairs, device=device)
                correlation = compute_reward_correlation(
                    rm_to_eval, obs_arr, act_arr, np.array(true_rewards_rollout, dtype=np.float32), device=device
                )
                if use_ensemble:
                    disagreement = compute_ensemble_disagreement(ensemble, obs_arr, act_arr, device=device)
                else:
                    disagreement = 0.0
            else:
                agreement = 100.0 if use_true_reward else 50.0
                correlation = 1.0 if use_true_reward else 0.0
                disagreement = 0.0
                
            num_prefs = len(pref_db) if pref_db is not None else 0
            
            log["iteration"].append(iteration + 1)
            log["eval_mean"].append(eval_mean)
            log["eval_std"].append(eval_std)
            log["out_of_bounds_action_fraction"].append(
                _mean_out_of_bounds_action_fraction(out_of_bounds_action_fractions)
            )
            log["policy_loss"].append(p_loss)
            log["value_loss"].append(v_loss)
            log["oracle_agreement"].append(agreement)
            log["reward_correlation"].append(correlation)
            log["reward_model_loss"].append(rm_loss)
            log["ensemble_disagreement"].append(disagreement)
            log["num_preferences"].append(num_prefs)
            log["reward_mean"].append(normalized_reward_mean)
            log["reward_std"].append(normalized_reward_std)
            
            elapsed = time.time() - start_time
            if verbose:
                dis_str = f" | EnsDis: {disagreement:.3f}" if use_ensemble else ""
                print(f"[{condition} seed={seed}] Iter {iteration+1:3d}/{total_iterations} | "
                      f"Eval: {eval_mean:7.1f} ± {eval_std:5.1f} | "
                      f"V-Loss: {v_loss:6.2f} | Agr: {agreement:5.1f}% | Corr: {correlation:5.2f}"
                      f"{dis_str} | Time: {elapsed:4.0f}s", flush=True)
                      
    env.close()
    eval_env.close()
    
    # Save model weights
    save_tag = f"{condition}_seed{seed}"
    os.makedirs(artifact_dir, exist_ok=True)
    torch.save(policy.state_dict(), os.path.join(artifact_dir, f"policy_{save_tag}.pt"))
    if single_rm is not None:
        torch.save(single_rm.state_dict(), os.path.join(artifact_dir, f"reward_model_{save_tag}.pt"))
    if ensemble is not None:
        torch.save(ensemble.state_dict(), os.path.join(artifact_dir, f"ensemble_{save_tag}.pt"))
    
    if log["eval_mean"]:
        log["final_return"] = float(log["eval_mean"][-1])
        log["final_std"] = float(log["eval_std"][-1])

    return log
