"""
Synthetic Oracle and Bradley-Terry preference loss calculation.
Simulates human feedback by comparing trajectory segments using true environment rewards.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Tuple, List, Union
from pbrl.buffers import Segment, PreferenceDatabase
from pbrl.models import RewardModel, RewardModelEnsemble


def synthetic_oracle(seg1: Segment, seg2: Segment) -> Tuple[float, float]:
    """
    Synthetic oracle simulating human feedback (Proposal Section 4 & 5).
    Compares two trajectory segments by their true cumulative environment rewards:
        (1.0, 0.0) if seg1 has higher sum of true rewards
        (0.0, 1.0) if seg2 has higher sum of true rewards
        (0.5, 0.5) if tied
    True rewards are strictly hidden from the policy and reward model.
    """
    r1 = float(np.sum(seg1.rewards))
    r2 = float(np.sum(seg2.rewards))
    if r1 > r2:
        return (1.0, 0.0)
    elif r2 > r1:
        return (0.0, 1.0)
    else:
        return (0.5, 0.5)


def ensemble_active_pair(
    ensemble: RewardModelEnsemble,
    candidate_segments: List[Segment],
    device: str = "cpu"
) -> Tuple[Segment, Segment]:
    """Select a pair whose ensemble members most disagree on segment totals."""
    if len(candidate_segments) < 2:
        return candidate_segments[0], candidate_segments[0]

    pair_candidates = []
    for i in range(len(candidate_segments)):
        for j in range(i + 1, len(candidate_segments)):
            pair_candidates.append((i, j))
    if not pair_candidates:
        return candidate_segments[0], candidate_segments[0]

    disagreement_scores = []
    for i, j in pair_candidates:
        s1 = candidate_segments[i]
        s2 = candidate_segments[j]
        o1 = torch.tensor(s1.observations, dtype=torch.float32, device=device).unsqueeze(0)
        a1 = torch.tensor(s1.actions, dtype=torch.float32, device=device).unsqueeze(0)
        o2 = torch.tensor(s2.observations, dtype=torch.float32, device=device).unsqueeze(0)
        a2 = torch.tensor(s2.actions, dtype=torch.float32, device=device).unsqueeze(0)

        with torch.no_grad():
            p1 = torch.stack([m(o1, a1).sum(dim=-1) for m in ensemble.models])
            p2 = torch.stack([m(o2, a2).sum(dim=-1) for m in ensemble.models])
            member_votes = p1 - p2
            disagreement = member_votes.std(dim=0).item()
        disagreement_scores.append(disagreement)

    best = int(np.argmax(disagreement_scores))
    i, j = pair_candidates[best]
    return candidate_segments[i], candidate_segments[j]


def preference_loss(
    model: nn.Module,
    batch: List[Tuple[Segment, Segment, Tuple[float, float]]],
    device: str = "cpu"
) -> torch.Tensor:
    """
    Bradley-Terry cross-entropy loss (Proposal Section 2.3 & 6.1):
        P(σ¹ > σ²) = exp(Σ r_hat(s_t¹, a_t¹)) / [exp(Σ r_hat(s_t¹, a_t¹)) + exp(Σ r_hat(s_t², a_t²))]
    Vectorized over batch for maximum training speed.
    """
    if len(batch) == 0:
        return torch.tensor(0.0, device=device)
    
    o1 = torch.tensor(np.array([s[0].observations for s in batch]), dtype=torch.float32, device=device)
    a1 = torch.tensor(np.array([s[0].actions for s in batch]), dtype=torch.float32, device=device)
    o2 = torch.tensor(np.array([s[1].observations for s in batch]), dtype=torch.float32, device=device)
    a2 = torch.tensor(np.array([s[1].actions for s in batch]), dtype=torch.float32, device=device)
    labels = torch.tensor(np.array([s[2] for s in batch]), dtype=torch.float32, device=device)
    
    # Model forward pass on (B, L, ...)
    r1_sum = model(o1, a1).sum(dim=-1)  # (B,)
    r2_sum = model(o2, a2).sum(dim=-1)  # (B,)
    
    logits = torch.stack([r1_sum, r2_sum], dim=-1)  # (B, 2)
    log_probs = torch.log_softmax(logits, dim=-1)   # (B, 2)
    
    loss = -(labels * log_probs).sum(dim=-1).mean()
    return loss


def train_single_reward_model(
    model: RewardModel,
    optimizer: torch.optim.Optimizer,
    pref_db: PreferenceDatabase,
    batch_size: int = 32,
    epochs: int = 10,
    bootstrap: bool = False,
    device: str = "cpu"
) -> float:
    """
    Trains a single reward model for `epochs` epochs on minibatches from `pref_db`.
    If `bootstrap` is True, samples with replacement from the database first.
    """
    if len(pref_db) < 2:
        return 0.0
    
    model.train()
    
    # Bootstrap sample for ensemble members if requested
    dataset = pref_db.sample_bootstrap() if bootstrap else list(pref_db.data)
    n = len(dataset)
    if n == 0:
        return 0.0
    
    total_loss = 0.0
    updates = 0
    
    for _ in range(epochs):
        indices = np.random.permutation(n)
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            batch = [dataset[i] for i in indices[start:end]]
            if len(batch) == 0:
                continue
            
            loss = preference_loss(model, batch, device=device)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            total_loss += loss.item()
            updates += 1
            
    return total_loss / max(updates, 1)


def train_ensemble_reward_models(
    ensemble: RewardModelEnsemble,
    optimizers: List[torch.optim.Optimizer],
    pref_db: PreferenceDatabase,
    batch_size: int = 32,
    epochs: int = 10,
    device: str = "cpu"
) -> float:
    """
    Trains each member of the ensemble independently on a bootstrap resample of pref_db.
    """
    losses = []
    for model, opt in zip(ensemble.models, optimizers):
        l = train_single_reward_model(
            model=model,
            optimizer=opt,
            pref_db=pref_db,
            batch_size=batch_size,
            epochs=epochs,
            bootstrap=True,
            device=device
        )
        losses.append(l)
    return float(np.mean(losses))
