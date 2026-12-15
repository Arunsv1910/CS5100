"""
Neural network architectures for Policy, Value function, and Reward Model(s),
including Reward Normalization and Reward Model Ensembles.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Tuple, List, Optional
from torch.distributions import Normal, Categorical


class SquashedNormal:
    """Diagonal Gaussian transformed with tanh to respect bounded actions."""
    def __init__(self, loc: torch.Tensor, scale: torch.Tensor):
        self.base_dist = Normal(loc, scale)

    @property
    def mean(self) -> torch.Tensor:
        return torch.tanh(self.base_dist.mean)

    def sample(self) -> torch.Tensor:
        return torch.tanh(self.base_dist.sample())

    def log_prob(self, actions: torch.Tensor) -> torch.Tensor:
        bounded = actions.clamp(-1.0 + 1e-6, 1.0 - 1e-6)
        latent = torch.atanh(bounded)
        log_det_jacobian = 2.0 * (
            np.log(2.0) - latent - torch.nn.functional.softplus(-2.0 * latent)
        )
        return self.base_dist.log_prob(latent) - log_det_jacobian


class PolicyNetwork(nn.Module):
    """
    PPO Policy Network.
    Continuous action space: Gaussian distribution with mean head and learnable log_std.
    Discrete action space: Categorical distribution with action logits.
    Uses 2 hidden layers with 64 units and Tanh activations.
    """
    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        continuous: bool = True,
        hidden_dim: int = 64,
        squash: bool = True,
    ):
        super().__init__()
        self.continuous = continuous
        self.squash = squash
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, act_dim)
        )
        
        if self.continuous:
            self.log_std = nn.Parameter(torch.zeros(act_dim))
        
        # Orthogonal weight initialization
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.zeros_(m.bias)
        if self.continuous:
            # Initialize last layer with small gain for continuous actions
            nn.init.orthogonal_(self.net[-1].weight, gain=0.01)
    
    def forward(self, obs: torch.Tensor):
        x = self.net(obs)
        if self.continuous:
            std = self.log_std.exp().expand_as(x)
            return SquashedNormal(x, std) if self.squash else Normal(x, std)
        else:
            return Categorical(logits=x)


class ValueNetwork(nn.Module):
    """
    PPO Critic / Value Network V(s).
    2 hidden layers with 64 units and Tanh activations.
    """
    def __init__(self, obs_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.net[-1].weight, gain=1.0)
    
    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs).squeeze(-1)


class RewardModel(nn.Module):
    """
    Single Reward Model network r_hat(s, a).
    2 hidden layers with 64 units and ReLU activations (Christiano et al. 2017 & Proposal Section 6.1).
    """
    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        in_dim = obs_dim + act_dim
        
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.net[-1].weight, gain=0.1)

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        """
        obs: (batch, obs_dim) or (..., obs_dim)
        act: (batch, act_dim) or (..., act_dim)
        Returns: (...,) predicted rewards
        """
        if len(act.shape) < len(obs.shape):
            act = act.unsqueeze(-1)
        x = torch.cat([obs, act.float()], dim=-1)
        return self.net(x).squeeze(-1)


class RewardModelEnsemble(nn.Module):
    """
    Ensemble of M independently initialized reward models (Proposal Section 6.4).
    The predicted reward is the ensemble mean.
    Ensemble spread (std across members) quantifies epistemic uncertainty / distribution shift.
    """
    def __init__(self, obs_dim: int, act_dim: int, num_models: int = 3, hidden_dim: int = 64):
        super().__init__()
        self.num_models = num_models
        self.models = nn.ModuleList([
            RewardModel(obs_dim, act_dim, hidden_dim) for _ in range(num_models)
        ])
    
    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            mean_reward: mean prediction across ensemble members
            disagreement: standard deviation across ensemble members
        """
        preds = torch.stack([model(obs, act) for model in self.models], dim=0) # (M, ...)
        mean_reward = preds.mean(dim=0)
        disagreement = preds.std(dim=0)
        return mean_reward, disagreement

    def predict_reward(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        """Returns just the mean ensemble reward."""
        mean_r, _ = self.forward(obs, act)
        return mean_r


class RewardNormalizer:
    """
    Intervention 1: Running normalization of learned rewards (Proposal Section 6.2).
    Standardizes predicted rewards to zero mean and unit variance using running statistics.
    Prevents value-function collapse caused by reward scale drift (targets RQ1/H1).
    """
    def __init__(self, clip: float = 10.0, epsilon: float = 1e-8):
        self.clip = clip
        self.epsilon = epsilon
        self.mean = 0.0
        self.var = 1.0
        self.count = 1e-4

    def update(self, rewards: np.ndarray):
        """Update running mean and variance from a batch of rewards (Welford's algorithm)."""
        flat = np.asarray(rewards).ravel()
        batch_mean = np.mean(flat)
        batch_var = np.var(flat)
        batch_count = len(flat)
        
        new_count = self.count + batch_count
        delta = batch_mean - self.mean
        self.mean = self.mean + delta * (batch_count / new_count)
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        M2 = m_a + m_b + (delta ** 2) * (self.count * batch_count / new_count)
        self.var = max(M2 / new_count, 1e-4)
        self.count = new_count

    def normalize(self, reward: float) -> float:
        std = np.sqrt(self.var) + self.epsilon
        norm = (reward - self.mean) / std
        return float(np.clip(norm, -self.clip, self.clip))

    def normalize_array(self, rewards: np.ndarray) -> np.ndarray:
        std = np.sqrt(self.var) + self.epsilon
        norm = (rewards - self.mean) / std
        return np.clip(norm, -self.clip, self.clip)
