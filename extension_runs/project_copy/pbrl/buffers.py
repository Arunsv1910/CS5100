"""
Trajectory segment buffers, preference databases (unbounded and bounded FIFO),
and PPO rollout buffer.
"""

import numpy as np
import torch
from collections import deque
from dataclasses import dataclass
from typing import List, Tuple, Optional


@dataclass
class Segment:
    """A fixed-length snippet of an agent's trajectory."""
    observations: np.ndarray  # shape: (seg_length, obs_dim)
    actions: np.ndarray       # shape: (seg_length, act_dim)
    rewards: np.ndarray       # shape: (seg_length,) - true rewards (oracle only)


class SegmentBuffer:
    """Stores segments extracted from recent rollouts."""
    def __init__(self, max_size: int = 2000):
        self.segments: deque = deque(maxlen=max_size)

    def add(self, seg: Segment):
        self.segments.append(seg)

    def sample_pair(self) -> Tuple[Segment, Segment]:
        idx = np.random.choice(len(self.segments), size=2, replace=False)
        return self.segments[idx[0]], self.segments[idx[1]]

    def __len__(self):
        return len(self.segments)


class PreferenceDatabase:
    """
    Stores pairwise preference comparisons (seg1, seg2, label).
    
    In Baseline PbRL (Condition B, N, E):
        bounded = False: Unbounded growing database. Accumulates all historical labels.
        Diagnosed failure mode: Catastrophic database interference.
        
    In Intervention 2 (Condition F, A):
        bounded = True, capacity = K (default 2000): Bounded FIFO buffer (Proposal Section 6.3).
        Discards oldest comparisons when full so the reward model trains only on recent policies.
    """
    def __init__(self, bounded: bool = False, capacity: int = 2000):
        if bounded and capacity <= 0:
            raise ValueError("FIFO capacity must be positive")
        self.bounded = bounded
        self.capacity = capacity
        if bounded:
            self.data: deque = deque(maxlen=capacity)
        else:
            self.data: list = []

    def add(self, seg1: Segment, seg2: Segment, label: Tuple[float, float]):
        self.data.append((seg1, seg2, label))

    def sample_batch(self, batch_size: int) -> list:
        """Sample a batch uniformly without replacement (or with replacement if batch_size > len)."""
        n = len(self.data)
        if n == 0:
            return []
        if n < batch_size:
            indices = np.random.choice(n, size=batch_size, replace=True)
        else:
            indices = np.random.choice(n, size=batch_size, replace=False)
        return [self.data[i] for i in indices]

    def sample_bootstrap(self, sample_size: Optional[int] = None) -> list:
        """
        Intervention 3 bootstrap resampling:
        Draw N samples with replacement from the database for training an ensemble member.
        """
        n = len(self.data)
        if n == 0:
            return []
        size = sample_size if sample_size is not None else n
        indices = np.random.choice(n, size=size, replace=True)
        return [self.data[i] for i in indices]

    def __len__(self):
        return len(self.data)


class RolloutBuffer:
    """Stores transitions collected during a policy rollout for PPO updates."""
    def __init__(self):
        self.obs = []
        self.actions = []
        self.policy_actions = []
        self.log_probs = []
        self.rewards = []
        self.values = []
        self.dones = []

    def store(self, obs, action, log_prob, reward, value, done, policy_action=None):
        self.obs.append(obs)
        self.actions.append(action)
        self.policy_actions.append(action if policy_action is None else policy_action)
        self.log_probs.append(log_prob)
        self.rewards.append(reward)
        self.values.append(value)
        self.dones.append(done)

    def get(self):
        return (
            np.array(self.obs, dtype=np.float32),
            np.array(self.actions, dtype=np.float32),
            np.array(self.log_probs, dtype=np.float32),
            np.array(self.rewards, dtype=np.float32),
            np.array(self.values, dtype=np.float32),
            np.array(self.dones, dtype=np.float32),
        )

    def get_policy_actions(self):
        return np.array(self.policy_actions, dtype=np.float32)

    def __len__(self):
        return len(self.obs)
