import torch
import torch.nn as nn
import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple

# --- Step 1: Segment storage ---

@dataclass
class Segment:
    observations: np.ndarray  # shape: (seg_length, obs_dim)
    actions: np.ndarray       # shape: (seg_length, act_dim)
    rewards: np.ndarray       # shape: (seg_length,) — true env rewards, used only by oracle

class SegmentBuffer:
    def __init__(self):
        self.segments: List[Segment] = []

    def add(self, segment: Segment):
        self.segments.append(segment)

    def sample_pair(self) -> Tuple[Segment, Segment]:
        idx = np.random.choice(len(self.segments), size=2, replace=False)
        return self.segments[idx[0]], self.segments[idx[1]]

    def __len__(self):
        return len(self.segments)

# --- Step 2: Synthetic oracle ---

def synthetic_oracle(seg1: Segment, seg2: Segment):
    """Compare two segments by true cumulative reward. Returns preference label."""
    r1 = seg1.rewards.sum()
    r2 = seg2.rewards.sum()
    if r1 > r2:
        return (1.0, 0.0)
    elif r2 > r1:
        return (0.0, 1.0)
    else:
        return (0.5, 0.5)

# --- Step 3: Preference database ---

class PreferenceDatabase:
    def __init__(self):
        self.data: List[Tuple[Segment, Segment, Tuple[float, float]]] = []

    def add(self, seg1: Segment, seg2: Segment, label: Tuple[float, float]):
        self.data.append((seg1, seg2, label))

    def sample_batch(self, batch_size: int):
        indices = np.random.choice(len(self.data), size=min(batch_size, len(self.data)), replace=False)
        return [self.data[i] for i in indices]

    def __len__(self):
        return len(self.data)

# --- Step 4: Reward model network ---

class RewardModel(nn.Module):
    def __init__(self, obs_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Takes observations, returns predicted reward per timestep."""
        return self.net(obs).squeeze(-1)

# --- Step 5: Bradley-Terry preference loss ---

def preference_loss(reward_model: RewardModel, batch: list, device: str = "cpu") -> torch.Tensor:
    """Cross-entropy loss over predicted preferences using Bradley-Terry model."""
    total_loss = torch.tensor(0.0, device=device)

    for seg1, seg2, label in batch:
        obs1 = torch.tensor(seg1.observations, dtype=torch.float32, device=device)
        obs2 = torch.tensor(seg2.observations, dtype=torch.float32, device=device)

        # Sum predicted rewards over each segment
        r_hat_1 = reward_model(obs1).sum()
        r_hat_2 = reward_model(obs2).sum()

        # Bradley-Terry: softmax over the two cumulative rewards
        log_probs = torch.log_softmax(torch.stack([r_hat_1, r_hat_2]), dim=0)

        # Cross-entropy with oracle label
        label_tensor = torch.tensor(label, dtype=torch.float32, device=device)
        total_loss += -(label_tensor * log_probs).sum()

    return total_loss / len(batch)


if __name__ == "__main__":
    # Quick sanity test
    obs_dim = 17  # HalfCheetah observation dimension
    act_dim = 6   # HalfCheetah action dimension
    seg_len = 25

    # Create dummy segments
    buf = SegmentBuffer()
    for _ in range(10):
        seg = Segment(
            observations=np.random.randn(seg_len, obs_dim),
            actions=np.random.randn(seg_len, act_dim),
            rewards=np.random.randn(seg_len)
        )
        buf.add(seg)

    # Test oracle and preference database
    pref_db = PreferenceDatabase()
    for _ in range(5):
        s1, s2 = buf.sample_pair()
        label = synthetic_oracle(s1, s2)
        pref_db.add(s1, s2, label)

    # Test reward model and loss
    model = RewardModel(obs_dim=obs_dim)
    batch = pref_db.sample_batch(3)
    loss = preference_loss(model, batch)

    print(f"Segments in buffer: {len(buf)}")
    print(f"Preferences in DB: {len(pref_db)}")
    print(f"Loss on random batch: {loss.item():.4f}")
    print("All components working.")
