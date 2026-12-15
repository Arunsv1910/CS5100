import torch
import torch.optim as optim
import numpy as np
from reward_model import RewardModel, PreferenceDatabase, synthetic_oracle, preference_loss
from collect_segments import collect_segments_from_env

def train_reward_model(
    num_segments: int = 200,
    seg_length: int = 25,
    num_preferences: int = 500,
    batch_size: int = 32,
    epochs: int = 50,
    lr: float = 1e-3,
    seed: int = 42
):
    np.random.seed(seed)
    torch.manual_seed(seed)

    # Step 1: Collect segments from random policy
    print("Collecting segments from HalfCheetah...")
    buf = collect_segments_from_env(num_segments=num_segments, seg_length=seg_length, seed=seed)
    print(f"Collected {len(buf)} segments")

    # Step 2: Generate synthetic preferences
    print(f"Generating {num_preferences} preference labels...")
    pref_db = PreferenceDatabase()
    for _ in range(num_preferences):
        s1, s2 = buf.sample_pair()
        label = synthetic_oracle(s1, s2)
        pref_db.add(s1, s2, label)
    print(f"Preferences stored: {len(pref_db)}")

    # Step 3: Train reward model
    obs_dim = 17  # HalfCheetah
    model = RewardModel(obs_dim=obs_dim)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    print(f"\nTraining reward model for {epochs} epochs...")
    for epoch in range(epochs):
        batch = pref_db.sample_batch(batch_size)
        loss = preference_loss(model, batch)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch+1}/{epochs} — Loss: {loss.item():.4f}")

    # Step 4: Evaluate — does the model agree with the oracle?
    print("\nEvaluating reward model agreement with oracle...")
    correct = 0
    total = 100
    for _ in range(total):
        s1, s2 = buf.sample_pair()
        oracle_label = synthetic_oracle(s1, s2)

        with torch.no_grad():
            obs1 = torch.tensor(s1.observations, dtype=torch.float32)
            obs2 = torch.tensor(s2.observations, dtype=torch.float32)
            r1 = model(obs1).sum().item()
            r2 = model(obs2).sum().item()

        # Model's prediction
        if r1 > r2:
            model_label = (1.0, 0.0)
        elif r2 > r1:
            model_label = (0.0, 1.0)
        else:
            model_label = (0.5, 0.5)

        if model_label == oracle_label:
            correct += 1

    accuracy = correct / total * 100
    print(f"Agreement with oracle: {accuracy:.1f}%")

    # Save the model
    torch.save(model.state_dict(), "reward_model_trained.pt")
    print("Model saved to reward_model_trained.pt")

    return model

if __name__ == "__main__":
    train_reward_model()
