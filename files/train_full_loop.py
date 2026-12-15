import torch
import torch.optim as optim
import numpy as np
import gymnasium as gym
import json
import time

from reward_model import (
    RewardModel, Segment, SegmentBuffer,
    PreferenceDatabase, synthetic_oracle, preference_loss
)
from ppo_agent import (
    PolicyNetwork, ValueNetwork, RolloutBuffer,
    compute_gae, ppo_update
)


def extract_segments(rollout_buffer: RolloutBuffer, seg_length: int = 25) -> list:
    """Chop a rollout into fixed-length segments."""
    obs_arr, act_arr, _, rew_arr, _, _ = rollout_buffer.get()
    segments = []
    num_full = len(obs_arr) // seg_length

    for i in range(num_full):
        start = i * seg_length
        end = start + seg_length
        seg = Segment(
            observations=obs_arr[start:end],
            actions=act_arr[start:end],
            rewards=rew_arr[start:end]
        )
        segments.append(seg)
    return segments


def collect_rollout(env, policy, value_fn, reward_model, rollout_steps=2048, use_learned_reward=True):
    """Collect a rollout, storing learned reward (from reward model) for PPO
       and true reward separately for logging."""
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

        next_obs, true_reward, terminated, truncated, _ = env.step(action.numpy())
        done = terminated or truncated
        true_rewards.append(true_reward)

        # Use reward model's prediction instead of true reward
        if use_learned_reward:
            with torch.no_grad():
                learned_reward = reward_model(obs_t.unsqueeze(0)).item()
        else:
            learned_reward = true_reward

        buf.store(obs, action.numpy(), log_prob.item(), learned_reward, value.item(), float(done))

        if done:
            obs, _ = env.reset()
        else:
            obs = next_obs

    return buf, np.sum(true_rewards)


def train_reward_model_step(reward_model, reward_optimizer, pref_db, batch_size=32, train_epochs=10):
    """Retrain reward model on current preference database."""
    if len(pref_db) < batch_size:
        return 0.0

    total_loss = 0.0
    for _ in range(train_epochs):
        batch = pref_db.sample_batch(batch_size)
        loss = preference_loss(reward_model, batch)
        reward_optimizer.zero_grad()
        loss.backward()
        reward_optimizer.step()
        total_loss += loss.item()

    return total_loss / train_epochs


def run_full_pbrl(
    total_iterations: int = 50,
    rollout_steps: int = 2048,
    seg_length: int = 25,
    new_preferences_per_iter: int = 20,
    reward_train_epochs: int = 10,
    reward_batch_size: int = 32,
    ppo_epochs: int = 10,
    ppo_batch_size: int = 64,
    seed: int = 42,
):
    np.random.seed(seed)
    torch.manual_seed(seed)

    env = gym.make("HalfCheetah-v4")
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]

    # Initialize all components
    policy = PolicyNetwork(obs_dim, act_dim)
    value_fn = ValueNetwork(obs_dim)
    reward_model = RewardModel(obs_dim)

    policy_opt = optim.Adam(policy.parameters(), lr=3e-4)
    value_opt = optim.Adam(value_fn.parameters(), lr=1e-3)
    reward_opt = optim.Adam(reward_model.parameters(), lr=1e-3)

    seg_buffer = SegmentBuffer()
    pref_db = PreferenceDatabase()

    log = {
        "iteration": [],
        "true_reward": [],
        "reward_model_loss": [],
        "policy_loss": [],
        "value_loss": [],
        "num_preferences": [],
        "oracle_agreement": [],
    }

    print("=" * 60)
    print("PREFERENCE-BASED RL — FULL TRAINING LOOP")
    print(f"Environment: HalfCheetah-v4")
    print(f"Iterations: {total_iterations}")
    print(f"Rollout steps: {rollout_steps}")
    print(f"New preferences per iteration: {new_preferences_per_iter}")
    print("=" * 60)

    start_time = time.time()

    for iteration in range(total_iterations):
        # --- Phase 1: Collect rollout using learned reward ---
        use_learned = len(pref_db) >= reward_batch_size
        rollout_buf, true_return = collect_rollout(
            env, policy, value_fn, reward_model,
            rollout_steps=rollout_steps,
            use_learned_reward=use_learned
        )

        # --- Phase 2: Extract segments and add preferences ---
        new_segments = extract_segments(rollout_buf, seg_length)
        for seg in new_segments:
            seg_buffer.add(seg)

        if len(seg_buffer) >= 2:
            for _ in range(new_preferences_per_iter):
                s1, s2 = seg_buffer.sample_pair()
                label = synthetic_oracle(s1, s2)
                pref_db.add(s1, s2, label)

        # --- Phase 3: Retrain reward model ---
        rm_loss = train_reward_model_step(
            reward_model, reward_opt, pref_db,
            batch_size=reward_batch_size,
            train_epochs=reward_train_epochs
        )

        # --- Phase 4: PPO update ---
        obs_arr, act_arr, lp_arr, rew_arr, val_arr, done_arr = rollout_buf.get()
        advantages, returns = compute_gae(rew_arr, val_arr, done_arr)
        p_loss, v_loss = ppo_update(
            policy, value_fn, policy_opt, value_opt,
            obs_arr, act_arr, lp_arr, advantages, returns,
            epochs=ppo_epochs, batch_size=ppo_batch_size
        )

        # --- Phase 5: Evaluate oracle agreement ---
        agreement = 0.0
        if len(seg_buffer) >= 2:
            correct = 0
            eval_n = min(50, len(seg_buffer) // 2)
            for _ in range(eval_n):
                s1, s2 = seg_buffer.sample_pair()
                oracle_label = synthetic_oracle(s1, s2)
                with torch.no_grad():
                    o1 = torch.tensor(s1.observations, dtype=torch.float32)
                    o2 = torch.tensor(s2.observations, dtype=torch.float32)
                    r1 = reward_model(o1).sum().item()
                    r2 = reward_model(o2).sum().item()
                pred = (1.0, 0.0) if r1 > r2 else ((0.0, 1.0) if r2 > r1 else (0.5, 0.5))
                if pred == oracle_label:
                    correct += 1
            agreement = correct / eval_n * 100

        # --- Logging ---
        log["iteration"].append(iteration)
        log["true_reward"].append(true_return)
        log["reward_model_loss"].append(rm_loss)
        log["policy_loss"].append(p_loss)
        log["value_loss"].append(v_loss)
        log["num_preferences"].append(len(pref_db))
        log["oracle_agreement"].append(agreement)

        elapsed = time.time() - start_time
        if (iteration + 1) % 5 == 0 or iteration == 0:
            print(f"Iter {iteration+1:3d}/{total_iterations} | "
                  f"True Return: {true_return:8.1f} | "
                  f"RM Loss: {rm_loss:.4f} | "
                  f"Agreement: {agreement:5.1f}% | "
                  f"Prefs: {len(pref_db):5d} | "
                  f"Time: {elapsed:.0f}s")

    # Save everything
    torch.save(policy.state_dict(), "policy_trained.pt")
    torch.save(value_fn.state_dict(), "value_fn_trained.pt")
    torch.save(reward_model.state_dict(), "reward_model_final.pt")

    with open("training_log.json", "w") as f:
        json.dump(log, f, indent=2)

    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print(f"Total time: {time.time() - start_time:.0f}s")
    print(f"Final true return: {true_return:.1f}")
    print(f"Final oracle agreement: {agreement:.1f}%")
    print(f"Total preferences used: {len(pref_db)}")
    print("Saved: policy_trained.pt, value_fn_trained.pt, reward_model_final.pt, training_log.json")
    print("=" * 60)

    env.close()
    return log


if __name__ == "__main__":
    run_full_pbrl(total_iterations=50)
