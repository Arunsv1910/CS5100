import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from torch.distributions import Normal

class PolicyNetwork(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden_dim=64):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )
        self.mean_head = nn.Linear(hidden_dim, act_dim)
        self.log_std = nn.Parameter(torch.zeros(act_dim))

    def forward(self, obs):
        x = self.shared(obs)
        mean = self.mean_head(x)
        std = self.log_std.exp()
        return Normal(mean, std)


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


class RolloutBuffer:
    def __init__(self):
        self.obs = []
        self.actions = []
        self.log_probs = []
        self.rewards = []
        self.values = []
        self.dones = []

    def store(self, obs, action, log_prob, reward, value, done):
        self.obs.append(obs)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.rewards.append(reward)
        self.values.append(value)
        self.dones.append(done)

    def clear(self):
        self.__init__()

    def get(self):
        return (
            np.array(self.obs),
            np.array(self.actions),
            np.array(self.log_probs),
            np.array(self.rewards),
            np.array(self.values),
            np.array(self.dones),
        )


def compute_gae(rewards, values, dones, gamma=0.99, lam=0.95):
    """Generalized Advantage Estimation."""
    advantages = np.zeros_like(rewards)
    last_gae = 0.0

    for t in reversed(range(len(rewards))):
        if t == len(rewards) - 1:
            next_value = 0.0
        else:
            next_value = values[t + 1]

        delta = rewards[t] + gamma * next_value * (1 - dones[t]) - values[t]
        last_gae = delta + gamma * lam * (1 - dones[t]) * last_gae
        advantages[t] = last_gae

    returns = advantages + values
    return advantages, returns


def ppo_update(
    policy: PolicyNetwork,
    value_fn: ValueNetwork,
    policy_optimizer,
    value_optimizer,
    obs, actions, old_log_probs, advantages, returns,
    clip_eps=0.2,
    epochs=10,
    batch_size=64
):
    """Clipped surrogate PPO update."""
    obs_t = torch.tensor(obs, dtype=torch.float32)
    act_t = torch.tensor(actions, dtype=torch.float32)
    old_lp_t = torch.tensor(old_log_probs, dtype=torch.float32)
    adv_t = torch.tensor(advantages, dtype=torch.float32)
    ret_t = torch.tensor(returns, dtype=torch.float32)

    # Normalize advantages
    adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

    dataset_size = len(obs)
    total_policy_loss = 0.0
    total_value_loss = 0.0
    num_updates = 0

    for _ in range(epochs):
        indices = np.random.permutation(dataset_size)

        for start in range(0, dataset_size, batch_size):
            end = start + batch_size
            idx = indices[start:end]

            b_obs = obs_t[idx]
            b_act = act_t[idx]
            b_old_lp = old_lp_t[idx]
            b_adv = adv_t[idx]
            b_ret = ret_t[idx]

            # Policy loss
            dist = policy(b_obs)
            new_log_prob = dist.log_prob(b_act).sum(dim=-1)
            ratio = (new_log_prob - b_old_lp).exp()
            clipped_ratio = ratio.clamp(1 - clip_eps, 1 + clip_eps)
            policy_loss = -torch.min(ratio * b_adv, clipped_ratio * b_adv).mean()

            policy_optimizer.zero_grad()
            policy_loss.backward()
            policy_optimizer.step()

            # Value loss
            value_pred = value_fn(b_obs)
            value_loss = (value_pred - b_ret).pow(2).mean()

            value_optimizer.zero_grad()
            value_loss.backward()
            value_optimizer.step()

            total_policy_loss += policy_loss.item()
            total_value_loss += value_loss.item()
            num_updates += 1

    return total_policy_loss / num_updates, total_value_loss / num_updates


if __name__ == "__main__":
    import gymnasium as gym

    env = gym.make("HalfCheetah-v4")
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]

    policy = PolicyNetwork(obs_dim, act_dim)
    value_fn = ValueNetwork(obs_dim)
    policy_opt = optim.Adam(policy.parameters(), lr=3e-4)
    value_opt = optim.Adam(value_fn.parameters(), lr=1e-3)

    buf = RolloutBuffer()
    obs, _ = env.reset(seed=42)

    # Collect one rollout of 2048 steps
    for step in range(2048):
        obs_t = torch.tensor(obs, dtype=torch.float32)
        with torch.no_grad():
            dist = policy(obs_t)
            action = dist.sample()
            log_prob = dist.log_prob(action).sum()
            value = value_fn(obs_t)

        next_obs, reward, terminated, truncated, _ = env.step(action.numpy())
        done = terminated or truncated
        buf.store(obs, action.numpy(), log_prob.item(), reward, value.item(), float(done))

        if done:
            obs, _ = env.reset()
        else:
            obs = next_obs

    # Run one PPO update
    obs_arr, act_arr, lp_arr, rew_arr, val_arr, done_arr = buf.get()
    advantages, returns = compute_gae(rew_arr, val_arr, done_arr)
    p_loss, v_loss = ppo_update(policy, value_fn, policy_opt, value_opt,
                                 obs_arr, act_arr, lp_arr, advantages, returns)

    print(f"Policy loss: {p_loss:.4f}")
    print(f"Value loss: {v_loss:.4f}")
    print("PPO agent working.")
    env.close()
