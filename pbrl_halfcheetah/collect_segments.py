import gymnasium as gym
import numpy as np
from reward_model import Segment, SegmentBuffer

def collect_segments_from_env(
    env_name: str = "HalfCheetah-v4",
    num_segments: int = 100,
    seg_length: int = 25,
    seed: int = 42
) -> SegmentBuffer:
    """Roll out a random policy and chop trajectories into fixed-length segments."""

    env = gym.make(env_name)
    buf = SegmentBuffer()

    obs, _ = env.reset(seed=seed)
    obs_buffer = []
    act_buffer = []
    rew_buffer = []

    total_steps = num_segments * seg_length

    for step in range(total_steps):
        action = env.action_space.sample()  # random policy for now
        next_obs, reward, terminated, truncated, _ = env.step(action)

        obs_buffer.append(obs)
        act_buffer.append(action)
        rew_buffer.append(reward)

        # When we have enough for one segment, store it
        if len(obs_buffer) == seg_length:
            seg = Segment(
                observations=np.array(obs_buffer),
                actions=np.array(act_buffer),
                rewards=np.array(rew_buffer)
            )
            buf.add(seg)
            obs_buffer = []
            act_buffer = []
            rew_buffer = []

        if terminated or truncated:
            obs, _ = env.reset()
            # Discard partial segment on reset
            obs_buffer = []
            act_buffer = []
            rew_buffer = []
        else:
            obs = next_obs

    env.close()
    return buf


if __name__ == "__main__":
    buf = collect_segments_from_env(num_segments=100, seg_length=25)
    print(f"Collected {len(buf)} segments")
    print(f"Observation shape: {buf.segments[0].observations.shape}")
    print(f"Action shape: {buf.segments[0].actions.shape}")
    print(f"Reward shape: {buf.segments[0].rewards.shape}")
    print(f"Sample segment true reward sum: {buf.segments[0].rewards.sum():.2f}")
