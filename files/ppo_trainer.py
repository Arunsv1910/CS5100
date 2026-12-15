"""
PPO Trainer: Trains policy using learned reward function
This is Person B's main component
"""

import numpy as np
import torch
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.evaluation import evaluate_policy
import os


class LearnedRewardWrapper(gym.Wrapper):
    """
    Environment wrapper that replaces environment reward with learned reward.
    
    This is the key integration point between Person A and Person B's work.
    """
    
    def __init__(self, env, reward_model=None, device='cpu'):
        """
        Args:
            env: Base Gymnasium environment
            reward_model: Trained RewardNetwork (from reward_net.py)
            device: 'cuda' or 'cpu'
        """
        super().__init__(env)
        self.reward_model = reward_model
        self.device = device
        
        # Track true rewards for evaluation
        self.true_reward = 0.0
        self.true_episode_rewards = []
    
    def set_reward_model(self, reward_model):
        """Update the reward model (for iterative training)"""
        self.reward_model = reward_model
    
    def step(self, action):
        """Override step to use learned reward"""
        # Get true environment step
        obs, true_reward, terminated, truncated, info = self.env.step(action)
        
        # Track true reward for evaluation
        self.true_reward += true_reward
        
        # Use learned reward if available
        if self.reward_model is not None:
            # Convert to tensors
            state = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
            action_tensor = torch.FloatTensor(action).unsqueeze(0).to(self.device)
            
            # Get learned reward
            with torch.no_grad():
                self.reward_model.eval()
                learned_reward = self.reward_model(state, action_tensor).item()
            
            # Replace environment reward with learned reward
            reward = learned_reward
        else:
            # Fallback to true reward if no model yet
            reward = true_reward
        
        # Store true episode reward when done
        if terminated or truncated:
            self.true_episode_rewards.append(self.true_reward)
            self.true_reward = 0.0
            info['true_episode_reward'] = self.true_episode_rewards[-1]
        
        return obs, reward, terminated, truncated, info
    
    def reset(self, **kwargs):
        """Reset environment and tracking"""
        self.true_reward = 0.0
        return self.env.reset(**kwargs)


class TrueRewardLoggingCallback(BaseCallback):
    """
    Callback to log true rewards during training with learned rewards.
    
    This helps us track whether the agent is actually getting better at the task,
    even though it's optimizing the learned reward.
    """
    
    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.true_rewards = []
        self.learned_rewards = []
    
    def _on_step(self):
        """Called after each environment step"""
        # Check if episode ended
        for i, done in enumerate(self.locals['dones']):
            if done:
                # Get true reward from info
                info = self.locals['infos'][i]
                if 'true_episode_reward' in info:
                    true_reward = info['true_episode_reward']
                    self.true_rewards.append(true_reward)
                    
                    # Log to tensorboard
                    self.logger.record('rollout/true_ep_reward', true_reward)
        
        return True


class PPOTrainer:
    """
    Wrapper around stable-baselines3 PPO for easier integration with learned rewards.
    """
    
    def __init__(self, env_name, reward_model=None, config=None, device='cpu'):
        """
        Args:
            env_name: Gymnasium environment name
            reward_model: Trained reward network (optional)
            config: Config object with hyperparameters
            device: 'cuda' or 'cpu'
        """
        self.env_name = env_name
        self.device = device
        
        # Create environment with learned reward wrapper
        def make_env():
            env = gym.make(env_name)
            env = LearnedRewardWrapper(env, reward_model, device)
            return env
        
        self.env = DummyVecEnv([make_env])
        self.eval_env = gym.make(env_name)  # Separate env for evaluation
        
        # Create PPO agent
        self.model = PPO(
            'MlpPolicy',
            self.env,
            learning_rate=config.PPO_LEARNING_RATE if config else 3e-4,
            n_steps=config.PPO_N_STEPS if config else 2048,
            batch_size=config.PPO_BATCH_SIZE if config else 64,
            n_epochs=config.PPO_N_EPOCHS if config else 10,
            gamma=config.PPO_GAMMA if config else 0.99,
            gae_lambda=config.PPO_GAE_LAMBDA if config else 0.95,
            clip_range=config.PPO_CLIP_RANGE if config else 0.2,
            ent_coef=config.PPO_ENT_COEF if config else 0.0,
            vf_coef=config.PPO_VF_COEF if config else 0.5,
            verbose=1,
            device=device,
            tensorboard_log=config.LOG_DIR if config else './logs'
        )
        
        # Callback for logging true rewards
        self.callback = TrueRewardLoggingCallback()
    
    def update_reward_model(self, reward_model):
        """
        Update the reward model in the environment wrapper.
        Called during iterative training when reward model is retrained.
        """
        self.env.env_method('set_reward_model', reward_model)
        print("✓ Updated reward model in PPO environment")
    
    def train(self, total_timesteps, tb_log_name="ppo_pbrl"):
        """
        Train the PPO agent.
        
        Args:
            total_timesteps: Number of environment steps to train for
            tb_log_name: Name for tensorboard logs
        """
        print(f"\nTraining PPO for {total_timesteps} steps...")
        
        self.model.learn(
            total_timesteps=total_timesteps,
            callback=self.callback,
            tb_log_name=tb_log_name
        )
        
        print("✓ PPO training complete")
    
    def evaluate(self, n_episodes=10):
        """
        Evaluate the current policy using TRUE rewards.
        
        Returns:
            mean_reward: Average true reward over episodes
            std_reward: Standard deviation of true rewards
        """
        mean_reward, std_reward = evaluate_policy(
            self.model,
            self.eval_env,
            n_eval_episodes=n_episodes,
            deterministic=True
        )
        
        return mean_reward, std_reward
    
    def get_policy_function(self):
        """
        Return a function that maps observations to actions.
        Useful for collecting trajectory segments with current policy.
        """
        def policy_fn(obs):
            # Ensure obs is the right shape
            if len(obs.shape) == 1:
                obs = obs.reshape(1, -1)
            
            action, _ = self.model.predict(obs, deterministic=True)
            return action[0] if len(action.shape) > 1 else action
        
        return policy_fn
    
    def save(self, path):
        """Save PPO model"""
        self.model.save(path)
        print(f"PPO model saved to {path}")
    
    def load(self, path):
        """Load PPO model"""
        self.model = PPO.load(path, env=self.env, device=self.device)
        print(f"PPO model loaded from {path}")


def train_ppo_with_true_reward(env_name, total_timesteps, config, device='cpu'):
    """
    Train PPO baseline using TRUE reward from environment.
    This is our ceiling - the best we could do with perfect reward.
    
    Args:
        env_name: Gymnasium environment name
        total_timesteps: Training steps
        config: Config object
        device: 'cuda' or 'cpu'
    
    Returns:
        model: Trained PPO model
        mean_reward: Final evaluation reward
    """
    print("\n" + "=" * 60)
    print("TRAINING PPO BASELINE (TRUE REWARD)")
    print("=" * 60)
    
    # Create standard environment (no reward wrapper)
    env = DummyVecEnv([lambda: gym.make(env_name)])
    
    # Create PPO model
    model = PPO(
        'MlpPolicy',
        env,
        learning_rate=config.PPO_LEARNING_RATE,
        n_steps=config.PPO_N_STEPS,
        batch_size=config.PPO_BATCH_SIZE,
        n_epochs=config.PPO_N_EPOCHS,
        gamma=config.PPO_GAMMA,
        gae_lambda=config.PPO_GAE_LAMBDA,
        clip_range=config.PPO_CLIP_RANGE,
        verbose=1,
        device=device,
        tensorboard_log=config.LOG_DIR
    )
    
    # Train
    model.learn(total_timesteps=total_timesteps, tb_log_name="ppo_true_reward")
    
    # Evaluate
    eval_env = gym.make(env_name)
    mean_reward, std_reward = evaluate_policy(model, eval_env, n_eval_episodes=20)
    
    print(f"\n✓ PPO Baseline: {mean_reward:.2f} ± {std_reward:.2f}")
    
    # Save
    save_path = os.path.join(config.SAVE_DIR, 'ppo_baseline_true_reward.zip')
    model.save(save_path)
    
    return model, mean_reward


if __name__ == "__main__":
    # Test the PPO trainer
    print("Testing PPO Trainer...")
    
    from config import Config
    
    # Create trainer (no reward model initially)
    trainer = PPOTrainer('HalfCheetah-v4', reward_model=None, config=Config, device='cpu')
    
    # Train for a few steps to test
    print("\nRunning short training test...")
    trainer.train(total_timesteps=1000, tb_log_name="test_run")
    
    # Evaluate
    mean_reward, std_reward = trainer.evaluate(n_episodes=3)
    print(f"\nTest evaluation: {mean_reward:.2f} ± {std_reward:.2f}")
    
    print("\n✓ PPO Trainer test passed!")
