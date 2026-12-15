"""
Main Training Script: Integrates reward model and PPO training
This is where Person A and Person B's work comes together
"""

import numpy as np
import torch
import os
import matplotlib.pyplot as plt
from datetime import datetime

# Import our components
from config import Config
from reward_net import RewardModelTrainer
from preference_collector import PreferenceCollector
from ppo_trainer import PPOTrainer, train_ppo_with_true_reward


class PBRLTrainer:
    """
    Main class that orchestrates the entire preference-based RL training.
    """
    
    def __init__(self, config):
        """
        Args:
            config: Config object with all hyperparameters
        """
        self.config = config
        
        # Set random seeds
        np.random.seed(config.RANDOM_SEED)
        torch.manual_seed(config.RANDOM_SEED)
        
        # Create directories
        os.makedirs(config.LOG_DIR, exist_ok=True)
        os.makedirs(config.SAVE_DIR, exist_ok=True)
        os.makedirs('./data', exist_ok=True)
        
        # Initialize components
        print("\n" + "=" * 60)
        print("INITIALIZING PREFERENCE-BASED RL SYSTEM")
        print("=" * 60)
        
        # Person A's component: Preference collector
        print("\n[Person A] Initializing preference collector...")
        self.preference_collector = PreferenceCollector(
            env_name=config.ENV_NAME,
            segment_length=config.SEGMENT_LENGTH
        )
        
        # Person A's component: Reward model
        print("[Person A] Initializing reward model...")
        self.reward_model_trainer = RewardModelTrainer(
            state_dim=17,  # HalfCheetah state dimension
            action_dim=6,  # HalfCheetah action dimension
            hidden_dim=config.REWARD_MODEL_HIDDEN_DIM,
            lr=config.REWARD_MODEL_LR,
            device=config.DEVICE
        )
        
        # Person B's component: PPO trainer
        print("[Person B] Initializing PPO trainer...")
        self.ppo_trainer = PPOTrainer(
            env_name=config.ENV_NAME,
            reward_model=None,  # Will be updated after first reward training
            config=config,
            device=config.DEVICE
        )
        
        # Training state
        self.current_timestep = 0
        self.num_preferences_collected = 0
        self.training_history = {
            'timesteps': [],
            'reward_model_accuracy': [],
            'true_episode_rewards': [],
            'learned_episode_rewards': []
        }
        
        print("\n✓ Initialization complete")
    
    def collect_initial_data(self):
        """
        Phase 1: Collect initial random trajectories and preferences.
        This gives us bootstrap data to train the first reward model.
        """
        print("\n" + "=" * 60)
        print("PHASE 1: COLLECTING INITIAL DATA")
        print("=" * 60)
        
        # Collect random segments
        print(f"\nCollecting {self.config.PREFERENCES_PER_UPDATE * 2} random segments...")
        segments = self.preference_collector.collect_random_segments(
            num_segments=self.config.PREFERENCES_PER_UPDATE * 2
        )
        
        # Generate initial preferences
        print(f"Generating {self.config.PREFERENCES_PER_UPDATE} preference pairs...")
        preferences = self.preference_collector.generate_preference_pairs(
            num_pairs=self.config.PREFERENCES_PER_UPDATE
        )
        
        self.num_preferences_collected = len(preferences)
        
        # Show statistics
        stats = self.preference_collector.get_statistics()
        print("\nInitial data statistics:")
        for key, value in stats.items():
            if isinstance(value, float):
                print(f"  {key}: {value:.3f}")
            else:
                print(f"  {key}: {value}")
        
        print("\n✓ Initial data collection complete")
        return preferences
    
    def train_reward_model(self, preferences, epochs=None):
        """
        Person A's task: Train reward model on preference data.
        
        Args:
            preferences: List of (segment1, segment2, label) tuples
            epochs: Number of training epochs (uses config if None)
        
        Returns:
            accuracy: Final validation accuracy
        """
        if epochs is None:
            epochs = self.config.REWARD_MODEL_EPOCHS
        
        print("\n" + "-" * 60)
        print("[Person A] TRAINING REWARD MODEL")
        print("-" * 60)
        
        # Split into train and validation
        split_idx = int(0.8 * len(preferences))
        train_prefs = preferences[:split_idx]
        val_prefs = preferences[split_idx:]
        
        print(f"Training set: {len(train_prefs)} preferences")
        print(f"Validation set: {len(val_prefs)} preferences")
        
        # Training loop
        best_val_acc = 0.0
        
        for epoch in range(epochs):
            # Train for one epoch
            train_loss = self.reward_model_trainer.train_epoch(train_prefs)
            
            # Validate
            val_acc = self.reward_model_trainer.compute_accuracy(
                [p[0] for p in val_prefs],
                [p[1] for p in val_prefs],
                torch.LongTensor([p[2] for p in val_prefs])
            )
            
            # Store history
            self.reward_model_trainer.train_losses.append(train_loss)
            self.reward_model_trainer.val_accuracies.append(val_acc)
            
            if val_acc > best_val_acc:
                best_val_acc = val_acc
            
            if (epoch + 1) % 5 == 0 or epoch == 0:
                print(f"Epoch {epoch+1}/{epochs} | Loss: {train_loss:.4f} | Val Acc: {val_acc:.3f}")
        
        print(f"\n✓ Reward model training complete (Best val acc: {best_val_acc:.3f})")
        
        return best_val_acc
    
    def train_ppo_iteration(self, num_timesteps):
        """
        Person B's task: Train PPO for a certain number of timesteps.
        
        Args:
            num_timesteps: Number of environment steps to train
        """
        print("\n" + "-" * 60)
        print("[Person B] TRAINING PPO")
        print("-" * 60)
        
        # Update PPO's reward model to the latest version
        self.ppo_trainer.update_reward_model(
            self.reward_model_trainer.reward_net
        )
        
        # Train PPO
        self.ppo_trainer.train(
            total_timesteps=num_timesteps,
            tb_log_name=f"pbrl_iter_{self.current_timestep}"
        )
        
        # Evaluate with true rewards
        mean_reward, std_reward = self.ppo_trainer.evaluate(
            n_episodes=self.config.EVAL_EPISODES
        )
        
        print(f"\n✓ PPO iteration complete")
        print(f"   True reward: {mean_reward:.2f} ± {std_reward:.2f}")
        
        return mean_reward, std_reward
    
    def collect_new_preferences(self):
        """
        Collect new trajectory segments using current policy and generate preferences.
        This happens between PPO training iterations.
        """
        print("\n" + "-" * 60)
        print("COLLECTING NEW PREFERENCES")
        print("-" * 60)
        
        # Get current policy
        policy_fn = self.ppo_trainer.get_policy_function()
        
        # Collect new segments
        print(f"Collecting {self.config.PREFERENCES_PER_UPDATE * 2} segments from current policy...")
        segments = self.preference_collector.collect_segments_from_policy(
            policy=policy_fn,
            num_segments=self.config.PREFERENCES_PER_UPDATE * 2
        )
        
        # Generate preferences
        print(f"Generating {self.config.PREFERENCES_PER_UPDATE} new preference pairs...")
        preferences = self.preference_collector.generate_preference_pairs(
            num_pairs=self.config.PREFERENCES_PER_UPDATE,
            segments=segments
        )
        
        self.num_preferences_collected += len(preferences)
        
        print(f"✓ Total preferences collected: {self.num_preferences_collected}")
        
        return preferences
    
    def run_training(self):
        """
        Main training loop: Iteratively collect preferences, train reward model, train PPO.
        
        This is the full algorithm from the proposal.
        """
        print("\n" + "=" * 60)
        print("STARTING MAIN TRAINING LOOP")
        print("=" * 60)
        
        # Phase 1: Initial data collection
        initial_prefs = self.collect_initial_data()
        
        # Phase 2: Train initial reward model
        initial_acc = self.train_reward_model(initial_prefs)
        
        if initial_acc < self.config.MIN_REWARD_ACCURACY:
            print(f"\n⚠ Warning: Initial reward model accuracy ({initial_acc:.3f}) is below threshold ({self.config.MIN_REWARD_ACCURACY})")
            print("Continuing anyway, but results may be poor...")
        
        # Phase 3: Iterative training loop
        num_iterations = self.config.TOTAL_TIMESTEPS // self.config.REWARD_MODEL_TRAIN_FREQUENCY
        
        for iteration in range(num_iterations):
            print("\n\n" + "=" * 60)
            print(f"ITERATION {iteration + 1}/{num_iterations}")
            print(f"Total timesteps so far: {self.current_timestep}")
            print(f"Total preferences: {self.num_preferences_collected}")
            print("=" * 60)
            
            # Train PPO for some steps
            mean_reward, std_reward = self.train_ppo_iteration(
                self.config.REWARD_MODEL_TRAIN_FREQUENCY
            )
            
            self.current_timestep += self.config.REWARD_MODEL_TRAIN_FREQUENCY
            
            # Store results
            self.training_history['timesteps'].append(self.current_timestep)
            self.training_history['true_episode_rewards'].append(mean_reward)
            
            # Check if we've used up preference budget
            if self.num_preferences_collected >= self.config.PREFERENCE_BUDGET:
                print(f"\n✓ Reached preference budget ({self.config.PREFERENCE_BUDGET})")
                break
            
            # Collect new preferences from improved policy
            new_prefs = self.collect_new_preferences()
            
            # Retrain reward model with all data
            all_prefs = self.preference_collector.get_all_preferences()
            reward_acc = self.train_reward_model(all_prefs)
            
            self.training_history['reward_model_accuracy'].append(reward_acc)
            
            # Save checkpoint
            if (iteration + 1) % 5 == 0:
                self.save_checkpoint(f"iter_{iteration + 1}")
        
        print("\n" + "=" * 60)
        print("TRAINING COMPLETE")
        print("=" * 60)
        
        # Final evaluation
        final_reward, final_std = self.ppo_trainer.evaluate(n_episodes=20)
        print(f"\nFinal evaluation (20 episodes):")
        print(f"  True reward: {final_reward:.2f} ± {final_std:.2f}")
        
        # Save final models
        self.save_checkpoint("final")
        
        # Plot results
        self.plot_results()
        
        return final_reward
    
    def save_checkpoint(self, name):
        """Save all models and data"""
        checkpoint_dir = os.path.join(self.config.SAVE_DIR, name)
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        # Save reward model
        self.reward_model_trainer.save(
            os.path.join(checkpoint_dir, 'reward_model.pt')
        )
        
        # Save PPO model
        self.ppo_trainer.save(
            os.path.join(checkpoint_dir, 'ppo_model.zip')
        )
        
        # Save preferences
        self.preference_collector.save_preferences(
            os.path.join(checkpoint_dir, 'preferences.pkl')
        )
        
        # Save training history
        np.save(
            os.path.join(checkpoint_dir, 'training_history.npy'),
            self.training_history
        )
        
        print(f"✓ Checkpoint saved to {checkpoint_dir}")
    
    def plot_results(self):
        """Generate training plots"""
        fig, axes = plt.subplots(2, 1, figsize=(10, 8))
        
        # Plot 1: True reward over time
        ax = axes[0]
        timesteps = self.training_history['timesteps']
        rewards = self.training_history['true_episode_rewards']
        ax.plot(timesteps, rewards, 'b-', linewidth=2, label='PbRL Agent')
        ax.set_xlabel('Environment Steps')
        ax.set_ylabel('True Episode Reward')
        ax.set_title('Learning Curve: True Reward')
        ax.grid(True, alpha=0.3)
        ax.legend()
        
        # Plot 2: Reward model accuracy
        ax = axes[1]
        iterations = range(1, len(self.training_history['reward_model_accuracy']) + 1)
        acc = self.training_history['reward_model_accuracy']
        ax.plot(iterations, acc, 'r-', linewidth=2, marker='o')
        ax.axhline(y=self.config.MIN_REWARD_ACCURACY, color='k', linestyle='--', 
                   label=f'Min Threshold ({self.config.MIN_REWARD_ACCURACY})')
        ax.set_xlabel('Training Iteration')
        ax.set_ylabel('Validation Accuracy')
        ax.set_title('Reward Model Accuracy')
        ax.grid(True, alpha=0.3)
        ax.legend()
        
        plt.tight_layout()
        
        # Save figure
        save_path = os.path.join(self.config.SAVE_DIR, 'training_results.png')
        plt.savefig(save_path, dpi=150)
        print(f"✓ Training plots saved to {save_path}")
        
        plt.show()


def run_baselines(config):
    """
    Run baseline experiments for comparison.
    """
    print("\n\n" + "=" * 60)
    print("RUNNING BASELINES")
    print("=" * 60)
    
    results = {}
    
    # Baseline 1: PPO with true reward (ceiling)
    print("\n[Baseline 1] PPO with true reward...")
    model, mean_reward = train_ppo_with_true_reward(
        env_name=config.ENV_NAME,
        total_timesteps=config.TOTAL_TIMESTEPS,
        config=config,
        device=config.DEVICE
    )
    results['ppo_true_reward'] = mean_reward
    
    # TODO: Could add behavioral cloning baseline here
    
    return results


def main():
    """
    Main entry point: Run full experiment.
    """
    # Print configuration
    Config.print_config()
    
    # Initialize trainer
    trainer = PBRLTrainer(Config)
    
    # Run training
    final_reward = trainer.run_training()
    
    # Run baselines for comparison
    baseline_results = run_baselines(Config)
    
    # Print final comparison
    print("\n\n" + "=" * 60)
    print("FINAL RESULTS")
    print("=" * 60)
    print(f"PbRL Agent: {final_reward:.2f}")
    print(f"PPO (true reward): {baseline_results['ppo_true_reward']:.2f}")
    print(f"Performance ratio: {(final_reward / baseline_results['ppo_true_reward']) * 100:.1f}%")
    print("=" * 60)


if __name__ == "__main__":
    main()
