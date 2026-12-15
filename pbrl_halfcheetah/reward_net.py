"""
Reward Model: Neural network that learns to predict human preferences
This is Person A's main component
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class RewardNetwork(nn.Module):
    """
    Neural network that takes (state, action) pairs and outputs a scalar reward.
    
    Architecture:
    - Input: concatenated [state, action]
    - Hidden layers: 2 layers with ReLU activation
    - Output: single scalar reward value
    """
    
    def __init__(self, state_dim, action_dim, hidden_dim=256):
        """
        Args:
            state_dim: Dimension of state space (17 for HalfCheetah)
            action_dim: Dimension of action space (6 for HalfCheetah)
            hidden_dim: Size of hidden layers
        """
        super(RewardNetwork, self).__init__()
        
        input_dim = state_dim + action_dim
        
        # Network layers
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, 1)  # Output single reward value
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Xavier initialization for better training"""
        for layer in [self.fc1, self.fc2, self.fc3]:
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
    
    def forward(self, state, action):
        """
        Forward pass through the network.
        
        Args:
            state: Tensor of shape (batch_size, state_dim)
            action: Tensor of shape (batch_size, action_dim)
        
        Returns:
            reward: Tensor of shape (batch_size, 1)
        """
        # Concatenate state and action
        x = torch.cat([state, action], dim=-1)
        
        # Pass through network
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        reward = self.fc3(x)
        
        return reward
    
    def predict_trajectory_reward(self, states, actions):
        """
        Predict cumulative reward for a trajectory.
        
        Args:
            states: Tensor of shape (trajectory_length, state_dim)
            actions: Tensor of shape (trajectory_length, action_dim)
        
        Returns:
            cumulative_reward: Scalar value (sum of all timestep rewards)
        """
        # Get reward for each timestep
        rewards = self.forward(states, actions)
        
        # Sum over trajectory
        cumulative_reward = rewards.sum()
        
        return cumulative_reward


class RewardModelTrainer:
    """
    Trainer for the reward model using Bradley-Terry preference model.
    
    Given pairs of trajectory segments and labels indicating which is preferred,
    trains the reward network to predict these preferences.
    """
    
    def __init__(self, state_dim, action_dim, hidden_dim=256, lr=3e-4, device='cpu'):
        """
        Args:
            state_dim: Dimension of state space
            action_dim: Dimension of action space
            hidden_dim: Hidden layer size
            lr: Learning rate
            device: 'cuda' or 'cpu'
        """
        self.device = device
        
        # Create reward network
        self.reward_net = RewardNetwork(state_dim, action_dim, hidden_dim).to(device)
        
        # Optimizer
        self.optimizer = torch.optim.Adam(self.reward_net.parameters(), lr=lr)
        
        # Training history
        self.train_losses = []
        self.val_accuracies = []
    
    def compute_preference_loss(self, segments1, segments2, labels):
        """
        Compute Bradley-Terry preference loss.
        
        Args:
            segments1: List of (states, actions) for first trajectory segments
            segments2: List of (states, actions) for second trajectory segments
            labels: Tensor of shape (batch_size,) with values in {0, 1}
                   1 means segment1 is preferred, 0 means segment2 is preferred
        
        Returns:
            loss: Cross-entropy loss
        """
        batch_size = len(segments1)
        
        # Compute cumulative rewards for each segment
        rewards1 = []
        rewards2 = []
        
        for i in range(batch_size):
            states1, actions1 = segments1[i]
            states2, actions2 = segments2[i]
            
            # Get cumulative rewards
            r1 = self.reward_net.predict_trajectory_reward(states1, actions1)
            r2 = self.reward_net.predict_trajectory_reward(states2, actions2)
            
            rewards1.append(r1)
            rewards2.append(r2)
        
        # Stack into tensors
        rewards1 = torch.stack(rewards1)
        rewards2 = torch.stack(rewards2)
        
        # Bradley-Terry model: P(segment1 > segment2) = exp(r1) / (exp(r1) + exp(r2))
        # This is equivalent to sigmoid(r1 - r2)
        logits = rewards1 - rewards2  # Shape: (batch_size, 1)
        
        # Cross-entropy loss
        # If label=1, we want logits to be positive (segment1 preferred)
        # If label=0, we want logits to be negative (segment2 preferred)
        loss = F.binary_cross_entropy_with_logits(
            logits.squeeze(),
            labels.float(),
            reduction='mean'
        )
        
        return loss
    
    def compute_accuracy(self, segments1, segments2, labels):
        """
        Compute prediction accuracy on preference pairs.
        
        Returns:
            accuracy: Fraction of correctly predicted preferences
        """
        self.reward_net.eval()
        
        with torch.no_grad():
            batch_size = len(segments1)
            rewards1 = []
            rewards2 = []
            
            for i in range(batch_size):
                states1, actions1 = segments1[i]
                states2, actions2 = segments2[i]
                
                r1 = self.reward_net.predict_trajectory_reward(states1, actions1)
                r2 = self.reward_net.predict_trajectory_reward(states2, actions2)
                
                rewards1.append(r1)
                rewards2.append(r2)
            
            rewards1 = torch.stack(rewards1).squeeze()
            rewards2 = torch.stack(rewards2).squeeze()
            
            # Predict: segment1 is preferred if r1 > r2
            predictions = (rewards1 > rewards2).long()
            
            # Compare with labels
            correct = (predictions == labels).float().mean().item()
        
        self.reward_net.train()
        return correct
    
    def train_epoch(self, train_data):
        """
        Train for one epoch on preference data.
        
        Args:
            train_data: List of (segment1, segment2, label) tuples
        
        Returns:
            avg_loss: Average loss for the epoch
        """
        self.reward_net.train()
        
        # Shuffle data
        np.random.shuffle(train_data)
        
        total_loss = 0.0
        num_batches = 0
        
        for segment1, segment2, label in train_data:
            # Convert to tensors
            states1, actions1 = segment1
            states2, actions2 = segment2
            
            states1 = torch.FloatTensor(states1).to(self.device)
            actions1 = torch.FloatTensor(actions1).to(self.device)
            states2 = torch.FloatTensor(states2).to(self.device)
            actions2 = torch.FloatTensor(actions2).to(self.device)
            label = torch.LongTensor([label]).to(self.device)
            
            # Compute loss
            loss = self.compute_preference_loss(
                [(states1, actions1)],
                [(states2, actions2)],
                label
            )
            
            # Backpropagation
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
        
        avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
        return avg_loss
    
    def save(self, path):
        """Save reward model"""
        torch.save({
            'model_state_dict': self.reward_net.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'train_losses': self.train_losses,
            'val_accuracies': self.val_accuracies
        }, path)
        print(f"Reward model saved to {path}")
    
    def load(self, path):
        """Load reward model"""
        checkpoint = torch.load(path, map_location=self.device)
        self.reward_net.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.train_losses = checkpoint['train_losses']
        self.val_accuracies = checkpoint['val_accuracies']
        print(f"Reward model loaded from {path}")


if __name__ == "__main__":
    # Quick test of the reward network
    print("Testing RewardNetwork...")
    
    state_dim = 17  # HalfCheetah state dimension
    action_dim = 6  # HalfCheetah action dimension
    
    # Create network
    reward_net = RewardNetwork(state_dim, action_dim, hidden_dim=256)
    
    # Create dummy data
    states = torch.randn(10, state_dim)  # 10 timesteps
    actions = torch.randn(10, action_dim)
    
    # Forward pass
    rewards = reward_net(states, actions)
    print(f"Individual rewards shape: {rewards.shape}")
    
    # Trajectory reward
    traj_reward = reward_net.predict_trajectory_reward(states, actions)
    print(f"Trajectory cumulative reward: {traj_reward.item():.3f}")
    
    print("\n✓ RewardNetwork test passed!")
