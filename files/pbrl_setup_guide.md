# Preference-Based RL Project Setup Guide

## Step 1: Create Project Directory

```bash
mkdir ~/pbrl_project
cd ~/pbrl_project
```

## Step 2: Set Up Python Environment

```bash
# Create virtual environment
python3 -m venv pbrl_env

# Activate it
source pbrl_env/bin/activate

# Upgrade pip
pip install --upgrade pip
```

## Step 3: Install Core Dependencies

```bash
# Install gymnasium with MuJoCo
pip install gymnasium[mujoco]

# Install PyTorch (for neural networks)
pip install torch torchvision

# Install stable-baselines3 (for PPO implementation)
pip install stable-baselines3[extra]

# Install other utilities
pip install numpy matplotlib tensorboard pandas seaborn scipy
```

## Step 4: Verify Installation

Create a test file `test_env.py`:

```python
import gymnasium as gym
import numpy as np

# Test HalfCheetah environment
env = gym.make('HalfCheetah-v4')
print(f"Observation space: {env.observation_space}")
print(f"Action space: {env.action_space}")

# Run a few random steps
obs, info = env.reset()
print(f"Initial observation shape: {obs.shape}")

for i in range(10):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    print(f"Step {i}: reward = {reward:.2f}")

env.close()
print("\n✓ Environment setup successful!")
```

Run it:
```bash
python test_env.py
```

## Step 5: Create Project Structure

```bash
# Create directory structure
mkdir -p pbrl_project/{reward_model,policy,utils,data,results,logs}

# Create empty Python files
touch pbrl_project/__init__.py
touch pbrl_project/reward_model/{__init__.py,reward_net.py,preference_collector.py,trainer.py}
touch pbrl_project/policy/{__init__.py,ppo_trainer.py,rollout.py}
touch pbrl_project/utils/{__init__.py,helpers.py,visualization.py}
touch pbrl_project/main.py
touch pbrl_project/config.py
```

Your final structure should look like:
```
pbrl_project/
├── reward_model/
│   ├── __init__.py
│   ├── reward_net.py          # Neural network for reward
│   ├── preference_collector.py # Collect trajectory clips
│   └── trainer.py             # Train reward model
├── policy/
│   ├── __init__.py
│   ├── ppo_trainer.py         # PPO implementation
│   └── rollout.py             # Collect trajectories
├── utils/
│   ├── __init__.py
│   ├── helpers.py             # Utility functions
│   └── visualization.py       # Plotting results
├── data/                      # Store preferences
├── results/                   # Save models/plots
├── logs/                      # TensorBoard logs
├── config.py                  # Hyperparameters
└── main.py                    # Main training loop
```

## Step 6: Test MuJoCo Rendering (Optional)

```python
# test_rendering.py
import gymnasium as gym

env = gym.make('HalfCheetah-v4', render_mode='human')
obs, info = env.reset()

for _ in range(1000):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        obs, info = env.reset()

env.close()
```

## Common Issues & Solutions

### Issue 1: MuJoCo not found
```bash
# Make sure you have mujoco dependencies
sudo apt-get install -y libosmesa6-dev libgl1-mesa-glx libglfw3
```

### Issue 2: GPU not detected (if using CUDA)
```bash
# Check PyTorch CUDA
python -c "import torch; print(torch.cuda.is_available())"
```

### Issue 3: Import errors
```bash
# Make sure you're in the virtual environment
which python  # Should point to pbrl_env/bin/python
```

## Next Steps

After setup is complete:
1. Implement behavioral cloning baseline (collect expert demonstrations)
2. Build reward model components
3. Implement PPO with custom reward
4. Integrate everything
