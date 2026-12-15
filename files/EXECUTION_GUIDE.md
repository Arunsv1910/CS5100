# Complete Execution Guide for Preference-Based RL Project

## Overview
This guide will take you through every step of running the project, from setup to final results.

---

## Phase 1: Environment Setup (Do Once)

### Step 1.1: Install System Dependencies (Ubuntu/Linux)
```bash
# If you're on Ubuntu VM
sudo apt-get update
sudo apt-get install -y python3-pip python3-venv git
sudo apt-get install -y libosmesa6-dev libgl1-mesa-glx libglfw3

# For rendering (optional, if you want to visualize)
sudo apt-get install -y mesa-utils x11-apps
```

### Step 1.2: Create Project Directory
```bash
# Navigate to your workspace
cd ~
mkdir pbrl_halfcheetah
cd pbrl_halfcheetah

# Copy all the Python files here:
# - config.py
# - reward_net.py
# - preference_collector.py
# - ppo_trainer.py
# - main_training.py
```

### Step 1.3: Create Python Virtual Environment
```bash
# Create virtual environment
python3 -m venv pbrl_env

# Activate it (you'll need to do this every time you work on the project)
source pbrl_env/bin/activate

# Your prompt should now start with (pbrl_env)
```

### Step 1.4: Install Python Packages
```bash
# Upgrade pip first
pip install --upgrade pip

# Install core packages
pip install gymnasium[mujoco]
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install stable-baselines3[extra]
pip install numpy matplotlib pandas seaborn scipy tensorboard

# Verify installation
python -c "import gymnasium; import torch; import stable_baselines3; print('All packages installed!')"
```

### Step 1.5: Test Environment
```bash
# Run this to make sure HalfCheetah works
python -c "
import gymnasium as gym
env = gym.make('HalfCheetah-v4')
obs, info = env.reset()
print(f'✓ HalfCheetah works! State dim: {obs.shape[0]}')
env.close()
"
```

---

## Phase 2: Test Individual Components (Recommended)

Before running the full training, test each component separately to make sure everything works.

### Test 2.1: Test Reward Network
```bash
python reward_net.py
```
**Expected output:** Should print "✓ RewardNetwork test passed!" with no errors.

### Test 2.2: Test Preference Collector
```bash
python preference_collector.py
```
**Expected output:** Should collect 10 segments, generate 20 preferences, and print statistics.
**Time:** ~1-2 minutes

### Test 2.3: Test PPO Trainer
```bash
python ppo_trainer.py
```
**Expected output:** Should train for 1000 steps and print evaluation results.
**Time:** ~2-3 minutes

### Test 2.4: Quick Integration Test
Create a file `test_integration.py`:

```python
from config import Config
from reward_net import RewardModelTrainer
from preference_collector import PreferenceCollector
from ppo_trainer import PPOTrainer
import torch

print("Testing full integration...")

# Reduce config for quick test
Config.PREFERENCES_PER_UPDATE = 10
Config.REWARD_MODEL_EPOCHS = 3

# 1. Collect preferences
collector = PreferenceCollector('HalfCheetah-v4', segment_length=50)
segments = collector.collect_random_segments(20)
prefs = collector.generate_preference_pairs(10)
print(f"✓ Collected {len(prefs)} preferences")

# 2. Train reward model
trainer = RewardModelTrainer(17, 6, device='cpu')
for epoch in range(3):
    loss = trainer.train_epoch(prefs)
    print(f"Epoch {epoch+1}: loss = {loss:.4f}")
print("✓ Reward model trained")

# 3. Use reward in PPO
ppo = PPOTrainer('HalfCheetah-v4', reward_model=trainer.reward_net, config=Config, device='cpu')
ppo.train(total_timesteps=2000)
mean_r, std_r = ppo.evaluate(n_episodes=3)
print(f"✓ PPO evaluation: {mean_r:.2f} ± {std_r:.2f}")

print("\n✓✓✓ INTEGRATION TEST PASSED ✓✓✓")
```

Run it:
```bash
python test_integration.py
```
**Time:** ~5-10 minutes

---

## Phase 3: Run Small-Scale Experiment (First Real Run)

Before running the full 1M timesteps, test with a smaller experiment to make sure everything works end-to-end.

### Step 3.1: Modify Config for Quick Test
Edit `config.py` and temporarily change:
```python
TOTAL_TIMESTEPS = 100_000  # Instead of 1_000_000
REWARD_MODEL_TRAIN_FREQUENCY = 20_000  # Instead of 50_000
PREFERENCE_BUDGET = 500  # Instead of 5000
PPO_N_STEPS = 1024  # Instead of 2048
```

### Step 3.2: Run Training
```bash
# Make sure virtual environment is activated
source pbrl_env/bin/activate

# Run training
python main_training.py
```

**Expected behavior:**
- Will collect initial random segments (~2 minutes)
- Train initial reward model (~1 minute)
- Start iterative loop: train PPO → collect preferences → retrain reward model
- Should complete 5 iterations
- Will generate plots at the end

**Time:** ~30-60 minutes total

**What to watch for:**
- Reward model accuracy should be > 0.65
- True episode rewards should generally increase over iterations
- No crashes or errors

### Step 3.3: Check Results
After completion, you should have:
```
results/
├── final/
│   ├── reward_model.pt
│   ├── ppo_model.zip
│   ├── preferences.pkl
│   └── training_history.npy
└── training_results.png
```

Open `training_results.png` to see the learning curves.

---

## Phase 4: Run Full Experiment (Final Version)

Once the small-scale test works, restore the original config and run the full experiment.

### Step 4.1: Restore Full Config
Edit `config.py` back to original values:
```python
TOTAL_TIMESTEPS = 1_000_000
REWARD_MODEL_TRAIN_FREQUENCY = 50_000
PREFERENCE_BUDGET = 5000
PPO_N_STEPS = 2048
```

### Step 4.2: Clean Previous Results
```bash
# Optional: clear old results
rm -rf results/ logs/ data/
```

### Step 4.3: Run Full Training
```bash
# This will take several hours!
python main_training.py > training_log.txt 2>&1 &

# Check progress
tail -f training_log.txt
```

**Time:** 4-8 hours depending on your hardware

### Step 4.4: Monitor Training with TensorBoard (Optional)
In a separate terminal:
```bash
cd ~/pbrl_halfcheetah
source pbrl_env/bin/activate
tensorboard --logdir ./logs
```
Open browser to `http://localhost:6006`

---

## Phase 5: Analyze Results

### Step 5.1: View Final Results
```bash
# Check final performance
python -c "
import numpy as np
history = np.load('results/final/training_history.npy', allow_pickle=True).item()
print('Final true reward:', history['true_episode_rewards'][-1])
print('Final reward accuracy:', history['reward_model_accuracy'][-1])
"
```

### Step 5.2: Compare with Baseline
The script automatically runs PPO with true reward as a baseline. Compare:
- Your PbRL agent performance
- PPO with true reward (ceiling)
- Calculate percentage: `(your_agent / ceiling) * 100`

**Goal from proposal:** 60-80% of oracle performance

### Step 5.3: Generate Additional Plots
Create `analysis.py`:
```python
import numpy as np
import matplotlib.pyplot as plt

# Load data
history = np.load('results/final/training_history.npy', allow_pickle=True).item()

# Plot learning curve with more detail
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(history['timesteps'], history['true_episode_rewards'], 'b-', linewidth=2)
plt.xlabel('Environment Steps', fontsize=12)
plt.ylabel('True Episode Reward', fontsize=12)
plt.title('Learning Curve', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
iters = range(1, len(history['reward_model_accuracy']) + 1)
plt.plot(iters, history['reward_model_accuracy'], 'r-o', linewidth=2)
plt.xlabel('Training Iteration', fontsize=12)
plt.ylabel('Reward Model Accuracy', fontsize=12)
plt.title('Reward Model Performance', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('detailed_results.png', dpi=200)
print("Saved detailed_results.png")
```

---

## Phase 6: Experiments and Ablations (For Report)

### Experiment 1: Vary Preference Budget
Test: 1000, 2000, 5000 preferences. Does more help?

```bash
# Edit config.py: PREFERENCE_BUDGET = 1000
python main_training.py

# Edit config.py: PREFERENCE_BUDGET = 2000  
python main_training.py

# Edit config.py: PREFERENCE_BUDGET = 5000
python main_training.py
```

### Experiment 2: Vary Segment Length
Test: 25, 50, 100 timesteps. Longer = easier to compare?

```bash
# Edit config.py: SEGMENT_LENGTH = 25
python main_training.py

# Repeat for 50 and 100
```

### Experiment 3: Compare to Behavioral Cloning
(If time permits - not in the core code but can add)

---

## Troubleshooting

### Issue: "ModuleNotFoundError"
**Solution:** Make sure virtual environment is activated:
```bash
source pbrl_env/bin/activate
which python  # Should show pbrl_env/bin/python
```

### Issue: Reward model accuracy stuck below 0.65
**Solutions:**
1. Collect more initial preferences (increase PREFERENCES_PER_UPDATE)
2. Use longer segments (easier to distinguish)
3. Check if segments have meaningful reward differences

### Issue: PPO not improving
**Solutions:**
1. Check reward model accuracy first - must be > 0.65
2. Try lower learning rate (3e-5 instead of 3e-4)
3. Ensure reward model is actually being updated in the wrapper

### Issue: Out of memory
**Solutions:**
1. Reduce PPO_N_STEPS (try 1024 instead of 2048)
2. Reduce REWARD_MODEL_BATCH_SIZE
3. Use CPU instead of CUDA if GPU memory is limited

### Issue: Training too slow
**Solutions:**
1. Use GPU if available (change DEVICE = 'cuda')
2. Reduce TOTAL_TIMESTEPS for testing
3. Run on a more powerful machine

---

## Key Files and Their Purpose

```
config.py                  - All hyperparameters in one place
reward_net.py             - Neural network that learns reward from preferences
preference_collector.py    - Collects trajectory segments and generates preference pairs
ppo_trainer.py            - PPO that trains on learned reward
main_training.py          - Main script that ties everything together
```

## Expected Timeline

| Phase | Duration | What You're Doing |
|-------|----------|-------------------|
| Setup | 30 min | Installing packages, verifying environment |
| Component Tests | 30 min | Testing each file individually |
| Small-scale Test | 1-2 hours | Running 100k timesteps |
| Full Training | 6-8 hours | Running 1M timesteps |
| Analysis | 1-2 hours | Generating plots, writing report |
| Ablations | 2-4 hours | Testing different settings |

**Total: ~2-3 days of work** (most of it is waiting for training)

---

## Success Criteria (From Your Proposal)

✓ Reward model accuracy > 75% (you said 75% minimum)
✓ True reward reaches 60-80% of PPO baseline
✓ Learning curves show improvement over time
✓ System integrates properly (Person A + Person B)

---

## Next Steps After This Works

1. Write the final report (template in proposal)
2. Create ablation plots (preference budget, segment length)
3. Compare with Christiano et al. 2017 results
4. Document any issues you encountered
5. Add uncertainty-based query selection (if time permits)

---

## Need Help?

Common questions to ask:
- "My reward model accuracy is only X, what should I do?"
- "PPO isn't improving, how do I debug?"
- "How do I visualize the learned reward?"
- "What metrics should I report in my paper?"
