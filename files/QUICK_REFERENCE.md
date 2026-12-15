# Quick Reference Cheat Sheet

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────┐
│                    PREFERENCE-BASED RL SYSTEM               │
└─────────────────────────────────────────────────────────────┘

                    ┌──────────────────┐
                    │   ENVIRONMENT    │
                    │  (HalfCheetah)   │
                    └────────┬─────────┘
                             │
                    ┌────────▼─────────┐
                    │   Current Policy │
                    │      (PPO)       │
                    └────────┬─────────┘
                             │
              ┌──────────────┼──────────────┐
              │              │              │
    ┌─────────▼────────┐    │    ┌────────▼─────────┐
    │  Person A's Job  │    │    │  Person B's Job  │
    │ ================ │    │    │ ================ │
    │                  │    │    │                  │
    │ 1. Collect       │    │    │ 1. Use learned   │
    │    trajectory    │◄───┘    │    reward to     │
    │    segments      │         │    train PPO     │
    │                  │         │                  │
    │ 2. Generate      │         │ 2. Provide       │
    │    preference    │         │    policy for    │
    │    pairs         │         │    collection    │
    │                  │         │                  │
    │ 3. Train reward  │────────►│ 3. Evaluate on   │
    │    model         │         │    true reward   │
    │                  │         │                  │
    └──────────────────┘         └──────────────────┘
           │                              │
           │                              │
           └──────────┬───────────────────┘
                      │
              ┌───────▼────────┐
              │  ITERATE UNTIL │
              │  BUDGET USED   │
              └────────────────┘
```

## Quick Command Reference

### Setup (Do Once)
```bash
# Create environment
python3 -m venv pbrl_env
source pbrl_env/bin/activate
pip install gymnasium[mujoco] torch stable-baselines3[extra] matplotlib

# Test installation
python -c "import gymnasium; import torch; print('Ready!')"
```

### Every Time You Work
```bash
cd ~/pbrl_halfcheetah
source pbrl_env/bin/activate
```

### Testing Individual Components
```bash
python reward_net.py               # Test reward network
python preference_collector.py     # Test preference collection
python ppo_trainer.py             # Test PPO trainer
```

### Running Training
```bash
# Small test (1-2 hours)
python main_training.py

# Monitor progress
tail -f training_log.txt

# View with TensorBoard
tensorboard --logdir ./logs
```

### Check Results
```bash
ls results/final/                  # See saved models
python -c "import numpy as np; h=np.load('results/final/training_history.npy', allow_pickle=True).item(); print('Final reward:', h['true_episode_rewards'][-1])"
```

## File Structure
```
pbrl_halfcheetah/
├── config.py                    # ALL HYPERPARAMETERS HERE
├── reward_net.py                # Person A: Neural network for reward
├── preference_collector.py      # Person A: Collect preferences
├── ppo_trainer.py              # Person B: Train policy
├── main_training.py            # Integration: Main loop
├── pbrl_env/                   # Virtual environment (don't touch)
├── results/                    # Saved models and plots
│   ├── final/
│   └── training_results.png
├── logs/                       # TensorBoard logs
└── data/                       # Preference data
```

## Key Hyperparameters (config.py)

### For Quick Testing
```python
TOTAL_TIMESTEPS = 100_000        # Reduce from 1M
PREFERENCE_BUDGET = 500          # Reduce from 5000
REWARD_MODEL_TRAIN_FREQUENCY = 20_000  # Reduce from 50k
```

### For Full Experiment
```python
TOTAL_TIMESTEPS = 1_000_000      # Full training
PREFERENCE_BUDGET = 5000         # Full budget
REWARD_MODEL_TRAIN_FREQUENCY = 50_000  # Original
```

### If Things Are Too Slow
```python
PPO_N_STEPS = 1024              # Reduce from 2048
REWARD_MODEL_BATCH_SIZE = 32    # Reduce from 64
```

## Data Flow

1. **Initial Collection** → Random policy generates segments
2. **Oracle Labeling** → True reward decides which segment is better
3. **Reward Training** → Neural net learns to predict preferences
4. **PPO Training** → Policy optimizes learned reward
5. **New Collection** → Improved policy generates new segments
6. **Retrain Reward** → Update reward model with new data
7. **Repeat** → Go back to step 4

## Person A's Responsibilities

**Components:**
- `reward_net.py` - Neural network architecture
- `preference_collector.py` - Data collection

**Tasks:**
1. Collect trajectory segments (random initially, from policy later)
2. Generate preference pairs using oracle
3. Train reward model to predict preferences
4. Monitor reward model accuracy
5. Retrain when policy distribution shifts

**Key Metrics:**
- Reward model validation accuracy (target: >75%)
- Number of preferences collected
- Correlation with true reward

## Person B's Responsibilities

**Components:**
- `ppo_trainer.py` - PPO implementation with custom reward

**Tasks:**
1. Implement environment wrapper for learned rewards
2. Train PPO using Person A's reward model
3. Collect policy rollouts for Person A
4. Evaluate on TRUE reward (not learned)
5. Log training progress

**Key Metrics:**
- True episode reward (main success metric)
- Policy improvement over iterations
- Sample efficiency

## Common Issues and Quick Fixes

| Problem | Quick Fix |
|---------|-----------|
| Import errors | `source pbrl_env/bin/activate` |
| Low reward accuracy (<0.65) | Increase PREFERENCES_PER_UPDATE or SEGMENT_LENGTH |
| PPO not improving | Check reward accuracy first, ensure wrapper works |
| Out of memory | Reduce PPO_N_STEPS or BATCH_SIZE |
| Too slow | Use CUDA if available: `DEVICE = 'cuda'` |

## Expected Performance

From Christiano et al. (2017) on HalfCheetah:
- **Oracle PPO (true reward):** ~6000-8000 reward
- **PbRL (5000 preferences):** ~4000-6000 reward  
- **Your target:** 60-80% of oracle performance

## Integration Checkpoint (Week 5)

Test this before final experiments:
```bash
python test_integration.py
```

Should see:
✓ Preferences collected
✓ Reward model trains (accuracy printed)
✓ PPO runs with learned reward
✓ Evaluation returns reasonable numbers

## TensorBoard Metrics to Watch

```bash
tensorboard --logdir ./logs
```

Look at:
- `rollout/ep_rew_mean` - Policy performance
- `rollout/true_ep_reward` - Real task performance
- `train/loss` - PPO training loss
- `train/value_loss` - Value function loss

## Debugging Checklist

Before asking for help, check:
- [ ] Virtual environment activated?
- [ ] All packages installed? (`pip list`)
- [ ] Config values reasonable?
- [ ] Reward model accuracy > 0.65?
- [ ] Files in correct directory?
- [ ] Enough disk space for logs/results?

## Timeline Expectations

| Task | Time |
|------|------|
| Setup + testing | 1-2 hours |
| Small-scale run | 1-2 hours |
| Full training | 6-8 hours |
| Ablation studies | 4-6 hours |
| Analysis + plots | 2-3 hours |
| **Total** | **2-3 days** |

## What Good Results Look Like

✓ Reward model accuracy stabilizes around 0.75-0.85
✓ True episode reward increases over iterations
✓ Final performance is 60-80% of oracle PPO
✓ No crashes or NaN losses
✓ Plots show clear learning signal

## Report Checklist

For your final paper, include:
- [ ] Learning curves (true reward vs. iterations)
- [ ] Reward model accuracy over time
- [ ] Comparison with oracle PPO baseline
- [ ] Ablation: preference budget (1k, 2k, 5k)
- [ ] Ablation: segment length (25, 50, 100)
- [ ] Discussion of reward hacking (if any)
- [ ] Sample efficiency analysis
- [ ] Failed experiments (if any) and lessons learned

## Emergency Commands

```bash
# Kill stuck training
pkill -f main_training.py

# Check GPU usage
nvidia-smi

# Check CPU/memory
htop

# Clear everything and start fresh
rm -rf results/ logs/ data/ pbrl_env/
# Then redo setup from scratch
```

## Useful Python Snippets

### Load and Inspect Results
```python
import numpy as np
history = np.load('results/final/training_history.npy', allow_pickle=True).item()
print("Keys:", history.keys())
print("Final reward:", history['true_episode_rewards'][-1])
```

### Evaluate Saved Model
```python
from stable_baselines3 import PPO
import gymnasium as gym

model = PPO.load('results/final/ppo_model.zip')
env = gym.make('HalfCheetah-v4')

obs, _ = env.reset()
for _ in range(1000):
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, done, truncated, _ = env.step(action)
    if done or truncated:
        break
```

### Quick Performance Check
```python
from ppo_trainer import PPOTrainer
from config import Config

trainer = PPOTrainer('HalfCheetah-v4', config=Config)
trainer.load('results/final/ppo_model.zip')
mean, std = trainer.evaluate(n_episodes=10)
print(f"Performance: {mean:.2f} ± {std:.2f}")
```
