import json
import numpy as np
import matplotlib.pyplot as plt

with open("training_log.json", "r") as f:
    pbrl_log = json.load(f)

with open("baseline_log.json", "r") as f:
    baseline_log = json.load(f)

def smooth(data, window=5):
    return np.convolve(data, np.ones(window)/window, mode='valid')

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Preference-Based RL vs PPO Baseline on HalfCheetah-v4", fontsize=14)

# --- Plot 1: Raw comparison ---
axes[0].plot(pbrl_log["iteration"], pbrl_log["true_reward"], alpha=0.3, color="tab:blue")
axes[0].plot(baseline_log["iteration"], baseline_log["true_reward"], alpha=0.3, color="tab:orange")

# Smoothed
w = 5
pbrl_smooth = smooth(pbrl_log["true_reward"], w)
base_smooth = smooth(baseline_log["true_reward"], w)
x_smooth = list(range(w-1, len(pbrl_log["iteration"])))

axes[0].plot(x_smooth, pbrl_smooth, color="tab:blue", linewidth=2, label="PbRL (learned reward)")
axes[0].plot(x_smooth, base_smooth, color="tab:orange", linewidth=2, label="PPO (true reward)")
axes[0].set_title("True Environment Return")
axes[0].set_xlabel("Iteration")
axes[0].set_ylabel("Cumulative Return")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# --- Plot 2: Performance ratio ---
pbrl_arr = np.array(pbrl_log["true_reward"])
base_arr = np.array(baseline_log["true_reward"])

# Avoid division by zero — use absolute values for ratio
ratio = pbrl_arr / np.where(np.abs(base_arr) < 1, 1, base_arr) * 100
ratio_smooth = smooth(ratio, w)

axes[1].plot(x_smooth, ratio_smooth, color="tab:green", linewidth=2)
axes[1].axhline(y=100, color="gray", linestyle="--", alpha=0.5, label="100% = matches baseline")
axes[1].set_title("PbRL as % of PPO Baseline Performance")
axes[1].set_xlabel("Iteration")
axes[1].set_ylabel("Performance Ratio (%)")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("comparison_plot.png", dpi=150)
print("Saved comparison_plot.png")

