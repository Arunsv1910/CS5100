"""
Plotting script for improved PbRL experiment results.
"""

import json
import numpy as np
import matplotlib.pyplot as plt

def load_results(filepath="improved_experiment_results.json"):
    with open(filepath, "r") as f:
        return json.load(f)

def get_mean_std(results_dict, key):
    """Extract mean and std across seeds for a given metric."""
    arrays = []
    for seed, log in results_dict.items():
        arrays.append(np.array(log[key]))
    min_len = min(len(a) for a in arrays)
    arrays = [a[:min_len] for a in arrays]
    stacked = np.stack(arrays)
    return stacked.mean(axis=0), stacked.std(axis=0)

def get_iterations(results_dict):
    for seed, log in results_dict.items():
        return np.array(log["iteration"])

def plot_results(data, save_prefix="improved"):
    pbrl_iters = get_iterations(data["pbrl"])
    base_iters = get_iterations(data["baseline"])
    
    # ============================================================
    # FIGURE 1: Main comparison
    # ============================================================
    fig, ax = plt.subplots(figsize=(10, 6))
    
    pbrl_mean, pbrl_std = get_mean_std(data["pbrl"], "eval_mean")
    base_mean, base_std = get_mean_std(data["baseline"], "eval_mean")
    
    min_len = min(len(pbrl_mean), len(base_mean))
    pbrl_mean, pbrl_std = pbrl_mean[:min_len], pbrl_std[:min_len]
    base_mean, base_std = base_mean[:min_len], base_std[:min_len]
    x = pbrl_iters[:min_len]
    
    ax.plot(x, base_mean, color="tab:orange", linewidth=2, label="PPO (true reward)")
    ax.fill_between(x, base_mean - base_std, base_mean + base_std, color="tab:orange", alpha=0.2)
    
    ax.plot(x, pbrl_mean, color="tab:blue", linewidth=2, label="PbRL (learned reward)")
    ax.fill_between(x, pbrl_mean - pbrl_std, pbrl_mean + pbrl_std, color="tab:blue", alpha=0.2)
    
    ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    
    ax.set_title("Improved PbRL vs PPO Baseline on HalfCheetah-v4\n(Mean ± Std over 3 seeds)", fontsize=13)
    ax.set_xlabel("Training Iteration", fontsize=12)
    ax.set_ylabel("True Environment Return", fontsize=12)
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{save_prefix}_fig1_main_comparison.png", dpi=200)
    print(f"Saved {save_prefix}_fig1_main_comparison.png")
    plt.close()
    
    # ============================================================
    # FIGURE 2: Reward model diagnostics
    # ============================================================
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    fig.suptitle("Reward Model Diagnostics (Mean ± Std over 3 seeds)", fontsize=14)
    
    # RM Loss
    rm_mean, rm_std = get_mean_std(data["pbrl"], "reward_model_loss")
    rm_x = pbrl_iters[:len(rm_mean)]
    axes[0, 0].plot(rm_x, rm_mean, color="tab:orange", linewidth=2)
    axes[0, 0].fill_between(rm_x, rm_mean - rm_std, rm_mean + rm_std, color="tab:orange", alpha=0.2)
    axes[0, 0].set_title("Reward Model Loss (Bradley-Terry)")
    axes[0, 0].set_xlabel("Iteration")
    axes[0, 0].set_ylabel("Cross-Entropy Loss")
    axes[0, 0].grid(True, alpha=0.3)
    
    # Oracle agreement
    ag_mean, ag_std = get_mean_std(data["pbrl"], "oracle_agreement")
    ag_x = pbrl_iters[:len(ag_mean)]
    axes[0, 1].plot(ag_x, ag_mean, color="tab:green", linewidth=2)
    axes[0, 1].fill_between(ag_x, ag_mean - ag_std, ag_mean + ag_std, color="tab:green", alpha=0.2)
    axes[0, 1].axhline(y=75, color='red', linestyle='--', alpha=0.7, label='Target: 75%')
    axes[0, 1].set_title("Oracle Agreement")
    axes[0, 1].set_xlabel("Iteration")
    axes[0, 1].set_ylabel("Agreement (%)")
    axes[0, 1].set_ylim([40, 100])
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Reward correlation
    corr_mean, corr_std = get_mean_std(data["pbrl"], "reward_correlation")
    corr_x = pbrl_iters[:len(corr_mean)]
    axes[1, 0].plot(corr_x, corr_mean, color="tab:purple", linewidth=2)
    axes[1, 0].fill_between(corr_x, corr_mean - corr_std, corr_mean + corr_std, color="tab:purple", alpha=0.2)
    axes[1, 0].axhline(y=0.7, color='red', linestyle='--', alpha=0.7, label='Target: 0.7')
    axes[1, 0].set_title("Reward Correlation (Predicted vs True)")
    axes[1, 0].set_xlabel("Iteration")
    axes[1, 0].set_ylabel("Pearson r")
    axes[1, 0].set_ylim([-0.2, 1.0])
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Cumulative preferences
    pref_mean, pref_std = get_mean_std(data["pbrl"], "num_preferences")
    pref_x = pbrl_iters[:len(pref_mean)]
    axes[1, 1].plot(pref_x, pref_mean, color="tab:red", linewidth=2)
    axes[1, 1].fill_between(pref_x, pref_mean - pref_std, pref_mean + pref_std, color="tab:red", alpha=0.2)
    axes[1, 1].set_title("Cumulative Preference Labels")
    axes[1, 1].set_xlabel("Iteration")
    axes[1, 1].set_ylabel("Number of Preferences")
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f"{save_prefix}_fig2_reward_diagnostics.png", dpi=200)
    print(f"Saved {save_prefix}_fig2_reward_diagnostics.png")
    plt.close()
    
    # ============================================================
    # FIGURE 3: Training dynamics
    # ============================================================
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("PPO Training Dynamics", fontsize=14)
    
    pbrl_pl_mean, _ = get_mean_std(data["pbrl"], "policy_loss")
    base_pl_mean, _ = get_mean_std(data["baseline"], "policy_loss")
    min_pl = min(len(pbrl_pl_mean), len(base_pl_mean))
    pl_x = pbrl_iters[:min_pl]
    
    axes[0].plot(pl_x, base_pl_mean[:min_pl], color="tab:orange", linewidth=2, label="PPO Baseline")
    axes[0].plot(pl_x, pbrl_pl_mean[:min_pl], color="tab:blue", linewidth=2, label="PbRL")
    axes[0].set_title("Policy Loss")
    axes[0].set_xlabel("Iteration")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    pbrl_vl_mean, _ = get_mean_std(data["pbrl"], "value_loss")
    base_vl_mean, _ = get_mean_std(data["baseline"], "value_loss")
    min_vl = min(len(pbrl_vl_mean), len(base_vl_mean))
    vl_x = pbrl_iters[:min_vl]
    
    axes[1].plot(vl_x, base_vl_mean[:min_vl], color="tab:orange", linewidth=2, label="PPO Baseline")
    axes[1].plot(vl_x, pbrl_vl_mean[:min_vl], color="tab:blue", linewidth=2, label="PbRL")
    axes[1].set_title("Value Loss")
    axes[1].set_xlabel("Iteration")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f"{save_prefix}_fig3_ppo_dynamics.png", dpi=200)
    print(f"Saved {save_prefix}_fig3_ppo_dynamics.png")
    plt.close()
    
    # ============================================================
    # Print summary statistics
    # ============================================================
    print("\n" + "=" * 60)
    print("SUMMARY STATISTICS")
    print("=" * 60)
    
    print(f"\nFinal eval return (last logged point):")
    print(f"  PPO Baseline: {base_mean[-1]:.1f} ± {base_std[-1]:.1f}")
    print(f"  PbRL:         {pbrl_mean[-1]:.1f} ± {pbrl_std[-1]:.1f}")
    
    if base_mean[-1] > 0:
        ratio = pbrl_mean[-1] / base_mean[-1] * 100
        print(f"  PbRL achieves {ratio:.1f}% of baseline performance")
    
    print(f"\nReward model (final):")
    print(f"  Oracle agreement: {ag_mean[-1]:.1f} ± {ag_std[-1]:.1f}%")
    print(f"  Reward correlation: {corr_mean[-1]:.3f} ± {corr_std[-1]:.3f}")
    print(f"  Total preferences: {pref_mean[-1]:.0f}")


if __name__ == "__main__":
    import sys
    
    filepath = sys.argv[1] if len(sys.argv) > 1 else "improved_experiment_results.json"
    prefix = sys.argv[2] if len(sys.argv) > 2 else "improved"
    
    print(f"Loading results from {filepath}...")
    data = load_results(filepath)
    plot_results(data, save_prefix=prefix)
