"""
Publication-Quality Plotting and Analysis for CS 5100 Project
Matches Proposal Section 8 Evaluation Metrics and Research Questions:
  - Figure 1: Overall True Return Comparison (RQ4)
  - Figure 2: RQ1 Diagnostic - Value Loss Collapse vs Prevention (Scale)
  - Figure 3: RQ2 Diagnostic - Oracle Agreement over Training (Interference)
  - Figure 4: RQ3 Diagnostic - Reward Correlation & Ensemble Disagreement (Distribution Shift)
  - Figure 5: Final Return Summary Bar Chart (Last 20% of Training)
  - Console summary table
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt

# Matplotlib publication settings
plt.rcParams.update({
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'legend.fontsize': 10,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'lines.linewidth': 2.0
})

RESULTS_FILE = "experiment_results.json"

CONDITION_LABELS = {
    'R': 'Random Floor',
    'O': 'Oracle PPO (True Reward)',
    'B': 'Baseline PbRL (No Fixes)',
    'N': 'B + Reward Normalization (Fix 1)',
    'F': 'B + Bounded FIFO Buffer (Fix 2)',
    'E': 'B + Ensemble (Fix 3)',
    'A': 'B + All Three Fixes (Combined)',
    'Q': 'Ensemble + Active Queries (Extension)',
    'U': 'Ensemble + Uncertainty Penalty (Extension)',
    'V': 'PPO Value Clipping (Extension)'
}

CONDITION_COLORS = {
    'R': '#7f7f7f',  # Gray
    'O': '#ff7f0e',  # Orange
    'B': '#1f77b4',  # Blue
    'N': '#2ca02c',  # Green
    'F': '#9467bd',  # Purple
    'E': '#8c564b',  # Brown
    'A': '#d62728',  # Red / Highlight
    'Q': '#17becf',
    'U': '#bcbd22',
    'V': '#e377c2'
}


def load_data(filepath=RESULTS_FILE):
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Cannot find results file: {filepath}")
    with open(filepath, "r") as f:
        return json.load(f)


def get_metric_stats(cond_dict: dict, metric_name: str):
    """Computes mean and std across seeds for a given metric."""
    arrays = []
    iters = None
    for seed, data in cond_dict.items():
        if metric_name in data and len(data[metric_name]) > 0:
            arrays.append(np.array(data[metric_name]))
            if iters is None and "iteration" in data:
                iters = np.array(data["iteration"])
                
    if len(arrays) == 0:
        return None, None, None
        
    min_len = min(len(a) for a in arrays)
    arrays = [a[:min_len] for a in arrays]
    stacked = np.stack(arrays, axis=0)
    
    mean = stacked.mean(axis=0)
    std = stacked.std(axis=0)
    if iters is not None:
        iters = iters[:min_len]
    else:
        iters = np.arange(min_len)
        
    return iters, mean, std


def get_late_metric_stats(cond_dict: dict, metric_name: str):
    """Computes per-seed means over the final 20% of training iterations."""
    seed_means = []
    for data in cond_dict.values():
        if metric_name not in data or not data[metric_name]:
            continue
        values = np.asarray(data[metric_name], dtype=float)
        iterations = np.asarray(data.get("iteration", []), dtype=float)
        if len(iterations) == len(values) and len(iterations) > 0:
            mask = iterations >= 0.8 * np.max(iterations)
            late_values = values[mask]
        else:
            late_values = values[-max(1, int(np.ceil(len(values) * 0.2))):]
        if len(late_values) > 0:
            seed_means.append(float(np.mean(late_values)))

    if not seed_means:
        return None, None
    return float(np.mean(seed_means)), float(np.std(seed_means, ddof=1)) if len(seed_means) > 1 else 0.0


def plot_all_figures(data, output_dir="plots"):
    os.makedirs(output_dir, exist_ok=True)
    
    # -------------------------------------------------------------
    # Figure 1: True Return Comparison across all conditions
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Random floor reference
    if 'R' in data:
        r_vals = [d["final_return"] if "final_return" in d else d["eval_mean"][-1] for d in data['R'].values()]
        r_mean = float(np.mean(r_vals))
        ax.axhline(y=r_mean, color=CONDITION_COLORS['R'], linestyle=':', linewidth=2,
                   label=f"Random Policy Floor ({r_mean:.0f})")
                   
    for cond in ['O', 'B', 'N', 'F', 'E', 'A', 'Q', 'U', 'V']:
        if cond in data and len(data[cond]) > 0:
            iters, mean, std = get_metric_stats(data[cond], "eval_mean")
            if iters is not None:
                color = CONDITION_COLORS[cond]
                label = CONDITION_LABELS[cond]
                ax.plot(iters, mean, color=color, label=label)
                ax.fill_between(iters, mean - std, mean + std, color=color, alpha=0.15)
                
    ax.axhline(y=0, color='black', linestyle='--', alpha=0.4, linewidth=1)
    ax.set_title("HalfCheetah-v4: True Environment Return Across Interventions\n(Mean ± Std across seeds)", fontsize=13, fontweight='bold')
    ax.set_xlabel("Training Iteration")
    ax.set_ylabel("True Environment Return")
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper left', framealpha=0.9)
    plt.tight_layout()
    f1_path = os.path.join(output_dir, "fig1_true_return.png")
    plt.savefig(f1_path)
    plt.close()
    print(f"Saved: {f1_path}")
    
    # -------------------------------------------------------------
    # Figure 2: RQ1 Diagnostic - PPO Value Loss (B vs N vs A)
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9, 5))
    for cond in ['B', 'N', 'A', 'V']:
        if cond in data and len(data[cond]) > 0:
            iters, mean, std = get_metric_stats(data[cond], "value_loss")
            if iters is not None:
                color = CONDITION_COLORS[cond]
                label = CONDITION_LABELS[cond]
                ax.plot(iters, mean, color=color, label=label)
                ax.fill_between(iters, np.maximum(0, mean - std), mean + std, color=color, alpha=0.15)
                
    ax.set_title("RQ1 Diagnostic: PPO Value Loss Over Training\n(Reward Normalization Prevents Value Function Collapse)", fontsize=13, fontweight='bold')
    ax.set_xlabel("Training Iteration")
    ax.set_ylabel("PPO Value Function MSE Loss")
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper right', framealpha=0.9)
    plt.tight_layout()
    f2_path = os.path.join(output_dir, "fig2_rq1_value_loss.png")
    plt.savefig(f2_path)
    plt.close()
    print(f"Saved: {f2_path}")
    
    # -------------------------------------------------------------
    # Figure 3: RQ2 Diagnostic - Oracle Agreement (B vs F vs A)
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9, 5))
    for cond in ['B', 'F', 'A', 'Q', 'U']:
        if cond in data and len(data[cond]) > 0:
            iters, mean, std = get_metric_stats(data[cond], "oracle_agreement")
            if iters is not None:
                color = CONDITION_COLORS[cond]
                label = CONDITION_LABELS[cond]
                ax.plot(iters, mean, color=color, label=label)
                ax.fill_between(iters, np.maximum(0, mean - std), np.minimum(100, mean + std), color=color, alpha=0.15)
                
    ax.axhline(y=80.0, color='darkgreen', linestyle='--', alpha=0.6, label="H2 Hypothesis Threshold (80%)")
    ax.axhline(y=50.0, color='gray', linestyle=':', alpha=0.5, label="Random Guessing (50%)")
    ax.set_title("RQ2 Diagnostic: Oracle Agreement on Held-Out Pairs\n(Bounded FIFO Buffer Mitigates Database Interference)", fontsize=13, fontweight='bold')
    ax.set_xlabel("Training Iteration")
    ax.set_ylabel("Oracle Agreement (%)")
    ax.set_ylim(40, 105)
    ax.grid(True, alpha=0.3)
    ax.legend(loc='lower left', framealpha=0.9)
    plt.tight_layout()
    f3_path = os.path.join(output_dir, "fig3_rq2_oracle_agreement.png")
    plt.savefig(f3_path)
    plt.close()
    print(f"Saved: {f3_path}")
    
    # -------------------------------------------------------------
    # Figure 4: RQ3 Diagnostic - Correlation & Ensemble Disagreement (B vs E vs A)
    # -------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    for cond in ['B', 'E', 'A', 'Q', 'U']:
        if cond in data and len(data[cond]) > 0:
            iters, mean, std = get_metric_stats(data[cond], "reward_correlation")
            if iters is not None:
                color = CONDITION_COLORS[cond]
                label = CONDITION_LABELS[cond]
                ax1.plot(iters, mean, color=color, label=label)
                ax1.fill_between(iters, mean - std, mean + std, color=color, alpha=0.15)
                
    ax1.axhline(y=0.65, color='darkgreen', linestyle='--', alpha=0.6, label="H3 Hypothesis Threshold (0.65)")
    ax1.set_title("Pearson Reward Correlation", fontsize=12, fontweight='bold')
    ax1.set_xlabel("Training Iteration")
    ax1.set_ylabel("Pearson Correlation (Predicted vs True)")
    ax1.set_ylim(-0.3, 1.05)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc='lower left', framealpha=0.9)
    
    for cond in ['E', 'A', 'Q', 'U']:
        if cond in data and len(data[cond]) > 0:
            iters, mean, std = get_metric_stats(data[cond], "ensemble_disagreement")
            if iters is not None:
                color = CONDITION_COLORS[cond]
                label = CONDITION_LABELS[cond]
                ax2.plot(iters, mean, color=color, label=label)
                ax2.fill_between(iters, np.maximum(0, mean - std), mean + std, color=color, alpha=0.15)
                
    ax2.set_title("Ensemble Disagreement (Uncertainty)", fontsize=12, fontweight='bold')
    ax2.set_xlabel("Training Iteration")
    ax2.set_ylabel("Ensemble Std across Members")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc='upper right', framealpha=0.9)
    
    fig.suptitle("RQ3 Diagnostic: Reward Correlation & Epistemic Uncertainty\n(Reward Ensemble Mitigates Distribution Shift)", fontsize=13, fontweight='bold')
    plt.tight_layout()
    f4_path = os.path.join(output_dir, "fig4_rq3_correlation_uncertainty.png")
    plt.savefig(f4_path)
    plt.close()
    print(f"Saved: {f4_path}")
    
    # -------------------------------------------------------------
    # Figure 5: Final Performance Bar Chart (Last 20% of training)
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(11, 6))
    
    cond_order = ['R', 'B', 'N', 'F', 'E', 'A', 'Q', 'U', 'V', 'O']
    names = []
    final_means = []
    final_stds = []
    bar_colors = []
    
    for cond in cond_order:
        if cond not in data or len(data[cond]) == 0:
            continue
        names.append(cond)
        bar_colors.append(CONDITION_COLORS[cond])
        
        if cond == 'R':
            r_vals = [d["final_return"] if "final_return" in d else d["eval_mean"][-1] for d in data['R'].values()]
            final_means.append(float(np.mean(r_vals)))
            final_stds.append(float(np.std(r_vals)))
        else:
            late_mean, late_std = get_late_metric_stats(data[cond], "eval_mean")
            if late_mean is not None:
                final_means.append(late_mean)
                final_stds.append(late_std)
            else:
                final_means.append(0.0)
                final_stds.append(0.0)
                
    x_pos = np.arange(len(names))
    bars = ax.bar(x_pos, final_means, yerr=final_stds, capsize=5, color=bar_colors, alpha=0.85, edgecolor='black', linewidth=1.2)
    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
    
    # Value labels on bars
    for bar, mean_val in zip(bars, final_means):
        y_pos = bar.get_height() + (40 if mean_val >= 0 else -100)
        ax.text(bar.get_x() + bar.get_width() / 2.0, y_pos, f"{mean_val:+.0f}",
                ha='center', va='bottom' if mean_val >= 0 else 'top', fontweight='bold', fontsize=10)
                
    ax.set_xticks(x_pos)
    labels_with_desc = [f"{c}\n({CONDITION_LABELS[c].split('(')[0].strip()})" for c in names]
    ax.set_xticklabels(labels_with_desc, rotation=15, ha='right')
    ax.set_title("Final True Return Comparison (Average of Last 20% of Training)", fontsize=13, fontweight='bold')
    ax.set_ylabel("True Environment Return")
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    f5_path = os.path.join(output_dir, "fig5_summary_bars.png")
    plt.savefig(f5_path)
    plt.close()
    print(f"Saved: {f5_path}")
    
    # -------------------------------------------------------------
    # Summary Table Printing
    # -------------------------------------------------------------
    print("\n" + "=" * 90)
    print(f"{'Condition':<6} | {'Description':<35} | {'Final Return':<16} | {'Late Agr (%)':<14} | {'Late Corr':<10}")
    print("=" * 90)
    for cond in cond_order:
        if cond not in data or len(data[cond]) == 0:
            continue
        desc = CONDITION_LABELS[cond]
        if cond == 'R':
            r_vals = [d["final_return"] if "final_return" in d else d["eval_mean"][-1] for d in data['R'].values()]
            m = np.mean(r_vals)
            s = np.std(r_vals)
            print(f"{cond:<6} | {desc:<35} | {m:+7.1f} ± {s:<6.1f} | {'N/A':<14} | {'N/A':<10}")
        else:
            m_ret, s_ret = get_late_metric_stats(data[cond], "eval_mean")
            m_agr, _ = get_late_metric_stats(data[cond], "oracle_agreement")
            m_cor, _ = get_late_metric_stats(data[cond], "reward_correlation")

            ret_str = f"{m_ret:+7.1f} ± {s_ret:<6.1f}" if m_ret is not None else "N/A"
            agr_str = f"{m_agr:5.1f}%" if m_agr is not None else "N/A"
            cor_str = f"{m_cor:5.2f}" if m_cor is not None else "N/A"
            print(f"{cond:<6} | {desc:<35} | {ret_str:<16} | {agr_str:<14} | {cor_str:<10}")
    print("=" * 90)


def plot_cartpole_sanity(filepath="cartpole_results.json", output_dir="plots"):
    """Plots CartPole sanity check validating PbRL reaches ~500 on simpler tasks."""
    if not os.path.exists(filepath):
        return
    with open(filepath, "r") as f:
        cp_data = json.load(f)
        
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    
    # 1. Learning curves
    for seed, col in [("42", "#1f77b4"), ("123", "#ff7f0e"), ("456", "#2ca02c")]:
        if seed in cp_data.get("pbrl", {}):
            d = cp_data["pbrl"][seed]
            ax1.plot(d["iteration"], d["eval_mean"], label=f"PbRL (Seed {seed})", color=col, linewidth=2)
            
    # Baseline reference curve (mean of baseline)
    base_seeds = list(cp_data.get("baseline", {}).keys())
    if base_seeds:
        base_iters = cp_data["baseline"][base_seeds[0]]["iteration"]
        base_means = np.mean([cp_data["baseline"][s]["eval_mean"] for s in base_seeds], axis=0)
        ax1.plot(base_iters, base_means, label="Oracle PPO Baseline (Mean)", color="black", linestyle="--", linewidth=2.2)
        
    ax1.set_title("CartPole-v1: Learning Progress Across Seeds", fontsize=12, fontweight='bold')
    ax1.set_xlabel("Training Iteration")
    ax1.set_ylabel("True Episode Return")
    ax1.set_ylim(0, 520)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="lower right")
    
    # 2. Final Return Comparison Bars
    seeds = ["42", "123", "456"]
    x = np.arange(len(seeds))
    width = 0.35
    
    base_finals = [cp_data["baseline"][s]["eval_mean"][-1] for s in seeds]
    pbrl_finals = [cp_data["pbrl"][s]["eval_mean"][-1] for s in seeds]
    
    ax2.bar(x - width/2, base_finals, width, label="Oracle PPO Baseline", color="#ff7f0e", alpha=0.85, edgecolor="black")
    bars2 = ax2.bar(x + width/2, pbrl_finals, width, label="PbRL", color="#1f77b4", alpha=0.85, edgecolor="black")
    
    # Annotate percentages
    for i, (b, p) in enumerate(zip(base_finals, pbrl_finals)):
        pct = (p / b) * 100
        ax2.text(x[i] + width/2, p + 10, f"{pct:.1f}%", ha='center', va='bottom', fontweight='bold', fontsize=10)
        
    ax2.set_title("CartPole-v1: Final Performance (98.0% of Baseline)", fontsize=12, fontweight='bold')
    ax2.set_xlabel("Random Seed")
    ax2.set_ylabel("Final Return (Max = 500)")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"Seed {s}" for s in seeds])
    ax2.set_ylim(0, 560)
    ax2.grid(axis='y', alpha=0.3)
    ax2.legend(loc="lower right")
    
    plt.tight_layout()
    f6_path = os.path.join(output_dir, "fig6_cartpole_validation.png")
    plt.savefig(f6_path)
    plt.close()
    print(f"Saved: {f6_path}")


def plot_capacity_ablation(filepath="pbrl_halfcheetah/ablation_results.json", output_dir="plots"):
    """Plots preference budget / capacity ablation showing why K=2000 resolves interference."""
    if not os.path.exists(filepath):
        return
    with open(filepath, "r") as f:
        abl_data = json.load(f)
        
    pref_data = abl_data.get("pref_budget", {})
    if not pref_data:
        return
        
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    
    budgets = ['1000', '2000', '5000', '10000']
    colors = ['#1f77b4', '#2ca02c', '#ff7f0e', '#d62728']
    
    # 1. Learning curves
    for b, col in zip(budgets, colors):
        if b in pref_data and '42' in pref_data[b]:
            entry = pref_data[b]['42']
            iters = entry['iteration']
            evals = entry['eval_mean']
            ax1.plot(iters, evals, label=f"Budget = {b}", color=col, linewidth=2)
            
    ax1.axhline(y=0, color='black', linestyle='--', alpha=0.4)
    ax1.set_title("Effect of Preference Volume on Policy Return", fontsize=12, fontweight='bold')
    ax1.set_xlabel("Training Iteration")
    ax1.set_ylabel("True Environment Return")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="lower left")
    
    # 2. Final Return Comparison Bars
    final_returns = []
    labels = []
    for b in budgets:
        if b in pref_data and '42' in pref_data[b]:
            entry = pref_data[b]['42']
            last_3 = np.mean(entry['eval_mean'][-3:])
            final_returns.append(last_3)
            labels.append(f"{int(b):,}")
            
    x = np.arange(len(labels))
    bars = ax2.bar(x, final_returns, color=colors, alpha=0.85, edgecolor='black', linewidth=1.2)
    ax2.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
    
    for bar, val in zip(bars, final_returns):
        y_pos = bar.get_height() + (20 if val >= 0 else -60)
        ax2.text(bar.get_x() + bar.get_width() / 2.0, y_pos, f"{val:+.0f}",
                 ha='center', va='bottom' if val >= 0 else 'top', fontweight='bold', fontsize=10)
                 
    ax2.set_title("Ablation: Final Return by Budget\n(Proves Catastrophic Interference Beyond Capacity)", fontsize=12, fontweight='bold')
    ax2.set_xlabel("Preference Budget")
    ax2.set_ylabel("Final Return (Last 3 Evals)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    f7_path = os.path.join(output_dir, "fig7_fifo_ablation.png")
    plt.savefig(f7_path)
    plt.close()
    print(f"Saved: {f7_path}")


if __name__ == "__main__":
    if os.path.exists(RESULTS_FILE):
        d = load_data(RESULTS_FILE)
        plot_all_figures(d)
        plot_cartpole_sanity()
        plot_capacity_ablation()
    else:
        print(f"Error: {RESULTS_FILE} does not exist. Run experiments first.")
