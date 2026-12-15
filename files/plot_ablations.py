"""
Plot Ablation Study Results
===========================
Generates publication-ready figures for:
1. Main comparison: PbRL vs PPO Baseline vs Random Baseline
2. Ablation: Preference Budget
3. Ablation: Segment Length
4. Ablation: Reward Model Update Frequency
"""

import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import os

# Set publication-quality defaults
plt.rcParams.update({
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'legend.fontsize': 10,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'figure.dpi': 150,
    'savefig.dpi': 200,
    'savefig.bbox': 'tight',
})


def load_results():
    """Load all experiment results."""
    results = {}
    
    # Load main experiment results
    if os.path.exists("full_experiment_results.json"):
        with open("full_experiment_results.json", "r") as f:
            results["main"] = json.load(f)
        print("Loaded: full_experiment_results.json")
    
    # Load ablation results
    if os.path.exists("ablation_results.json"):
        with open("ablation_results.json", "r") as f:
            results["ablation"] = json.load(f)
        print("Loaded: ablation_results.json")
    
    return results


def get_mean_std(data_dict, metric, seeds=None):
    """Extract mean and std across seeds for a metric."""
    if seeds is None:
        seeds = list(data_dict.keys())
    
    arrays = []
    iter_arrays = []
    for seed in seeds:
        if str(seed) in data_dict:
            arrays.append(np.array(data_dict[str(seed)][metric]))
            if "iteration" in data_dict[str(seed)]:
                iter_arrays.append(np.array(data_dict[str(seed)]["iteration"]))
    
    if not arrays:
        return None, None, None
    
    # Find minimum length across all arrays
    min_len = min(len(a) for a in arrays)
    if iter_arrays:
        min_len = min(min_len, min(len(a) for a in iter_arrays))
    
    arrays = [a[:min_len] for a in arrays]
    stacked = np.stack(arrays)
    
    # Get iterations
    if iter_arrays:
        iters = iter_arrays[0][:min_len]
    else:
        iters = np.arange(min_len)
    
    return iters, stacked.mean(axis=0), stacked.std(axis=0)


def smooth(data, window=5):
    """Moving average smoothing."""
    if len(data) < window:
        return data
    return np.convolve(data, np.ones(window)/window, mode='valid')


# ============================================================
# FIGURE 1: Main Comparison with Random Baseline
# ============================================================

def plot_main_comparison_with_random(results, output_path="fig_main_with_random.png"):
    """
    Plot PbRL vs PPO Baseline vs Random Baseline.
    This shows the full performance spectrum: floor (random) to ceiling (oracle PPO).
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    colors = {
        'baseline': '#FF7F0E',  # Orange
        'pbrl': '#1F77B4',      # Blue
        'random': '#7F7F7F',    # Gray
    }
    
    # Plot PPO Baseline (ceiling)
    if "main" in results and "baseline" in results["main"]:
        iters, mean, std = get_mean_std(results["main"]["baseline"], "eval_mean")
        if iters is not None:
            ax.plot(iters, mean, color=colors['baseline'], linewidth=2, 
                    label='PPO (true reward) — Ceiling')
            ax.fill_between(iters, mean - std, mean + std, 
                           color=colors['baseline'], alpha=0.2)
    
    # Plot PbRL
    if "main" in results and "pbrl" in results["main"]:
        iters, mean, std = get_mean_std(results["main"]["pbrl"], "eval_mean")
        if iters is not None:
            ax.plot(iters, mean, color=colors['pbrl'], linewidth=2, 
                    label='PbRL (learned reward)')
            ax.fill_between(iters, mean - std, mean + std, 
                           color=colors['pbrl'], alpha=0.2)
    
    # Plot Random Baseline (floor)
    if "ablation" in results and "random_baseline" in results["ablation"]:
        iters, mean, std = get_mean_std(results["ablation"]["random_baseline"], "eval_mean")
        if iters is not None:
            ax.plot(iters, mean, color=colors['random'], linewidth=2, 
                    linestyle='--', label='Random Policy — Floor')
            ax.fill_between(iters, mean - std, mean + std, 
                           color=colors['random'], alpha=0.2)
    
    ax.set_xlabel('Training Iteration')
    ax.set_ylabel('True Environment Return')
    ax.set_title('PbRL vs Baselines on HalfCheetah-v4\n(Mean ± Std over seeds)')
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path)
    print(f"Saved: {output_path}")
    plt.close()


# ============================================================
# FIGURE 2: Ablation - Preference Budget
# ============================================================

def plot_pref_budget_ablation(results, output_path="fig_ablation_pref_budget.png"):
    """
    Plot performance vs preference budget.
    Shows how much human feedback is needed.
    """
    if "ablation" not in results or "pref_budget" not in results["ablation"]:
        print("No preference budget ablation data found")
        return
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    budgets = sorted([int(b) for b in results["ablation"]["pref_budget"].keys()])
    colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(budgets)))
    
    # Left: Learning curves
    ax = axes[0]
    for budget, color in zip(budgets, colors):
        data = results["ablation"]["pref_budget"][str(budget)]
        iters, mean, std = get_mean_std(data, "eval_mean")
        if iters is not None:
            ax.plot(iters, mean, color=color, linewidth=2, label=f'{budget:,} prefs')
            ax.fill_between(iters, mean - std, mean + std, color=color, alpha=0.15)
    
    ax.set_xlabel('Training Iteration')
    ax.set_ylabel('True Environment Return')
    ax.set_title('Effect of Preference Budget on Learning')
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)
    
    # Right: Final performance vs budget
    ax = axes[1]
    final_means = []
    final_stds = []
    
    for budget in budgets:
        data = results["ablation"]["pref_budget"][str(budget)]
        _, mean, std = get_mean_std(data, "eval_mean")
        if mean is not None:
            # Take average of last 20% of training
            n_final = max(1, len(mean) // 5)
            final_means.append(np.mean(mean[-n_final:]))
            final_stds.append(np.mean(std[-n_final:]))
        else:
            final_means.append(0)
            final_stds.append(0)
    
    ax.bar(range(len(budgets)), final_means, yerr=final_stds, 
           color=colors, edgecolor='black', capsize=5)
    ax.set_xticks(range(len(budgets)))
    ax.set_xticklabels([f'{b:,}' for b in budgets])
    ax.set_xlabel('Preference Budget')
    ax.set_ylabel('Final Return (avg last 20%)')
    ax.set_title('Final Performance vs Preference Budget')
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(output_path)
    print(f"Saved: {output_path}")
    plt.close()


# ============================================================
# FIGURE 3: Ablation - Segment Length
# ============================================================

def plot_seg_length_ablation(results, output_path="fig_ablation_seg_length.png"):
    """
    Plot performance vs segment length.
    Shows trade-off between comparison difficulty and data efficiency.
    """
    if "ablation" not in results or "seg_length" not in results["ablation"]:
        print("No segment length ablation data found")
        return
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    seg_lengths = sorted([int(s) for s in results["ablation"]["seg_length"].keys()])
    colors = ['#E74C3C', '#3498DB', '#2ECC71']  # Red, Blue, Green
    
    # Left: Learning curves
    ax = axes[0]
    for seg_len, color in zip(seg_lengths, colors):
        data = results["ablation"]["seg_length"][str(seg_len)]
        iters, mean, std = get_mean_std(data, "eval_mean")
        if iters is not None:
            ax.plot(iters, mean, color=color, linewidth=2, label=f'Length = {seg_len}')
            ax.fill_between(iters, mean - std, mean + std, color=color, alpha=0.15)
    
    ax.set_xlabel('Training Iteration')
    ax.set_ylabel('True Environment Return')
    ax.set_title('Effect of Segment Length on Learning')
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)
    
    # Right: Oracle agreement comparison
    ax = axes[1]
    for seg_len, color in zip(seg_lengths, colors):
        data = results["ablation"]["seg_length"][str(seg_len)]
        iters, mean, std = get_mean_std(data, "oracle_agreement")
        if iters is not None:
            ax.plot(iters, mean, color=color, linewidth=2, label=f'Length = {seg_len}')
            ax.fill_between(iters, mean - std, mean + std, color=color, alpha=0.15)
    
    ax.set_xlabel('Training Iteration')
    ax.set_ylabel('Oracle Agreement (%)')
    ax.set_title('Reward Model Accuracy vs Segment Length')
    ax.set_ylim([40, 100])
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path)
    print(f"Saved: {output_path}")
    plt.close()


# ============================================================
# FIGURE 4: Ablation - RM Update Frequency
# ============================================================

def plot_rm_freq_ablation(results, output_path="fig_ablation_rm_freq.png"):
    """
    Plot performance vs reward model update frequency.
    Shows stability-responsiveness trade-off.
    """
    if "ablation" not in results or "rm_freq" not in results["ablation"]:
        print("No RM frequency ablation data found")
        return
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    freqs = sorted([int(f) for f in results["ablation"]["rm_freq"].keys()])
    colors = ['#9B59B6', '#E67E22', '#1ABC9C']  # Purple, Orange, Teal
    
    # Left: Learning curves
    ax = axes[0]
    for freq, color in zip(freqs, colors):
        data = results["ablation"]["rm_freq"][str(freq)]
        iters, mean, std = get_mean_std(data, "eval_mean")
        if iters is not None:
            label = 'Every iter' if freq == 1 else f'Every {freq} iters'
            ax.plot(iters, mean, color=color, linewidth=2, label=label)
            ax.fill_between(iters, mean - std, mean + std, color=color, alpha=0.15)
    
    ax.set_xlabel('Training Iteration')
    ax.set_ylabel('True Environment Return')
    ax.set_title('Effect of RM Update Frequency on Learning')
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)
    
    # Right: Reward model agreement
    ax = axes[1]
    for freq, color in zip(freqs, colors):
        data = results["ablation"]["rm_freq"][str(freq)]
        iters, mean, std = get_mean_std(data, "oracle_agreement")
        if iters is not None:
            label = 'Every iter' if freq == 1 else f'Every {freq} iters'
            ax.plot(iters, mean, color=color, linewidth=2, label=label)
            ax.fill_between(iters, mean - std, mean + std, color=color, alpha=0.15)
    
    ax.set_xlabel('Training Iteration')
    ax.set_ylabel('Oracle Agreement (%)')
    ax.set_title('Reward Model Accuracy vs Update Frequency')
    ax.set_ylim([40, 100])
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path)
    print(f"Saved: {output_path}")
    plt.close()


# ============================================================
# FIGURE 5: Summary Table / Bar Chart
# ============================================================

def plot_summary_comparison(results, output_path="fig_summary.png"):
    """
    Summary bar chart comparing all methods.
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    
    methods = []
    means = []
    stds = []
    colors_list = []
    
    # Random baseline
    if "ablation" in results and "random_baseline" in results["ablation"]:
        _, mean, std = get_mean_std(results["ablation"]["random_baseline"], "eval_mean")
        if mean is not None:
            n_final = max(1, len(mean) // 5)
            methods.append("Random\n(Floor)")
            means.append(np.mean(mean[-n_final:]))
            stds.append(np.mean(std[-n_final:]))
            colors_list.append('#7F7F7F')
    
    # PbRL with different budgets
    if "ablation" in results and "pref_budget" in results["ablation"]:
        for budget in sorted([int(b) for b in results["ablation"]["pref_budget"].keys()]):
            data = results["ablation"]["pref_budget"][str(budget)]
            _, mean, std = get_mean_std(data, "eval_mean")
            if mean is not None:
                n_final = max(1, len(mean) // 5)
                methods.append(f"PbRL\n{budget:,} prefs")
                means.append(np.mean(mean[-n_final:]))
                stds.append(np.mean(std[-n_final:]))
                colors_list.append('#1F77B4')
    
    # PPO Baseline
    if "main" in results and "baseline" in results["main"]:
        _, mean, std = get_mean_std(results["main"]["baseline"], "eval_mean")
        if mean is not None:
            n_final = max(1, len(mean) // 5)
            methods.append("PPO\n(Ceiling)")
            means.append(np.mean(mean[-n_final:]))
            stds.append(np.mean(std[-n_final:]))
            colors_list.append('#FF7F0E')
    
    if not methods:
        print("No data available for summary plot")
        return
    
    x = np.arange(len(methods))
    bars = ax.bar(x, means, yerr=stds, color=colors_list, edgecolor='black', 
                  capsize=5, alpha=0.8)
    
    ax.set_xticks(x)
    ax.set_xticklabels(methods)
    ax.set_ylabel('Final True Environment Return')
    ax.set_title('Summary: Final Performance Comparison\n(Average of last 20% of training)')
    ax.grid(True, alpha=0.3, axis='y')
    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    
    # Add value labels on bars
    for bar, mean_val in zip(bars, means):
        height = bar.get_height()
        ax.annotate(f'{mean_val:.0f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(output_path)
    print(f"Saved: {output_path}")
    plt.close()


# ============================================================
# MAIN
# ============================================================

def generate_all_plots():
    """Generate all ablation plots."""
    results = load_results()
    
    if not results:
        print("No results found! Run experiments first.")
        return
    
    print("\n" + "=" * 50)
    print("Generating Ablation Study Plots")
    print("=" * 50 + "\n")
    
    # Generate all figures
    plot_main_comparison_with_random(results)
    plot_pref_budget_ablation(results)
    plot_seg_length_ablation(results)
    plot_rm_freq_ablation(results)
    plot_summary_comparison(results)
    
    print("\n" + "=" * 50)
    print("All plots generated successfully!")
    print("=" * 50)


if __name__ == "__main__":
    generate_all_plots()
