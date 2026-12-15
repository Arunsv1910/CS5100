"""
CartPole-v1 Sanity Check Runner (Proposal Section 7 & 10)
Validates that PbRL and each intervention maintain CartPole near maximum return of 500.
"""

import json
import numpy as np
from pbrl.trainer import run_experiment

SEEDS = [42, 123, 456]
CONDITIONS = ['O', 'B', 'A']
RESULTS_FILE = "cartpole_sanity_results.json"


def main():
    results = {}
    print("=" * 70)
    print("RUNNING CARTPOLE-V1 SANITY CHECK (150 Iterations)")
    print("=" * 70)
    
    for cond in CONDITIONS:
        results[cond] = {}
        for seed in SEEDS:
            print(f"\nCondition {cond} | Seed {seed} on CartPole-v1")
            log = run_experiment(
                condition=cond,
                seed=seed,
                env_name="CartPole-v1",
                total_iterations=150,
                rollout_steps=1000,
                seg_length=10,
                prefs_per_iter=10,
                fifo_capacity=1000,
                eval_interval=10,
                eval_episodes=5,
                verbose=True
            )
            results[cond][str(seed)] = log
            with open(RESULTS_FILE, "w") as f:
                json.dump(results, f, indent=2)

    print("\n" + "=" * 70)
    print("CARTPOLE SANITY CHECK COMPLETE")
    print("=" * 70)
    for cond in CONDITIONS:
        final_scores = [np.mean(results[cond][str(s)]["eval_mean"][-3:]) for s in SEEDS]
        print(f"Condition {cond:2s}: Final Return = {np.mean(final_scores):.1f} ± {np.std(final_scores):.1f} / 500.0")


if __name__ == "__main__":
    main()
