"""
Unified Experiment Runner for CS 5100 Project
Executes all 7 conditions across 3 seeds (42, 123, 456) on HalfCheetah-v4:
  - R: Random policy floor
  - O: True-reward PPO ceiling
  - B: Baseline PbRL (no fixes)
  - N: PbRL + Reward Normalization (Fix 1, targets RQ1)
  - F: PbRL + Bounded FIFO Buffer (Fix 2, targets RQ2)
  - E: PbRL + Reward-Model Ensemble (Fix 3, targets RQ3)
  - A: PbRL + All Three Fixes Combined (Fix 4, targets RQ4)
Optional extensions:
  - Q: Ensemble disagreement-based active preference queries
  - U: Conservative ensemble reward (mean minus uncertainty penalty)
  - V: PPO value-function clipping
"""

import os
import sys
import json
import time
import argparse
import multiprocessing as mp
from typing import Dict, Any, List

from pbrl.trainer import run_experiment


DEFAULT_SEEDS = [42, 123, 456]
DEFAULT_CONDITIONS = ['R', 'O', 'B', 'N', 'F', 'E', 'A']


def worker_run(args_tuple):
    (cond, seed, env_name, iters, rollout_steps, fifo_k, eval_int,
     eval_ep, active_query, uncertainty_beta, squash_actions, clip_actions,
     artifact_dir) = args_tuple
    print(f"\n{'='*70}\nSTARTING JOB: Condition {cond} | Seed {seed}\n{'='*70}", flush=True)
    log = run_experiment(
        condition=cond,
        seed=seed,
        env_name=env_name,
        total_iterations=iters,
        rollout_steps=rollout_steps,
        seg_length=25 if "HalfCheetah" in env_name else 10,
        prefs_per_iter=20 if "HalfCheetah" in env_name else 10,
        fifo_capacity=fifo_k,
        eval_interval=eval_int,
        eval_episodes=eval_ep,
        verbose=True,
        active_query=active_query,
        uncertainty_beta=uncertainty_beta,
        squash_actions=squash_actions,
        clip_actions=clip_actions,
        artifact_dir=artifact_dir
    )
    print(f"\n{'='*70}\nCOMPLETED JOB: Condition {cond} | Seed {seed}\n{'='*70}", flush=True)
    return cond, seed, log


def main():
    parser = argparse.ArgumentParser(description="PbRL Failure Modes & Mitigations Runner")
    parser.add_argument("--conditions", nargs="+", default=DEFAULT_CONDITIONS, help="Conditions to run")
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS, help="Random seeds")
    parser.add_argument("--iterations", type=int, default=300, help="Total training iterations")
    parser.add_argument("--rollout-steps", type=int, default=2048, help="Rollout steps per iteration")
    parser.add_argument("--env", type=str, default="HalfCheetah-v4", help="Environment name")
    parser.add_argument("--fifo-capacity", type=int, default=2000, help="FIFO buffer capacity")
    parser.add_argument("--eval-interval", type=int, default=10, help="Evaluation interval")
    parser.add_argument("--eval-episodes", type=int, default=10, help="Evaluation episodes")
    parser.add_argument("--num-workers", type=int, default=1, help="Parallel worker processes (default 1 for stability)")
    parser.add_argument("--active-query", action="store_true", help="Use ensemble disagreement to select preference pairs")
    parser.add_argument("--uncertainty-beta", type=float, default=None,
                        help="Subtract beta times ensemble disagreement from reward (default for U: 1.0)")
    parser.add_argument(
        "--squash-actions", action=argparse.BooleanOptionalAction, default=True,
        help="Use tanh-squashed Gaussian actions (default); --no-squash-actions uses a plain Gaussian"
    )
    parser.add_argument(
        "--clip-actions", action=argparse.BooleanOptionalAction, default=True,
        help="Clip continuous actions to environment bounds (default); --no-clip-actions disables clipping"
    )
    parser.add_argument(
        "--results-file", type=str, default=None,
        help="Checkpoint file for results (default depends on action squashing)"
    )
    parser.add_argument(
        "--artifact-dir", type=str, default=None,
        help="Directory for trained model weights (default depends on action squashing)"
    )
    args = parser.parse_args()
    default_results_file = (
        "experiment_results_squashed.json"
        if args.squash_actions else "experiment_results_gaussian.json"
    )
    results_file = args.results_file or default_results_file
    artifact_dir = args.artifact_dir or (
        "models_squashed" if args.squash_actions else "models_gaussian"
    )

    # Load existing results if present
    results: Dict[str, Dict[str, Any]] = {}
    if os.path.exists(results_file):
        try:
            with open(results_file, "r") as f:
                results = json.load(f)
            print(f"Loaded existing results from {results_file}", flush=True)
        except Exception as e:
            print(f"Warning: Could not load {RESULTS_FILE}: {e}", flush=True)
            results = {}

    for cond in args.conditions:
        if cond not in results:
            results[cond] = {}

    # Build job list for missing runs
    jobs = []
    for cond in args.conditions:
        for seed in args.seeds:
            # Condition R only needs 1 seed
            if cond == 'R' and str(seed) != str(args.seeds[0]) and len(results.get('R', {})) > 0:
                continue
            if str(seed) in results.get(cond, {}):
                print(f"Skipping already completed Condition {cond} Seed {seed}", flush=True)
                continue
            jobs.append((cond, seed, args.env, args.iterations, args.rollout_steps,
                         args.fifo_capacity, args.eval_interval, args.eval_episodes,
                         args.active_query, args.uncertainty_beta, args.squash_actions,
                         args.clip_actions, artifact_dir))

    print(f"\nTotal runs to execute: {len(jobs)}", flush=True)
    start_total = time.time()

    if args.num_workers > 1 and len(jobs) > 1:
        print(f"Executing with {args.num_workers} parallel workers...", flush=True)
        with mp.Pool(processes=args.num_workers) as pool:
            for cond, seed, log in pool.imap_unordered(worker_run, jobs):
                results[cond][str(seed)] = log
                with open(results_file, "w") as f:
                    json.dump(results, f, indent=2)
                print(f"Saved checkpoint to {results_file} after {cond} seed {seed}", flush=True)
    else:
        for job in jobs:
            cond, seed, log = worker_run(job)
            results[cond][str(seed)] = log
            with open(results_file, "w") as f:
                json.dump(results, f, indent=2)
            print(f"Saved checkpoint to {results_file} after {cond} seed {seed}", flush=True)

    total_time = (time.time() - start_total) / 60.0
    print(f"\n{'='*70}\nALL REQUESTED EXPERIMENTS COMPLETE in {total_time:.1f} minutes\n{'='*70}", flush=True)


if __name__ == "__main__":
    main()
