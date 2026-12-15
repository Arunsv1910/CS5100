"""Run oracle-bug and unclipped-oracle-PPO ablations for the CS 5100 report."""

import json
import os
import sys
import tempfile
from multiprocessing import Pool

import numpy as np

from pbrl.trainer import run_experiment


ITERS = int(sys.argv[1]) if len(sys.argv) > 1 else 300
if ITERS < 1:
    raise SystemExit("iterations must be positive")

SEEDS = [42, 123, 456]
OUT = f"results_ablation_bug_unclippedO_{ITERS}iter.json"
CHECKPOINT = f"results_ablation_bug_unclippedO_{ITERS}iter.checkpoint.json"

JOBS = {
    "B_bug": dict(condition="B", reproduce_oracle_bug=True, clip_actions=True),
    "O_unclipped": dict(condition="O", reproduce_oracle_bug=False, clip_actions=False),
}
SETTINGS = {
    "iterations": ITERS,
    "seeds": SEEDS,
    "jobs": JOBS,
    "eval_interval": 10,
    "eval_episodes": 10,
    "squash_actions": False,
}


def job(args):
    name, seed = args
    cfg = JOBS[name]
    log = run_experiment(
        cfg["condition"],
        seed=seed,
        total_iterations=ITERS,
        eval_interval=10,
        eval_episodes=10,
        squash_actions=False,
        clip_actions=cfg["clip_actions"],
        reproduce_oracle_bug=cfg["reproduce_oracle_bug"],
        verbose=False,
        artifact_dir="artifacts_ablation_bug_unclippedO",
    )
    return name, str(seed), log


def late(values):
    k = max(1, int(round(len(values) * 0.2)))
    return float(np.mean(values[-7:])) if len(values) >= 31 else float(np.mean(values[-k:]))


def atomic_json_dump(data, path):
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=os.path.dirname(os.path.abspath(path)),
            prefix=f".{os.path.basename(path)}.",
            suffix=".tmp",
            delete=False,
        ) as output_file:
            temp_path = output_file.name
            json.dump(data, output_file, indent=2)
            output_file.flush()
            os.fsync(output_file.fileno())
        os.replace(temp_path, path)
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


def load_checkpoint():
    if not os.path.exists(CHECKPOINT):
        return {}

    with open(CHECKPOINT, encoding="utf-8") as checkpoint_file:
        checkpoint = json.load(checkpoint_file)
    if checkpoint.get("settings") != SETTINGS:
        raise ValueError(f"{CHECKPOINT} was created with different run settings")

    results = checkpoint.get("results")
    if not isinstance(results, dict):
        raise ValueError(f"{CHECKPOINT} has an invalid results section")
    for name, seed_results in results.items():
        if name not in JOBS or not isinstance(seed_results, dict):
            raise ValueError(f"{CHECKPOINT} contains an unknown condition")
        for seed, log in seed_results.items():
            if seed not in {str(value) for value in SEEDS}:
                raise ValueError(f"{CHECKPOINT} contains an unknown seed")
            iterations = log.get("iteration") if isinstance(log, dict) else None
            if not iterations or iterations[-1] != ITERS:
                raise ValueError(f"{CHECKPOINT} contains an incomplete run: {name}/{seed}")
    return results


if __name__ == "__main__":
    results = load_checkpoint()
    work = [
        (name, seed)
        for name in JOBS
        for seed in SEEDS
        if str(seed) not in results.get(name, {})
    ]
    if work:
        with Pool(min(3, len(work))) as pool:
            completed_runs = pool.imap_unordered(job, work)
            for name, seed, log in completed_runs:
                print(f"Completed {name} seed {seed}", flush=True)
                results.setdefault(name, {})[seed] = log
                atomic_json_dump({"settings": SETTINGS, "results": results}, CHECKPOINT)

    for name in JOBS:
        results.setdefault(name, {})

    atomic_json_dump(results, OUT)

    print(
        f"\n{'Run':<12}{'seed 42':>9}{'seed 123':>10}{'seed 456':>10}"
        f"{'mean':>9}{'sd':>8}   late corr / agreement"
    )
    for name in JOBS:
        returns = [late(results[name][str(seed)]["eval_mean"]) for seed in SEEDS]
        correlations = [
            late(results[name][str(seed)]["reward_correlation"]) for seed in SEEDS
        ]
        agreements = [
            late(results[name][str(seed)]["oracle_agreement"]) for seed in SEEDS
        ]
        print(
            f"{name:<12}{returns[0]:>9.1f}{returns[1]:>10.1f}"
            f"{returns[2]:>10.1f}{np.mean(returns):>9.1f}"
            f"{np.std(returns, ddof=1):>8.1f}"
            f"   {np.mean(correlations):.2f} / {np.mean(agreements):.1f}%"
        )
    window = "iterations 240-300" if ITERS >= 300 else "last 20% of evaluation checkpoints"
    print(
        f"\n(late = mean over {window}; sd = sample SD across seeds)"
        f"\nSaved {OUT}; checkpoints in {CHECKPOINT}"
    )
