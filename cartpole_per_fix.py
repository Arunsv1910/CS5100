"""CartPole-v1 sanity check for the PbRL proposal fixes."""

import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from pbrl.trainer import run_experiment


ITERS = int(sys.argv[1]) if len(sys.argv) > 1 else 150
CONDS = ["O", "B", "N", "F", "E", "A"]
SEEDS = [42, 123, 456]
OUT = Path(f"cartpole_per_fix_{ITERS}iter.json")
ARTIFACT_DIR = "cartpole_artifacts"


def job(args):
    cond, seed = args
    log = run_experiment(
        cond,
        seed=seed,
        env_name="CartPole-v1",
        total_iterations=ITERS,
        rollout_steps=1024,
        seg_length=10,
        prefs_per_iter=10,
        fifo_capacity=500,
        eval_interval=10,
        eval_episodes=10,
        verbose=False,
        artifact_dir=ARTIFACT_DIR,
    )
    return cond, str(seed), log


def last20(values):
    count = max(1, int(len(values) * 0.2))
    return float(np.mean(values[-count:]))


def save_checkpoint(results):
    temporary_path = OUT.with_suffix(OUT.suffix + ".tmp")
    with temporary_path.open("w") as result_file:
        json.dump(results, result_file, indent=2)
    os.replace(temporary_path, OUT)


if __name__ == "__main__":
    results = json.loads(OUT.read_text()) if OUT.exists() else {}
    jobs = []
    for condition in CONDS:
        results.setdefault(condition, {})
        for seed in SEEDS:
            existing = results[condition].get(str(seed), {})
            if existing.get("total_iterations") == ITERS:
                print(f"Skipping completed {condition} seed {seed}", flush=True)
            else:
                jobs.append((condition, seed))

    print(f"Running {len(jobs)} CartPole jobs ({ITERS} iterations each).", flush=True)
    with Pool(3) as pool:
        for condition, seed, log in pool.imap_unordered(job, jobs):
            results[condition][seed] = log
            save_checkpoint(results)
            print(f"Completed {condition} seed {seed}; checkpointed to {OUT}.", flush=True)

    oracle_mean = np.mean(
        [last20(results["O"][str(seed)]["eval_mean"]) for seed in SEEDS]
    )
    if oracle_mean == 0:
        raise ValueError("Oracle PPO mean return is zero; cannot compute percentages.")

    print(f"\n{'Cond':<5}{'Seed 42':>9}{'Seed 123':>10}{'Seed 456':>10}{'Mean':>9}{'% of O':>9}")
    for condition in CONDS:
        values = [
            last20(results[condition][str(seed)]["eval_mean"])
            for seed in SEEDS
        ]
        print(
            f"{condition:<5}{values[0]:>9.1f}{values[1]:>10.1f}"
            f"{values[2]:>10.1f}{np.mean(values):>9.1f}"
            f"{100 * np.mean(values) / oracle_mean:>8.1f}%"
        )
    print(f"\n(last-20% mean return; CartPole max is 500)\nSaved {OUT}")
