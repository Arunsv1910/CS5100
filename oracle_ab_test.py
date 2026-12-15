"""Compare bounded and plain-Gaussian PPO policies on HalfCheetah."""

import argparse
import json
import multiprocessing as mp
import os

from pbrl.trainer import run_experiment


def _run_job(args):
    squash_actions, seed, iterations, artifact_root = args
    policy_name = "squashed" if squash_actions else "gaussian"
    return f"{policy_name}_{seed}", run_experiment(
        condition="O",
        seed=seed,
        total_iterations=iterations,
        eval_interval=10,
        eval_episodes=5,
        squash_actions=squash_actions,
        verbose=False,
        artifact_dir=os.path.join(artifact_root, policy_name),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456])
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--output", default="oracle_ab_results.json")
    parser.add_argument("--artifact-dir", default="oracle_ab_artifacts")
    args = parser.parse_args()
    if args.iterations < 1:
        parser.error("--iterations must be positive")
    if args.workers < 1:
        parser.error("--workers must be positive")

    jobs = [
        (squash_actions, seed, args.iterations, args.artifact_dir)
        for squash_actions in (True, False)
        for seed in args.seeds
    ]
    with mp.Pool(min(args.workers, len(jobs))) as pool:
        results = dict(pool.map(_run_job, jobs))

    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)

    for name, log in sorted(results.items()):
        curve = [round(value) for value in log["eval_mean"]]
        print(f"{name:14s} final={log['eval_mean'][-1]:+8.1f} curve={curve}")


if __name__ == "__main__":
    main()
