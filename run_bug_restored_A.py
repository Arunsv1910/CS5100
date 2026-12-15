"""Run condition A with the original oracle bug restored for seeds 42, 123, 456."""

import argparse
import json
import os
import statistics
import tempfile
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from pbrl.trainer import run_experiment


OUT_DIR = "results_bug_a"
SEEDS = [42, 123, 456]
SETTINGS = {
    "env_name": "HalfCheetah-v4",
    "total_iterations": 300,
    "rollout_steps": 2048,
    "seg_length": 25,
    "prefs_per_iter": 20,
    "fifo_capacity": 2000,
    "eval_interval": 10,
    "eval_episodes": 10,
    "device": "cpu",
    "squash_actions": False,
    "clip_actions": True,
}


def _to_jsonable(value):
    if isinstance(value, dict):
        return {str(key): _to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _atomic_json_dump(data, path):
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
            json.dump(data, output_file)
            output_file.flush()
            os.fsync(output_file.fileno())
        os.replace(temp_path, path)
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


def _is_complete(path):
    if not os.path.exists(path):
        return False
    try:
        with open(path, encoding="utf-8") as result_file:
            result = json.load(result_file)
    except (OSError, json.JSONDecodeError):
        return False
    return (
        result.get("_bug_restored_run", {}).get("reproduce_oracle_bug") is True
        and result.get("iteration")
        and result["iteration"][-1] == SETTINGS["total_iterations"]
    )


def run_one(seed):
    import torch

    torch.set_num_threads(1)
    tag = f"A_bug_seed{seed}"
    output_path = os.path.join(OUT_DIR, f"{tag}.json")
    if _is_complete(output_path):
        return tag, 0.0, "skipped (complete result exists)"

    artifact_dir = os.path.join(OUT_DIR, "artifacts")
    os.makedirs(artifact_dir, exist_ok=True)
    started = time.time()
    log = run_experiment(
        "A",
        seed,
        verbose=True,
        artifact_dir=artifact_dir,
        reproduce_oracle_bug=True,
        **SETTINGS,
    )
    log = _to_jsonable(log)
    log["_bug_restored_run"] = {
        "condition": "A",
        "seed": seed,
        "reproduce_oracle_bug": True,
        "settings": SETTINGS,
        "wall_minutes": round((time.time() - started) / 60, 1),
    }
    _atomic_json_dump(log, output_path)
    return tag, round((time.time() - started) / 60, 1), "complete"


def _print_summary():
    rows = []
    for seed in SEEDS:
        path = os.path.join(OUT_DIR, f"A_bug_seed{seed}.json")
        if not _is_complete(path):
            continue
        with open(path, encoding="utf-8") as input_file:
            log = json.load(input_file)
        iterations = log["iteration"]

        def late(key):
            values = [
                value
                for iteration, value in zip(iterations, log.get(key, []))
                if 240 <= iteration <= 300 and value is not None
            ]
            return statistics.mean(values) if values else None

        rows.append(
            (
                seed,
                late("eval_mean"),
                late("oracle_agreement"),
                late("reward_correlation"),
            )
        )

    print(f"\n{'seed':<8}{'late return':>13}{'agreement':>13}{'correlation':>13}")
    for seed, ret, agreement, correlation in rows:
        print(f"{seed:<8}{ret:>13.1f}{agreement:>12.1f}%{correlation:>13.2f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")

    os.makedirs(OUT_DIR, exist_ok=True)
    pending = [
        seed
        for seed in SEEDS
        if not _is_complete(os.path.join(OUT_DIR, f"A_bug_seed{seed}.json"))
    ]
    if not pending:
        print("All A-with-bug runs already have complete result files.")
        _print_summary()
        return

    workers = min(args.workers, len(pending))
    print(f"{len(pending)} A-with-bug runs, {workers} at a time: {pending}", flush=True)
    failures = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(run_one, seed): seed for seed in pending}
        for future in as_completed(futures):
            seed = futures[future]
            try:
                tag, minutes, status = future.result()
                print(f"{status}: {tag} ({minutes:.1f} min)", flush=True)
            except Exception:
                failures.append(seed)
                print(f"FAILED: A_bug_seed{seed}", flush=True)
                traceback.print_exc()

    if failures:
        raise SystemExit(f"A-with-bug runs failed for seeds: {failures}")
    _print_summary()


if __name__ == "__main__":
    main()
