"""Run additional B, A, O, N, F, or E seeds for the CS 5100 project."""

import argparse
import json
import os
import tempfile
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from pbrl.trainer import run_experiment


OUT_DIR = "results_extra"
DEFAULT_SEEDS = [7, 2024]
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


def _is_complete(path, expected_iterations):
    if not os.path.exists(path):
        return False
    try:
        with open(path, encoding="utf-8") as result_file:
            result = json.load(result_file)
    except (OSError, json.JSONDecodeError):
        return False
    return (
        result.get("total_iterations") == expected_iterations
        and result.get("iteration")
        and result["iteration"][-1] == expected_iterations
    )


def run_one(condition, seed, smoke):
    import torch

    torch.set_num_threads(1)
    tag = f"{condition}_seed{seed}" + ("_smoke" if smoke else "")
    output_path = os.path.join(OUT_DIR, f"{tag}.json")
    artifact_dir = os.path.join(OUT_DIR, "artifacts")
    os.makedirs(artifact_dir, exist_ok=True)

    settings = dict(SETTINGS)
    if smoke:
        settings.update(total_iterations=2, eval_interval=1, eval_episodes=1)

    started = time.time()
    log = run_experiment(
        condition,
        seed,
        verbose=not smoke,
        artifact_dir=artifact_dir,
        **settings,
    )
    log = _to_jsonable(log)
    log["_extra_seed_run"] = {
        "condition": condition,
        "seed": seed,
        "settings": settings,
        "wall_minutes": round((time.time() - started) / 60, 1),
    }
    _atomic_json_dump(log, output_path)
    return tag, round((time.time() - started) / 60, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--conds", nargs="+", default=["B", "A", "O"])
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if not args.conds or not args.seeds:
        parser.error("at least one condition and seed are required")

    os.makedirs(OUT_DIR, exist_ok=True)
    expected_iterations = 2 if args.smoke else SETTINGS["total_iterations"]
    jobs = []
    for raw_condition in args.conds:
        condition = raw_condition.upper()
        if condition not in {"B", "A", "O", "N", "F", "E"}:
            parser.error(f"unsupported condition: {raw_condition}")
        for seed in args.seeds:
            tag = f"{condition}_seed{seed}" + ("_smoke" if args.smoke else "")
            path = os.path.join(OUT_DIR, f"{tag}.json")
            if _is_complete(path, expected_iterations):
                print(f"skip {tag} (complete result exists)")
                continue
            jobs.append((condition, seed))

    if not jobs:
        print("All requested runs already have complete result files.")
        return

    workers = min(args.workers, len(jobs))
    print(f"{len(jobs)} runs, {workers} at a time: {jobs}", flush=True)
    failed = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(run_one, condition, seed, args.smoke): (condition, seed)
            for condition, seed in jobs
        }
        for future in as_completed(futures):
            condition, seed = futures[future]
            try:
                tag, minutes = future.result()
                print(f"DONE {tag} in {minutes} min", flush=True)
            except Exception:
                failed.append((condition, seed))
                print(f"FAILED {condition} seed {seed}", flush=True)
                traceback.print_exc()

    if failed:
        print("Failed runs:", failed)
        raise SystemExit(1)
    print("All requested runs finished.")


if __name__ == "__main__":
    main()
