"""Run paired B/A stress tests with noisy labels or a smaller label budget."""

import argparse
import json
import os
import tempfile
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np


OUT_DIR = "results_stress"
SEEDS = [42, 123, 456]
NOISE_RATE = 0.20
BUDGET_PAIRS = 5
BASE = {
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


def _install_label_noise(rate, seed):
    import pbrl.buffers as buffers

    counter = {"labels": 0, "flipped": 0, "ties": 0}
    rng = np.random.RandomState(seed + 10007)
    original_add = buffers.PreferenceDatabase.add

    def noisy_add(self, seg1, seg2, label, *args, **kwargs):
        counter["labels"] += 1
        first, second = float(label[0]), float(label[1])
        if first == second:
            counter["ties"] += 1
        elif rng.rand() < rate:
            label = (second, first)
            counter["flipped"] += 1
        return original_add(self, seg1, seg2, label, *args, **kwargs)

    buffers.PreferenceDatabase.add = noisy_add
    return counter


def run_one(regime, condition, seed, smoke):
    import torch

    torch.set_num_threads(1)
    settings = dict(BASE)
    counter = None
    if regime == "noise":
        counter = _install_label_noise(NOISE_RATE, seed)
    elif regime == "budget":
        settings["prefs_per_iter"] = BUDGET_PAIRS
    if smoke:
        settings.update(total_iterations=2, eval_interval=1, eval_episodes=1)

    from pbrl.trainer import run_experiment

    tag = f"{regime}_{condition}_seed{seed}" + ("_smoke" if smoke else "")
    output_path = os.path.join(OUT_DIR, f"{tag}.json")
    artifact_dir = os.path.join(OUT_DIR, "artifacts", tag)
    os.makedirs(artifact_dir, exist_ok=True)

    started = time.time()
    log = _to_jsonable(
        run_experiment(
            condition,
            seed,
            verbose=not smoke,
            artifact_dir=artifact_dir,
            **settings,
        )
    )
    log["_stress_test"] = {
        "regime": regime,
        "condition": condition,
        "seed": seed,
        "noise_rate": NOISE_RATE if regime == "noise" else 0.0,
        "prefs_per_iter": settings["prefs_per_iter"],
        "label_counter": counter,
        "settings": settings,
        "wall_minutes": round((time.time() - started) / 60, 1),
    }
    _atomic_json_dump(log, output_path)

    note = ""
    if counter and counter["labels"]:
        strict_labels = counter["labels"] - counter["ties"]
        percentage = 100 * counter["flipped"] / max(strict_labels, 1)
        note = (
            f" | flipped {counter['flipped']}/{strict_labels} strict labels "
            f"({percentage:.1f}%)"
        )
    return tag, round((time.time() - started) / 60, 1), note


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regime", choices=["noise", "budget"], required=True)
    parser.add_argument("--conds", nargs="+", default=["B", "A"])
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if not args.conds or not args.seeds:
        parser.error("at least one condition and seed are required")

    conditions = [value.upper() for value in args.conds]
    unsupported = sorted(set(conditions) - {"B", "A", "E"})
    if unsupported:
        parser.error(f"unsupported conditions: {unsupported}")

    os.makedirs(OUT_DIR, exist_ok=True)
    expected_iterations = 2 if args.smoke else BASE["total_iterations"]
    jobs = []
    for condition in conditions:
        for seed in args.seeds:
            tag = f"{args.regime}_{condition}_seed{seed}" + (
                "_smoke" if args.smoke else ""
            )
            path = os.path.join(OUT_DIR, f"{tag}.json")
            if _is_complete(path, expected_iterations):
                print(f"skip {tag} (complete result exists)")
                continue
            jobs.append((condition, seed))

    if not jobs:
        print("All requested stress-test runs already have complete result files.")
        return

    workers = min(args.workers, len(jobs))
    print(
        f"Regime {args.regime}: {len(jobs)} runs, {workers} at a time: {jobs}",
        flush=True,
    )
    failures = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(run_one, args.regime, condition, seed, args.smoke): (
                condition,
                seed,
            )
            for condition, seed in jobs
        }
        for future in as_completed(futures):
            condition, seed = futures[future]
            try:
                tag, minutes, note = future.result()
                print(f"DONE {tag} in {minutes} min{note}", flush=True)
            except Exception:
                failures.append((condition, seed))
                print(f"FAILED {condition} seed {seed}", flush=True)
                traceback.print_exc()

    if failures:
        print("Failed runs:", failures)
        raise SystemExit(1)
    print(f"All runs finished. Summarize with --dir {OUT_DIR}.")


if __name__ == "__main__":
    main()
