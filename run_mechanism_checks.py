"""Run mechanism checks for the PbRL experiments without editing pbrl/ code."""

import argparse
import inspect
import json
import os
import statistics
import sys
import tempfile
import textwrap
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np


OUT_DIR = "results_mech"
SEEDS = [42, 123, 456]
DEFAULT_CONDS = {"bugA": ["A"], "advnorm": ["B", "O"]}
ALLOWED_CONDS = {"bugA": {"A"}, "advnorm": {"B", "O"}}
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
ADV_NORM_LINE = "adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)"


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


def _is_complete(path, check, condition, seed, expected_iterations):
    if not os.path.exists(path):
        return False
    try:
        with open(path, encoding="utf-8") as result_file:
            result = json.load(result_file)
    except (OSError, json.JSONDecodeError):
        return False
    metadata = result.get("_mechanism_check", {})
    return (
        metadata.get("check") == check
        and metadata.get("condition") == condition
        and metadata.get("seed") == seed
        and result.get("total_iterations") == expected_iterations
        and result.get("iteration")
        and result["iteration"][-1] == expected_iterations
    )


def patch_restore_bug():
    """Make oracle segments use the learned rewards stored in the rollout buffer."""
    import pbrl.trainer as trainer

    original = trainer.extract_segments_from_rollout
    calls = {"n": 0}

    def buggy_extract(rollout_buf, true_rewards=None, seg_length=25):
        calls["n"] += 1
        _, _, _, buffer_rewards, _, _ = rollout_buf.get()
        return original(
            rollout_buf,
            np.asarray(buffer_rewards, dtype=np.float32),
            seg_length=seg_length,
        )

    trainer.extract_segments_from_rollout = buggy_extract
    return calls


def patch_disable_adv_norm():
    """Replace PPO's per-batch advantage standardization in this run's process."""
    import pbrl.ppo as ppo_module
    import pbrl.trainer as trainer

    source = textwrap.dedent(inspect.getsource(ppo_module.ppo_update))
    count = source.count(ADV_NORM_LINE)
    if count != 1:
        raise RuntimeError(
            "Expected the advantage-normalization line exactly once in "
            f"pbrl/ppo.py; found {count}."
        )

    source = source.replace(
        ADV_NORM_LINE,
        "pass  # advantage normalization disabled for this mechanism check",
    )
    namespace = dict(ppo_module.__dict__)
    source = "from __future__ import annotations\n" + source
    exec(compile(source, "<ppo_update_no_adv_norm>", "exec"), namespace)
    patched = namespace["ppo_update"]
    ppo_module.ppo_update = patched
    trainer.ppo_update = patched
    return {"patched": trainer.ppo_update is patched, "normalization_line_count": count}


def run_one(check, condition, seed, smoke):
    import torch

    torch.set_num_threads(1)
    import pbrl.ppo as ppo_module
    import pbrl.trainer as trainer

    tag = f"{check}_{condition}_seed{seed}" + ("_smoke" if smoke else "")
    output_path = os.path.join(OUT_DIR, f"{tag}.json")
    expected_iterations = 2 if smoke else BASE["total_iterations"]
    if _is_complete(output_path, check, condition, seed, expected_iterations):
        return tag, 0.0, "skipped (complete result exists)"

    artifact_dir = os.path.join(OUT_DIR, "artifacts", tag)
    os.makedirs(artifact_dir, exist_ok=True)
    settings = dict(BASE)
    if smoke:
        settings.update(total_iterations=2, eval_interval=1, eval_episodes=1)

    started = time.time()
    original_extract = trainer.extract_segments_from_rollout
    original_trainer_ppo_update = trainer.ppo_update
    original_ppo_update = ppo_module.ppo_update
    try:
        info = patch_restore_bug() if check == "bugA" else patch_disable_adv_norm()
        log = trainer.run_experiment(
            condition,
            seed,
            verbose=not smoke,
            artifact_dir=artifact_dir,
            **settings,
        )
        if check == "bugA" and info["n"] == 0:
            raise RuntimeError(
                "The bug-restoration patch was never called; result discarded."
            )
    finally:
        trainer.extract_segments_from_rollout = original_extract
        trainer.ppo_update = original_trainer_ppo_update
        ppo_module.ppo_update = original_ppo_update

    log = _to_jsonable(log)
    log["_mechanism_check"] = {
        "check": check,
        "condition": condition,
        "seed": seed,
        "patch_info": info,
        "settings": settings,
        "wall_minutes": round((time.time() - started) / 60, 1),
    }
    _atomic_json_dump(log, output_path)
    return tag, round((time.time() - started) / 60, 1), "complete"


def _print_summary(check, conditions, seeds):
    print(f"\n{check} late metrics (iterations 240-300)")
    print(f"{'run':<24}{'late return':>13}{'agreement':>13}{'corr':>9}")
    for condition in conditions:
        rows = []
        for seed in seeds:
            path = os.path.join(OUT_DIR, f"{check}_{condition}_seed{seed}.json")
            if not _is_complete(
                path, check, condition, seed, BASE["total_iterations"]
            ):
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

            values = (
                late("eval_mean"),
                late("oracle_agreement"),
                late("reward_correlation"),
            )
            rows.append(values)
            ret, agreement, correlation = values
            print(
                f"{check}_{condition}_seed{seed:<8}"
                f"{ret:>13.1f}{agreement:>12.1f}%{correlation:>9.2f}"
            )

        returns = [row[0] for row in rows if row[0] is not None]
        if len(returns) > 1:
            print(
                f"{condition} late-return mean ± sample SD: "
                f"{statistics.mean(returns):.1f} ± {statistics.stdev(returns):.1f}"
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", choices=["bugA", "advnorm"], required=True)
    parser.add_argument("--conds", nargs="+")
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if not args.seeds:
        parser.error("at least one seed is required")

    conditions = [condition.upper() for condition in (args.conds or DEFAULT_CONDS[args.check])]
    invalid = set(conditions) - ALLOWED_CONDS[args.check]
    if invalid:
        parser.error(f"unsupported conditions for {args.check}: {sorted(invalid)}")

    os.makedirs(OUT_DIR, exist_ok=True)
    expected_iterations = 2 if args.smoke else BASE["total_iterations"]
    jobs = []
    for condition in conditions:
        for seed in args.seeds:
            path = os.path.join(
                OUT_DIR,
                f"{args.check}_{condition}_seed{seed}"
                + ("_smoke" if args.smoke else "")
                + ".json",
            )
            if _is_complete(
                path, args.check, condition, seed, expected_iterations
            ):
                print(f"skip {os.path.basename(path)} (complete result exists)")
                continue
            jobs.append((condition, seed))

    if not jobs:
        print("All requested mechanism-check runs are complete.")
        if not args.smoke:
            _print_summary(args.check, conditions, args.seeds)
        return

    workers = min(args.workers, len(jobs))
    print(
        f"Check {args.check}: {len(jobs)} runs, {workers} at a time: {jobs}",
        flush=True,
    )
    failures = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(run_one, args.check, condition, seed, args.smoke):
            (condition, seed)
            for condition, seed in jobs
        }
        for future in as_completed(futures):
            condition, seed = futures[future]
            try:
                tag, minutes, status = future.result()
                print(f"{status}: {tag} in {minutes:.1f} min", flush=True)
            except Exception:
                failures.append((condition, seed))
                print(f"FAILED: {args.check}_{condition}_seed{seed}", flush=True)
                traceback.print_exc()

    if failures:
        raise SystemExit(f"Mechanism-check runs failed: {failures}")
    if not args.smoke:
        _print_summary(args.check, conditions, args.seeds)
    print(f"Results saved under {OUT_DIR}/")


if __name__ == "__main__":
    main()
