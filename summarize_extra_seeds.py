"""Summarize complete extra-seed runs into results_extra/summary.json."""

import argparse
import glob
import json
import os
import statistics


def late(iterations, values, lower=240, upper=300):
    selected = [
        value
        for iteration, value in zip(iterations, values)
        if lower <= iteration <= upper and value is not None
    ]
    return statistics.mean(selected) if selected else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", default="results_extra", help="directory containing run JSON files")
    args = parser.parse_args()
    out_dir = args.dir

    rows = {}
    paths = sorted(glob.glob(os.path.join(out_dir, "*_seed*.json")))
    for path in paths:
        if path.endswith("_smoke.json"):
            continue
        with open(path, encoding="utf-8") as input_file:
            log = json.load(input_file)
        name = os.path.basename(path)[:-5]
        iterations = log.get("iteration")
        returns = log.get("eval_mean")
        if not iterations or not returns or iterations[-1] != 300:
            print(f"{name}: skipping incomplete run")
            continue

        agreement = log.get("oracle_agreement")
        correlation = log.get("reward_correlation")
        rows[name] = {
            "late_return": late(iterations, returns),
            "late_agreement": late(iterations, agreement or [None] * len(iterations)),
            "late_correlation": late(
                iterations, correlation or [None] * len(iterations)
            ),
            "final_iteration": iterations[-1],
        }

    print(f"{'run':<16}{'late return':>13}{'agreement':>11}{'corr':>8}{'last it':>9}")
    for name, result in rows.items():
        fmt = lambda value, digits: "-" if value is None else f"{value:.{digits}f}"
        print(
            f"{name:<16}{fmt(result['late_return'], 1):>13}"
            f"{fmt(result['late_agreement'], 3):>11}"
            f"{fmt(result['late_correlation'], 2):>8}"
            f"{result['final_iteration']:>9}"
        )

    output_path = os.path.join(out_dir, "summary.json")
    with open(output_path, "w", encoding="utf-8") as output_file:
        json.dump(rows, output_file, indent=2)
    print(f"\nWrote {output_path}")


if __name__ == "__main__":
    main()
