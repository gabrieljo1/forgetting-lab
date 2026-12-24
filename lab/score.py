"""Score methods on both benchmarks.

    python -m lab.score baselines/ewc.py baselines/lwf.py     development seeds, validation images
    python -m lab.score --sealed baselines/*.py               final seeds, MNIST test set
"""
import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from lab import seal
from lab.data import load
from lab.evaluate import average_accuracy, forgetting, run_stream
from lab.protocol import DEV_SEEDS, SEALED_SEEDS, TRAIN_IMAGES
from lab.tasks import BENCHMARKS


def score(methods, *, sealed=False, workers=None):
    """Mean and spread over seeds for each method on each benchmark. Raises Rejected if a rule is broken."""
    seal.verify()
    seeds = SEALED_SEEDS if sealed else DEV_SEEDS
    data = load(sealed)

    def one(job):
        method, bench, seed = job
        tasks = BENCHMARKS[bench](*data, seed=seed, n_train=TRAIN_IMAGES)
        acc = run_stream(method, tasks, seed=seed)
        return average_accuracy(acc), forgetting(acc)

    jobs = list(product(methods, BENCHMARKS, seeds))
    with ThreadPoolExecutor(workers or max(1, min(6, (os.cpu_count() or 2) // 2))) as pool:
        found = dict(zip(jobs, pool.map(one, jobs), strict=True))

    results = {}
    for method in methods:
        results[Path(method).stem] = row = {}
        for bench in BENCHMARKS:
            runs = np.array([found[method, bench, s] for s in seeds])
            row[bench] = {
                "accuracy": round(float(runs[:, 0].mean()), 4),
                "accuracy_sd": round(float(runs[:, 0].std(ddof=1)), 4),
                "forgetting": round(float(runs[:, 1].mean()), 4),
                "per_seed_accuracy": [round(float(a), 4) for a in runs[:, 0]],
            }
    return results


def table(results):
    lines = ["| Method | Split accuracy | Split forgetting | Permuted accuracy | Permuted forgetting |",
             "| --- | ---: | ---: | ---: | ---: |"]  # fmt: skip
    for name, row in results.items():
        cells = [f"{100 * row[b]['accuracy']:.1f}% ± {100 * row[b]['accuracy_sd']:.1f} | "
                 f"{100 * row[b]['forgetting']:.1f}" for b in BENCHMARKS]  # fmt: skip
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    raw = argparse.RawDescriptionHelpFormatter
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=raw)
    parser.add_argument("methods", nargs="+")
    parser.add_argument("--sealed", action="store_true")
    parser.add_argument("--out", help="also save the results as JSON")
    args = parser.parse_args()
    results = score(args.methods, sealed=args.sealed)
    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8", newline="\n")
    sys.stdout.reconfigure(encoding="utf-8")  # for the ± sign on Windows
    print(table(results))
