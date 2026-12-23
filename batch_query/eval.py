"""Compute per-seed LABC relative to mean/random and paired confidence differences."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import t

BASE = Path(__file__).resolve().parent
FIELDS = ("dataset", "d", "k", "expert_accuracy", "budget", "feedback_mode", "strategy")


def results(root):
    """Yield configurations and aggregate paths written by run_paper_experiments."""
    pattern = "*/feedback_repetitions=*_budget=*/batch_size=*_expert_accuracy=*/feedback=*_strategy=*.npz"
    for path in sorted(root.glob(pattern)):
        dataset, reps, batch, _ = path.parts[-4:]
        d, budget = reps.removeprefix("feedback_repetitions=").split("_budget=")
        k, accuracy = batch.removeprefix("batch_size=").split("_expert_accuracy=")
        mode, strategy = path.stem.removeprefix("feedback=").split("_strategy=")
        if strategy != "batchbald_min":
            yield (dataset, int(d), int(k), float(accuracy), float(budget), mode, strategy), path


def load(path):
    with np.load(path) as data:
        x, seeds, ap = data["labels_queried"], data["seeds"], data["avp_test"]
    if ap.shape != (len(x), len(seeds)) or len(set(seeds)) != len(seeds) or np.any(np.diff(x) <= 0):
        raise ValueError(f"Invalid checkpoints or seed columns in {path}")
    return x, dict(zip(seeds, ap.T))


def evaluate(paths):
    scores = {}
    for key, path in paths.items():
        if key[-1] == "random":
            continue
        baseline = paths.get((*key[:5], "mean", "random"))
        if baseline is None:
            print(f"Missing mean/random baseline for {path}")
            continue
        x, curves = load(path)
        y, random = load(baseline)
        shared, i, j = np.intersect1d(x, y, return_indices=True)
        positive = shared > 0
        if positive.sum() < 2:
            print(f"Too few shared positive checkpoints for {path}")
            continue
        # Left-step area in log query count, normalized by the log range.
        weights = np.diff(np.log(shared[positive]))
        for seed, curve in curves.items():
            if seed not in random:
                print(f"Missing baseline seed {seed} for {path}")
                continue
            delta = curve[i[positive]] - random[seed][j[positive]]
            scores[(*key, seed)] = np.average(delta[:-1], weights=weights)
    return scores


def summarize(scores):
    groups = defaultdict(list)
    for key, score in scores.items():
        groups[key[:-1]].append(score)
    for key, values in sorted(groups.items()):
        n = len(values)
        mean = np.mean(values)
        half = t.ppf(.975, n-1) * np.std(values, ddof=1) / np.sqrt(n) if n > 1 else np.nan
        yield (*key, mean, mean-half, mean+half, n)


def write(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(fields)
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=BASE / "results")
    parser.add_argument("--out", type=Path, default=BASE / "evaluation")
    args = parser.parse_args()
    scores = evaluate(dict(results(args.results)))
    if not scores:
        parser.error("No valid comparisons. Check aggregate NPZs and matching mean/random seeds.")
    args.out.mkdir(parents=True, exist_ok=True)
    write(args.out / "labc_per_seed.csv", (*FIELDS, "seed", "labc"),
          ((*key, score) for key, score in scores.items()))
    stats = ("ci95_low", "ci95_high", "n_seeds")
    write(args.out / "labc_summary.csv", (*FIELDS, "mean_labc", *stats), summarize(scores))
    paired = {}
    for key, score in scores.items():
        mean_key = (*key[:5], "mean", *key[6:])
        if key[5] == "individual" and mean_key in scores:
            paired[(*key[:5], *key[6:])] = score - scores[mean_key]
    write(args.out / "confidence_delta.csv", (*FIELDS[:5], "strategy", "individual_minus_mean", *stats),
          summarize(paired))
    print(f"{len(scores)} scores, {len(paired)} paired differences in {args.out}")


if __name__ == "__main__":
    main()

