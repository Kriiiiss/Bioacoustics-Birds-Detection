"""Paired recording-level bootstrap of test AP differences between models.

Each resample draws test recordings with replacement and keeps every clip of a drawn recording, with
multiplicity; all models are scored on the same resampled clips. One generator is used for all datasets, in the
order given on the command line. Known macro-AP averages the classes that have both positives and negatives in the
resample; Unknown AP is undefined (and that resample skipped for the Unknown metric) when the resample has no
Unknown positive. Intervals are 2.5/97.5 percentiles.

Each run directory must contain the test_metrics.predictions.csv written by evaluate.py or evaluate_m4.py.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from metrics import _average_precision

MODELS = ["M1", "M2", "M4_noctx", "M4", "M5"]
COMPARISONS = [("M2", "M1"), ("M4", "M4_noctx"), ("M5", "M4"), ("M4", "M2"), ("M2", "M4_noctx")]


def load_predictions(path):
    """-> clip ids, case per clip, labels (N, K+1), scores (N, K+1) from an evaluation predictions CSV."""
    with open(path) as stream:
        rows = list(csv.DictReader(stream))
    names = [k[5:] for k in rows[0] if k.startswith("true_")]
    y = np.array([[float(r[f"true_{n}"]) for n in names] for r in rows])
    p = np.array([[float(r[f"score_{n}"]) for n in names] for r in rows])
    return [r["clip_id"] for r in rows], np.array([r["case"] for r in rows]), y, p


def test_recordings(dataset_dir):
    """clip_id -> recording_id for the shared test manifest."""
    with open(Path(dataset_dir) / "shared/test.jsonl") as stream:
        return {r["clip_id"]: r["recording_id"] for r in map(json.loads, stream)}


def dataset_args(parser):
    parser.add_argument("--dataset", nargs=3, action="append", required=True,
                        metavar=("NAME", "DATASET_DIR", "RUN_PATTERN"),
                        help="dataset name, prepared dataset directory, and run directory pattern containing {model}, "
                             "e.g. --dataset HSN /data/HSN '/runs/HSN_{model}'; repeat per dataset")
    parser.add_argument("--models", nargs="+", default=MODELS)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=2302026)
    parser.add_argument("--output", required=True, help="summary JSON path")


def scores(y, p):
    known = [_average_precision(y[:, k], p[:, k]) for k in range(y.shape[1] - 1)]
    known = [a for a in known if a is not None]
    return (float(np.mean(known)) if known else None), _average_precision(y[:, -1], p[:, -1])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    dataset_args(parser)
    args = parser.parse_args()
    comparisons = [c for c in COMPARISONS if set(c) <= set(args.models)]
    summary = {"n_boot": args.n_boot, "seed": args.seed, "method": __doc__.strip()}
    rng = np.random.default_rng(args.seed)
    for dataset, dataset_dir, pattern in args.dataset:
        recording = test_recordings(dataset_dir)
        clips, y, preds = None, None, {}
        for model in args.models:
            ids, _, labels, p = load_predictions(Path(pattern.format(model=model)) / "test_metrics.predictions.csv")
            if clips is None:
                clips, y = ids, labels
            elif ids != clips or not np.array_equal(labels, y):
                raise ValueError(f"{dataset} {model}: clip order or labels differ from {args.models[0]}")
            preds[model] = p
        recordings = sorted({recording[c] for c in clips})
        index = {r: np.flatnonzero(np.array([recording[c] == r for c in clips])) for r in recordings}
        point = {m: scores(y, preds[m]) for m in args.models}
        draws = {m: [] for m in args.models}
        no_unknown = 0
        for _ in range(args.n_boot):
            sample = rng.choice(len(recordings), size=len(recordings), replace=True)
            rows = np.concatenate([index[recordings[i]] for i in sample])
            if y[rows, -1].sum() == 0:
                no_unknown += 1
            for m in args.models:
                draws[m].append(scores(y[rows], preds[m][rows]))
        result = {"n_clips": len(clips), "n_recordings": len(recordings),
                  "n_unknown_positive_recordings": len({recording[c] for c, v in zip(clips, y[:, -1]) if v}),
                  "resamples_without_unknown_positive": no_unknown,
                  "point": {m: {"known_macro_ap": 100 * point[m][0], "unknown_ap": 100 * point[m][1]}
                            for m in args.models},
                  "differences": {}}
        for a, b in comparisons:
            entry = {}
            for metric, i in (("known_macro_ap", 0), ("unknown_ap", 1)):
                d = np.array([x[i] - z[i] for x, z in zip(draws[a], draws[b]) if x[i] is not None and z[i] is not None])
                low, high = np.percentile(100 * d, [2.5, 97.5])
                entry[metric] = {"point": 100 * (point[a][i] - point[b][i]), "ci95": [float(low), float(high)],
                                 "n_valid": int(len(d))}
            result["differences"][f"{a} - {b}"] = entry
        summary[dataset] = result
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n")
    for dataset, _, _ in args.dataset:
        r = summary[dataset]
        print(f"{dataset}: {r['n_clips']} clips, {r['n_recordings']} recordings, "
              f"{r['n_unknown_positive_recordings']} with Unknown, "
              f"{r['resamples_without_unknown_positive']} resamples without Unknown")
        for name, entry in r["differences"].items():
            print("  " + name.ljust(14) + "  ".join(
                f"{metric} {e['point']:+6.2f} [{e['ci95'][0]:+6.2f}, {e['ci95'][1]:+6.2f}] n={e['n_valid']}"
                for metric, e in entry.items()))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
