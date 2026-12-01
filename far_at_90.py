"""Unknown false-alarm rates at validation-targeted 90% Unknown recall.

For each model and score (the dedicated Unknown output, and the 1 - max_k p_k uncertainty baseline computed from
the same model's known-species probabilities), the threshold is the highest score that still flags at least 90% of
the validation Unknown-positive clips. It is then frozen and applied to the test clips, where we report the
achieved Unknown recall, the false-alarm rate on Unknown-negative clips (overall and for E1, E2 and empty clips),
and false alarms per hour of audio (5-s clips). Intervals: paired recording-level bootstrap resamples of the test
set with the threshold held fixed (percentiles 2.5/97.5), drawn from one generator for all datasets in the order
given on the command line. Each metric uses every resample in which it is defined: recall needs Unknown-positive
clips, a false-alarm rate needs clips of its negative group. Whole-recording resamples differ in total duration, so
false alarms per hour is computed from each resample's own duration and carries the interval; the raw false-alarm
count scales with resample size and is reported for the test set only. As a secondary, test-tuned ranking metric
we also report the test false-positive rate at the threshold giving 90% test recall; it is a retrospective
diagnostic, not a deployable threshold.

Each run directory must contain test_metrics.predictions.csv and val_metrics.predictions.csv, written by
evaluate.py or evaluate_m4.py with --split test and --split val.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from bootstrap_ci import dataset_args, load_predictions, test_recordings

SCORES = ("unknown_head", "one_minus_max_known")
CLIP_SECONDS = 5.0


def score(p, kind):
    return p[:, -1] if kind == "unknown_head" else 1.0 - p[:, :-1].max(axis=1)


def recall_threshold(s, positive, target):
    """Highest threshold t with mean(s[positive] >= t) >= target."""
    ranked = np.sort(s[positive])[::-1]
    return float(ranked[int(np.ceil(target * len(ranked))) - 1])


def rate(flags):
    return flags.mean() if flags.size else np.nan


def operating_point(s, unknown, cases, t):
    flagged = s >= t
    negative = ~unknown
    out = {"recall": rate(flagged[unknown]), "false_alarm_rate": rate(flagged[negative]),
           "false_alarms": int(flagged[negative].sum()),
           "false_alarms_per_hour": flagged[negative].sum() / (len(s) * CLIP_SECONDS / 3600)}
    for case in ("E1", "E2", "empty"):
        out[f"false_alarm_rate_{case}"] = rate(flagged[cases == case])
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    dataset_args(parser)
    parser.add_argument("--target-recall", type=float, default=0.90)
    args = parser.parse_args()
    target = args.target_recall
    rng = np.random.default_rng(args.seed)
    summary = {"target_recall": target, "n_boot": args.n_boot, "seed": args.seed, "method": __doc__.strip()}
    for dataset, dataset_dir, pattern in args.dataset:
        recording = test_recordings(dataset_dir)
        test, val = {}, {}
        for model in args.models:
            run = Path(pattern.format(model=model))
            test[model] = load_predictions(run / "test_metrics.predictions.csv")
            val[model] = load_predictions(run / "val_metrics.predictions.csv")
        clips, cases, y, _ = test[args.models[0]]
        for model in args.models:
            if test[model][0] != clips or not np.array_equal(test[model][2], y):
                raise ValueError(f"{dataset} {model}: test clips or labels differ")
        unknown = y[:, -1] == 1
        recordings = sorted({recording[c] for c in clips})
        index = [np.flatnonzero(np.array([recording[c] == r for c in clips])) for r in recordings]
        samples = [np.concatenate([index[i] for i in rng.choice(len(recordings), len(recordings))])
                   for _ in range(args.n_boot)]
        hours = [len(rows) * CLIP_SECONDS / 3600 for rows in samples]
        result = {"n_test_clips": len(clips), "test_hours": len(clips) * CLIP_SECONDS / 3600,
                  "resample_hours_range": [min(hours), max(hours)],
                  "n_test_unknown_positive": int(unknown.sum()), "n_test_recordings": len(recordings), "models": {}}
        for model in args.models:
            _, _, vy, vp = val[model]
            v_unknown = vy[:, -1] == 1
            result["n_val_unknown_positive"] = int(v_unknown.sum())
            entry = {}
            for kind in SCORES:
                vs, ts = score(vp, kind), score(test[model][3], kind)
                t = recall_threshold(vs, v_unknown, target)
                point = operating_point(ts, unknown, cases, t)
                boots = [operating_point(ts[rows], unknown[rows], cases[rows], t) for rows in samples]
                values = {k: np.array([b[k] for b in boots], dtype=float) for k in point if k != "false_alarms"}
                values = {k: v[~np.isnan(v)] for k, v in values.items()}
                ci = {k: [float(np.percentile(v, q)) for q in (2.5, 97.5)] for k, v in values.items()}
                entry[kind] = {"threshold": t, "val_recall": float((vs[v_unknown] >= t).mean()),
                               "val_false_alarm_rate": float((vs[~v_unknown] >= t).mean()),
                               "test": {k: float(v) for k, v in point.items()}, "test_ci95": ci,
                               "test_ci95_n_resamples": {k: len(v) for k, v in values.items()},
                               "test_tuned_fpr_at_target_recall": float(
                                   (ts[~unknown] >= recall_threshold(ts, unknown, target)).mean())}
            result["models"][model] = entry
        summary[dataset] = result
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n")
    for dataset, _, _ in args.dataset:
        r = summary[dataset]
        print(f"\n{dataset}: {r['n_test_clips']} test clips ({r['test_hours']:.2f} h), "
              f"{r['n_test_unknown_positive']} Unknown+ test, {r['n_val_unknown_positive']} Unknown+ val")
        print(f"{'model':9s} {'score':20s} {'valRec':>6s} {'testRec':>16s} {'FAR':>18s} {'E2 FAR':>18s} "
              f"{'E1 FAR':>6s} {'emptyFAR':>8s} {'FA/h':>6s} {'tunedFPR':>8s}")
        for model, entry in r["models"].items():
            for kind, e in entry.items():
                t, c = e["test"], e["test_ci95"]
                fmt = lambda k: f"{100*t[k]:5.1f} [{100*c[k][0]:4.1f},{100*c[k][1]:5.1f}]"
                print(f"{model:9s} {kind:20s} {100*e['val_recall']:6.1f} {fmt('recall'):>16s} "
                      f"{fmt('false_alarm_rate'):>18s} {fmt('false_alarm_rate_E2'):>18s} "
                      f"{100*t['false_alarm_rate_E1']:6.1f} {100*t['false_alarm_rate_empty']:8.1f} "
                      f"{t['false_alarms_per_hour']:6.0f} {100*e['test_tuned_fpr_at_target_recall']:8.1f}")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
