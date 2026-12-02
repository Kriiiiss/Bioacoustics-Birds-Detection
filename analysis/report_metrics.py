"""Reproduce recording-bootstrap AP differences and Unknown FPR at target recall."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np


@dataclass(frozen=True)
class Split:
    clip_ids: list[str]
    labels: np.ndarray
    cases: np.ndarray
    recordings: np.ndarray
    sessions: set[str]
    manifest_sha256: str


def read_split(directory: Path, name: str, report: dict) -> Split:
    path = directory / "shared" / f"{name}.jsonl"
    contents = path.read_bytes()
    digest = hashlib.sha256(contents).hexdigest()
    if digest != report[f"shared_{name}_sha256"]:
        raise ValueError(f"{path} differs from the prepared dataset report")

    clip_ids, cases, labels, recordings, sessions = [], [], [], [], set()
    seen = set()
    label_count = len(report["known_species"]) + 1
    for line_number, line in enumerate(contents.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        clip_id = row["clip_id"]
        target = row["labels"]
        recording = row["recording_id"]
        session = row["session_id"]
        if row["split"] != name:
            raise ValueError(f"{path}:{line_number}: wrong split for {clip_id}")
        if not isinstance(clip_id, str) or not clip_id.strip() or clip_id in seen:
            raise ValueError(f"{path}:{line_number}: invalid or duplicate clip ID")
        if not isinstance(recording, str) or not recording.strip() or session is None or not str(session).strip():
            raise ValueError(f"{path}:{line_number}: recording and session IDs are required")
        if not isinstance(target, list) or len(target) != label_count or any(v not in (0, 1) for v in target):
            raise ValueError(f"{path}:{line_number}: expected {label_count} binary labels")

        known_count = sum(target[:-1])
        if target[-1]:
            expected_case = "E4" if known_count else "E3"
        else:
            expected_case = "E2" if known_count > 1 else "E1" if known_count else "empty"
        if row["case"] != expected_case:
            raise ValueError(f"{path}:{line_number}: case and labels disagree for {clip_id}")

        seen.add(clip_id)
        clip_ids.append(clip_id)
        cases.append(row["case"])
        labels.append(target)
        recordings.append(recording)
        sessions.add(str(session))
    if not clip_ids:
        raise ValueError(f"No clips in {path}")
    return Split(clip_ids, np.asarray(labels, dtype=np.int8), np.asarray(cases),
                 np.asarray(recordings), sessions, digest)


def read_predictions(path: Path, split: Split, known: list[str]) -> np.ndarray:
    names = [*known, "unknown"]
    expected_header = ["clip_id", "case", *(f"true_{name}" for name in names),
                       *(f"score_{name}" for name in names)]
    scores = []
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        if next(reader, None) != expected_header:
            raise ValueError(f"{path}: expected the evaluator CSV columns in manifest species order")
        for index, row in enumerate(reader):
            if index >= len(split.clip_ids):
                raise ValueError(f"{path}: more predictions than manifest clips")
            if len(row) != len(expected_header):
                raise ValueError(f"{path}:{index + 2}: wrong number of columns")
            if row[:2] != [split.clip_ids[index], split.cases[index]]:
                raise ValueError(f"{path}:{index + 2}: clip ID, case, or manifest order differs")
            values = np.asarray(row[2:], dtype=np.float64)
            targets, probabilities = np.split(values, 2)
            if not np.array_equal(targets, split.labels[index]):
                raise ValueError(f"{path}:{index + 2}: labels differ from the manifest")
            if not np.all(np.isfinite(probabilities) & (probabilities >= 0) & (probabilities <= 1)):
                raise ValueError(f"{path}:{index + 2}: expected finite probabilities in [0, 1]")
            scores.append(probabilities)
    if len(scores) != len(split.clip_ids):
        raise ValueError(f"{path}: fewer predictions than manifest clips")
    return np.vstack(scores)


def weighted_ap(labels: np.ndarray, scores: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Compute AP for each row of sample weights, grouping tied scores."""
    order = np.argsort(-scores, kind="stable")
    ordered = scores[order]
    ends = np.r_[np.flatnonzero(np.diff(ordered) != 0), len(ordered) - 1]
    targets = labels[order]
    result = np.empty(len(weights))
    # Limit working memory even when the supplied manifest contains many clips.
    for start in range(0, len(weights), 128):
        subset = weights[start:start + 128, order]
        all_count = np.cumsum(subset, axis=1)[:, ends]
        positive_count = np.cumsum(subset * targets, axis=1)[:, ends]
        precision = np.divide(positive_count, all_count, where=all_count > 0,
                              out=np.zeros_like(all_count, dtype=float))
        increments = np.diff(positive_count, axis=1, prepend=0)
        positives = positive_count[:, -1]
        result[start:start + len(subset)] = np.divide(
            np.sum(precision * increments, axis=1), positives,
            where=(positives > 0) & (positives < all_count[:, -1]),
            out=np.full(len(subset), np.nan),
        )
    return result


def ap_by_draw(labels: np.ndarray, scores: np.ndarray, weights: np.ndarray) -> dict:
    per_output = np.column_stack([
        weighted_ap(labels[:, index], scores[:, index], weights)
        for index in range(labels.shape[1])
    ])
    known = per_output[:, :-1]
    known_support = np.sum(np.isfinite(known), axis=1)
    macro_ap = np.divide(np.nansum(known, axis=1), known_support, where=known_support > 0,
                        out=np.full(len(weights), np.nan))
    return {"known_macro_ap": macro_ap, "unknown_ap": per_output[:, -1]}


def recording_weights(recordings: np.ndarray, resamples: int, rng: np.random.Generator) -> tuple:
    clusters, inverse = np.unique(recordings, return_inverse=True)
    draws = rng.integers(0, len(clusters), size=(resamples, len(clusters)))
    counts = np.zeros(draws.shape, dtype=np.int64)
    np.add.at(counts, (np.arange(resamples)[:, None], draws), 1)
    return clusters, counts[:, inverse]


def percentile_interval(values: np.ndarray) -> dict:
    valid = values[np.isfinite(values)]
    return {"interval_95": np.percentile(valid, [2.5, 97.5]).tolist() if len(valid) else None,
            "valid_resamples": len(valid)}


def finite_value(value: float) -> float | None:
    return float(value) if np.isfinite(value) else None


def ratio(numerator: int, denominator: int) -> float | None:
    return float(numerator / denominator) if denominator else None


def recall_threshold(scores: np.ndarray, positive: np.ndarray, target: float) -> float | None:
    """Take the highest score threshold attaining recall >= target, including ties."""
    if not np.any(positive):
        return None
    ranked = np.sort(scores[positive])
    return float(ranked[-math.ceil(target * len(ranked))])


def operating_point(scores: np.ndarray, threshold: float, split: Split, clip_seconds: float) -> dict:
    alerts = scores >= threshold
    positive = split.labels[:, -1].astype(bool)
    negative = ~positive
    false_alerts = alerts & negative
    e2 = split.cases == "E2"
    empty = split.cases == "empty"
    tp, fp = int(np.sum(alerts & positive)), int(np.sum(false_alerts))
    return {
        "threshold": threshold,
        "test_recall": ratio(tp, int(np.sum(positive))),
        "test_precision": ratio(tp, tp + fp),
        "test_false_alarm_rate": ratio(fp, int(np.sum(negative))),
        "test_false_alarms": fp,
        "test_e2_false_alarm_rate": ratio(int(np.sum(false_alerts & e2)), int(np.sum(e2))),
        "test_empty_false_alarm_rate": ratio(int(np.sum(false_alerts & empty)), int(np.sum(empty))),
        "test_false_alarms_per_hour": fp * 3600 / (len(alerts) * clip_seconds),
    }


def detection_scores(probabilities: np.ndarray) -> dict:
    return {"unknown_output": probabilities[:, -1],
            "one_minus_max_known": 1.0 - probabilities[:, :-1].max(axis=1)}


def compare_operating_points(test_scores: np.ndarray, test: Split, val_scores: np.ndarray | None,
                             val: Split | None, weights: np.ndarray, target: float,
                             clip_seconds: float) -> dict:
    test_positive = test.labels[:, -1].astype(bool)
    test_negative = ~test_positive
    negative_support = weights @ test_negative.astype(np.int64)
    result = {}
    validation_scores = detection_scores(val_scores) if val_scores is not None else {}
    for score_name, scores in detection_scores(test_scores).items():
        threshold = recall_threshold(scores, test_positive, target)
        result[score_name] = {
            "validation_targeted": None,
            "retrospective_test_tuned": (operating_point(scores, threshold, test, clip_seconds)
                                        if threshold is not None else None),
        }
        if val_scores is None:
            continue
        val_positive = val.labels[:, -1].astype(bool)
        val_score = validation_scores[score_name]
        frozen = recall_threshold(val_score, val_positive, target)
        if frozen is None:
            continue
        point = operating_point(scores, frozen, test, clip_seconds)
        point["validation_recall"] = float(np.mean(val_score[val_positive] >= frozen))
        false_alerts = ((scores >= frozen) & test_negative).astype(np.int64)
        far_draws = np.divide(weights @ false_alerts, negative_support, where=negative_support > 0,
                              out=np.full(len(weights), np.nan))
        point["test_false_alarm_rate_bootstrap"] = percentile_interval(far_draws)
        result[score_name]["validation_targeted"] = point
    return result


def analyze_dataset(directory: Path, name: str, test_paths: dict, val_paths: dict, comparisons: list,
                    rng: np.random.Generator, args: argparse.Namespace) -> dict:
    report = json.loads((directory / "report.json").read_text(encoding="utf-8"))
    if report["dataset"] != name:
        raise ValueError(f"{directory}: report names dataset {report['dataset']!r}, expected {name!r}")
    known = report["known_species"]
    if (not isinstance(known, list) or not known or
            not all(isinstance(s, str) and s.strip() for s in known) or
            "unknown" in known or len(set(known)) != len(known)):
        raise ValueError(f"{directory}: invalid ordered known species")

    test = read_split(directory, "test", report)
    val = read_split(directory, "val", report) if val_paths else None
    if val and (set(val.clip_ids) & set(test.clip_ids) or
                set(val.recordings) & set(test.recordings) or val.sessions & test.sessions):
        raise ValueError(f"{name}: validation and test clips, recordings, or sessions overlap")
    clusters, weights = recording_weights(test.recordings, args.bootstrap_resamples, rng)
    # Include the complete test set first, before the shared bootstrap draws.
    all_weights = np.vstack((np.ones(len(test.clip_ids), dtype=np.int64), weights))
    ap = {}
    model_results = {}
    for model, path in test_paths.items():
        test_scores = read_predictions(path, test, known)
        val_scores = read_predictions(val_paths[model], val, known) if model in val_paths else None
        ap[model] = ap_by_draw(test.labels, test_scores, all_weights)
        model_results[model] = {
            "test_ap": {metric: finite_value(values[0]) for metric, values in ap[model].items()},
            "unknown_operating_points": compare_operating_points(
                test_scores, test, val_scores, val, weights, args.target_recall, args.clip_seconds),
        }
    differences = []
    for model, reference in comparisons:
        by_metric = {}
        for metric in ap[model]:
            delta = 100 * (ap[model][metric] - ap[reference][metric])
            by_metric[metric] = {
                "difference_pp": finite_value(delta[0]),
                **percentile_interval(delta[1:]),
            }
        differences.append({"model": model, "reference": reference, "percentage_points": by_metric})
    test_unknown = test.labels[:, -1].astype(bool)
    result = {
        "test_manifest_sha256": test.manifest_sha256,
        "test_clips": len(test.clip_ids),
        "test_recordings": len(clusters),
        "test_unknown_positives": int(np.sum(test_unknown)),
        "test_unknown_positive_recordings": len(np.unique(test.recordings[test_unknown])),
        "bootstrap_draws_without_unknown_positives": int(np.sum((weights @ test_unknown.astype(np.int64)) == 0)),
        "models": model_results,
        "paired_ap_differences": differences,
    }
    if val:
        val_unknown = val.labels[:, -1].astype(bool)
        result.update(validation_manifest_sha256=val.manifest_sha256,
                      validation_unknown_positives=int(np.sum(val_unknown)),
                      validation_unknown_positive_recordings=len(np.unique(val.recordings[val_unknown])))
    return result


def prediction_paths(inputs: list, datasets: dict, option: str) -> dict:
    grouped = {name: {} for name in datasets}
    for dataset, model, path in inputs:
        if dataset not in datasets:
            raise ValueError(f"{option}: missing --dataset for {dataset!r}")
        if model in grouped[dataset]:
            raise ValueError(f"{option}: duplicate {dataset}/{model}")
        grouped[dataset][model] = Path(path).expanduser()
    return grouped


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", nargs=2, action="append", required=True, metavar=("NAME", "DIR"),
                        help="Prepared dataset directory. Pass UHH then HSN to reproduce the report's draws.")
    parser.add_argument("--test-predictions", nargs=3, action="append", required=True,
                        metavar=("DATASET", "MODEL", "CSV"), help="Saved test predictions from the evaluator.")
    parser.add_argument("--val-predictions", nargs=3, action="append", default=[],
                        metavar=("DATASET", "MODEL", "CSV"),
                        help="Saved validation predictions, required for the validation-targeted result.")
    parser.add_argument("--compare", nargs=2, action="append", default=[], metavar=("MODEL", "REFERENCE"),
                        help="Report paired AP differences, MODEL minus REFERENCE, for every supplied dataset.")
    parser.add_argument("--bootstrap-resamples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=2302026)
    parser.add_argument("--target-recall", type=float, default=0.9)
    parser.add_argument("--clip-seconds", type=float, default=5.0)
    parser.add_argument("--output", type=Path, help="Write to a new JSON file; defaults to stdout.")
    args = parser.parse_args()

    datasets = {name: Path(path).expanduser() for name, path in args.dataset}
    if len(datasets) != len(args.dataset):
        parser.error("dataset names must be unique")
    if args.bootstrap_resamples < 1 or args.seed < 0:
        parser.error("bootstrap resamples must be positive and seed must be nonnegative")
    if not 0 < args.target_recall <= 1:
        parser.error("target recall must be in (0, 1]")
    if not math.isfinite(args.clip_seconds) or args.clip_seconds <= 0:
        parser.error("clip duration must be finite and positive")
    if args.output and args.output.expanduser().exists():
        parser.error("output already exists; choose a new path")

    try:
        test_paths = prediction_paths(args.test_predictions, datasets, "--test-predictions")
        val_paths = prediction_paths(args.val_predictions, datasets, "--val-predictions")
        for name in datasets:
            if not test_paths[name] or set(val_paths[name]) - set(test_paths[name]):
                raise ValueError(f"{name}: supply test predictions for each analyzed model")
            for model, reference in args.compare:
                if model not in test_paths[name] or reference not in test_paths[name] or model == reference:
                    raise ValueError(f"{name}: --compare requires two distinct supplied models")

        rng = np.random.default_rng(args.seed)
        result = {
            "bootstrap_seed": args.seed,
            "bootstrap_resamples": args.bootstrap_resamples,
            "dataset_order": list(datasets),
            "target_recall": args.target_recall,
            "clip_seconds": args.clip_seconds,
            "datasets": {
                name: analyze_dataset(path, name, test_paths[name], val_paths[name], args.compare, rng, args)
                for name, path in datasets.items()
            },
        }
        text = json.dumps(result, indent=2, allow_nan=False) + "\n"
        if args.output:
            with args.output.expanduser().open("x", encoding="utf-8") as stream:
                stream.write(text)
        else:
            sys.stdout.write(text)
    except (KeyError, TypeError, ValueError, OSError) as exc:
        parser.exit(1, f"error: {exc}\n")


if __name__ == "__main__":
    main()
