"""Independently verify full UHH data, without training or test evaluation.

Checks labels, partition isolation, saved normalization provenance, the
team's exact test cases, and every referenced spectrogram. File-level audio
hashes and annotated event times do not prove absence of all acoustic leakage.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from dataset import FeatureReader, file_sha256, load_norm_stats, read_manifest
from .prepare_birdset_m2 import index_events, read_csv


def require(ok, message):
    if not ok:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--project", type=Path, required=True)
    args = parser.parse_args()
    root, project = args.dataset_dir.resolve(), args.project.resolve()
    out = root / "verification.json"
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite: {out}")
    report_path = root / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    require(report["dataset"] == "UHH", "Not a UHH dataset")
    source_audit = Path(report["source"]) / "manifests/audit.json"
    require(file_sha256(source_audit) == report["source_audit_sha256"], "Source audit changed")
    prior_audit = json.loads(source_audit.read_text(encoding="utf-8"))
    known = prior_audit["known_species"]
    require(report["known_species"] == known, "Known-species output order mismatch")
    groups = {key: set(value) for key, value in prior_audit["species_splits"].items()}
    all_groups = [set(known), groups["train"], groups["dev"], groups["test"]]
    require(all(not all_groups[i] & all_groups[j] for i in range(4) for j in range(i + 1, 4)),
            "Known and unknown species groups overlap")
    team = project / "cs230-birdset/UHH"
    team_paths = {key: team / f"uhh_{key}.csv" for key in ("index", "labels", "m1_train", "dev", "test")}
    team_paths["species"] = team / "species_split.json"
    for key, path in team_paths.items():
        require(file_sha256(path) == report["input_hashes_sha256"][key], f"Team input changed: {path}")
    require(file_sha256(project / "UHH/annotations.csv") == report["original_annotation_sha256"],
            "Original event annotations changed")

    paths = {"M1": root / "M1/train.jsonl", "M2": root / "M2/train.jsonl",
             "val": root / "shared/val.jsonl", "test": root / "shared/test.jsonl"}
    for name in ("M1", "M2"):
        require(file_sha256(paths[name]) == report["train_manifest_sha256"][name], f"{name} manifest changed")
    for name in ("val", "test"):
        require(file_sha256(paths[name]) == report[f"shared_{name}_sha256"], f"{name} manifest changed")
    rows = {name: read_manifest(path, "train" if name in ("M1", "M2") else name) for name, path in paths.items()}
    for name, data in rows.items():
        require(len(data) == report["counts"][name]["clips"], f"Unexpected {name} count")
    by_m2 = {row["clip_id"]: row for row in rows["M2"]}
    require(all(by_m2.get(row["clip_id"]) == row and row["species_count"] <= 1 for row in rows["M1"]),
            "M1 is not an exact subset of M2")
    m1_ids = {row["clip_id"] for row in rows["M1"]}
    require(all(row["species_count"] > 1 for row in rows["M2"] if row["clip_id"] not in m1_ids),
            "M2 has an additional non-multispecies clip")

    recording_split, session_split, feature_refs = {}, {}, set()
    cases, pools = {}, {}
    for split, name in (("train", "M2"), ("val", "val"), ("test", "test")):
        cases[split], pools[split] = Counter(), Counter()
        allowed_unknown = groups["train" if split == "train" else "dev" if split == "val" else "test"]
        for row in rows[name]:
            species, labels = row["species_codes"], row["labels"]
            require(len(species) == len(set(species)) == row["species_count"], f"Bad species count {row['clip_id']}")
            require(set(species) <= set(known) | allowed_unknown, f"Foreign annotated species in {row['clip_id']}")
            expected = [int(k in species) for k in known] + [int(bool(set(species) & allowed_unknown))]
            require(labels == expected, f"Labels disagree with species list {row['clip_id']}")
            n_known, unknown = sum(labels[:-1]), labels[-1]
            case = "E4" if n_known and unknown else "E3" if unknown else "E1" if n_known == 1 else "E2" if n_known > 1 else "empty"
            require(row["case"] == case, f"Wrong case for {row['clip_id']}")
            for field, mapping in (("recording_id", recording_split), ("session_id", session_split)):
                key = row[field]
                require(key != "", f"Empty {field} in {row['clip_id']}")
                require(key not in mapping or mapping[key] == split, f"{field} crosses splits: {key}")
                mapping[key] = split
            feature = row["feature"]
            ref = (feature["kind"], feature["path"], feature.get("member", ""))
            require(ref not in feature_refs, f"Duplicate feature reference: {row['clip_id']}")
            feature_refs.add(ref)
            filename = feature.get("member") if feature["kind"] == "zip" else feature["path"]
            require(Path(filename).stem == row["clip_id"], f"Feature filename mismatch: {row['clip_id']}")
            cases[split][case] += 1
            pools[split][row["source_pool"]] += 1
        require(dict(cases[split]) == report["counts"][name]["cases"], f"{name} case counts mismatch")
        require(dict(pools[split]) == report["counts"][name]["source_pools"], f"{name} source counts mismatch")

    team_test = {row["clip_id"]: row for row in read_csv(team_paths["test"])}
    require(len(team_test) == len(rows["test"]) and set(team_test) == {r["clip_id"] for r in rows["test"]},
            "Test clip IDs differ from the teammate's original test set")
    for row in rows["test"]:
        original = team_test[row["clip_id"]]
        require(row["case"] == original["eval_type"] and row["species_count"] == int(original["n_species"]),
                f"Test case/count changed: {row['clip_id']}")
        require(row["labels"] == [int(original[k]) for k in known] + [int(original["unknown"])],
                f"Test labels changed: {row['clip_id']}")

    # Check any positive overlap, including events too short for teammate labels.
    all_unknown = groups["train"] | groups["dev"] | groups["test"]
    events, event_report = index_events(project, all_unknown)
    for name, allowed in (("M2", groups["train"]), ("val", groups["dev"])):
        for row in rows[name]:
            index = round(row["start_s"] / 5)
            require(abs(row["start_s"] - 5 * index) < 1e-6 and abs(row["end_s"] - row["start_s"] - 5) < 1e-6,
                    f"Invalid five-second interval: {row['clip_id']}")
            foreign = events.get((row["recording_id"], index), set()) - allowed
            require(not foreign, f"Forbidden unknown event overlaps {row['clip_id']}: {sorted(foreign)}")

    m1_manifest, norm_path = paths["M1"], root / "shared/train_norm_m1.json"
    stats = json.loads(norm_path.read_text(encoding="utf-8"))
    load_norm_stats(norm_path, m1_manifest)
    require(stats["num_clips"] == len(rows["M1"]) and stats["num_frames_per_band"] == len(rows["M1"]) * 500,
            "Normalization was not computed from all and only M1 training clips")

    duplicate_path = Path(report["duplicate_audio_audit"])
    require(file_sha256(duplicate_path) == report["duplicate_audio_audit_sha256"], "Audio duplicate audit changed")
    duplicate = json.loads(duplicate_path.read_text(encoding="utf-8"))
    require(duplicate["method"] == "SHA-256 of exact source FLAC file bytes" and
            duplicate["cross_split_exact_duplicate_group_count"] == 0 and not duplicate["cross_split_exact_duplicate_groups"],
            "Cross-split byte-identical audio was found")
    audited = {r["recording_id"]: r["split"] for r in duplicate["records"]}
    require(len(audited) == duplicate["recordings_checked"] == 556 and audited == recording_split,
            "Raw recording hash audit does not cover the full data")

    reader = FeatureReader()
    try:
        for name in ("M2", "val", "test"):
            for i, row in enumerate(rows[name], 1):
                reader.load(row["feature"], row["clip_id"])
                if i % 3000 == 0:
                    print(f"Verified {name}: {i}/{len(rows[name])}", flush=True)
    finally:
        reader.close()
    output = {
        "status": "passed", "dataset": "UHH", "source_audit_sha256": file_sha256(source_audit),
        "training_counts": {"M1": len(rows["M1"]), "M2": len(rows["M2"])},
        "validation_count": len(rows["val"]), "test_count": len(rows["test"]),
        "test_exact_match": {"clip_ids_cases_known_and_unknown_labels": True, "count": len(rows["test"])},
        "M1_exact_subset_of_M2": True, "recordings_and_sessions_disjoint": True,
        "known_and_unknown_species_groups_disjoint": True,
        "annotated_foreign_unknown_positive_overlap_in_train_or_validation": 0,
        "original_event_audit": event_report,
        "all_features_readable_correct_shape_and_finite": True, "feature_shape": [128, 500],
        "cases": {split: dict(count) for split, count in cases.items()},
        "feature_pools": {split: dict(count) for split, count in pools.items()},
        "manifest_sha256": {name: file_sha256(path) for name, path in paths.items()},
        "normalization_source": {"split": "M1 train", "num_clips": stats["num_clips"],
                                 "train_manifest_sha256": file_sha256(m1_manifest),
                                 "stats_sha256": file_sha256(norm_path)},
        "audio_duplicate_audit": {"sha256": file_sha256(duplicate_path), "recordings_checked": 556,
                                  "cross_split_exact_duplicate_groups": 0},
        "limitations": ["Manual annotations may miss bird sounds; acoustic leakage cannot be ruled out completely.",
                        "Malformed foreign-unknown annotation intervals were skipped and must not be treated as evidence of absence.",
                        "Exact FLAC file hashes cannot rule out partial overlaps or audio re-encoded under another name.",
                        "Sites are shared across splits; this is not an unseen-site test.",
                        "Original teammate test cases and below-threshold event flags remain unchanged.",
                        "Test results were previously observed and group split used label-distribution information."],
        "note": "Verification only; no model training, inference, threshold fitting, or test metrics."
    }
    with out.open("x", encoding="utf-8") as file:
        json.dump(output, file, indent=2, ensure_ascii=False, allow_nan=False)
        file.write("\n")
    print(f"Verification passed; report: {out}")


if __name__ == "__main__":
    main()
