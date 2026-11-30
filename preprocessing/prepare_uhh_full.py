"""Prepare full clean UHH M1/M2 manifests, preserving the team's test cases.

This step reads annotations and metadata, but does not generate spectrograms,
train models, fit normalization, or evaluate test predictions. It reuses the
already-verified sampled UHH data and identifies missing single/empty features.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import shutil

from .prepare_birdset_m2 import digest, index_events, read_csv


def read_jsonl(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def write_jsonl(path, rows):
    with path.open("x", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    project, source, output = args.project.resolve(), args.source.resolve(), args.output.resolve()
    team = project / "cs230-birdset/UHH"
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite a nonempty output directory: {output}")
    source_audit_path = source / "manifests/audit.json"
    audit = json.loads(source_audit_path.read_text(encoding="utf-8"))
    source_verification_path = source / "verification.json"
    verification = json.loads(source_verification_path.read_text(encoding="utf-8"))
    require(audit["dataset"] == "UHH" and audit["test_unchanged"] and verification["status"] == "passed",
            "Expected the previously verified UHH dataset")
    team_paths = {name: team / f"uhh_{name}.csv" for name in ("index", "labels", "m1_train", "dev", "test")}
    team_paths["species"] = team / "species_split.json"
    for key, path in team_paths.items():
        require(digest(path) == audit["input_hashes_sha256"][key], f"Team input changed since audit: {path}")
    known = audit["known_species"]
    groups = {key: set(audit["species_splits"][key]) for key in ("train", "dev", "test")}
    all_unknown = set.union(*groups.values())
    source_paths = {split: source / "manifests" / f"{split}.jsonl" for split in ("train", "val", "test")}
    for split, path in source_paths.items():
        require(digest(path) == verification["manifest_sha256"][split], f"Source {split} changed after verification")
    old_train, val, test = (read_jsonl(source_paths[name]) for name in ("train", "val", "test"))
    old_map = {r["clip_id"]: r for r in old_train}
    require(len(old_map) == len(old_train), "Duplicate clip IDs in audited training source")
    index_rows = read_csv(team_paths["index"])
    index = {r["clip_id"]: r for r in index_rows}
    require(len(index) == len(index_rows), "Duplicate IDs in teammate index")
    label_rows = read_csv(team_paths["labels"])
    train_rows = [row for row in label_rows if row["split"] == "train"]
    require(len({r["clip_id"] for r in train_rows}) == len(train_rows), "Duplicate training IDs in teammate labels")
    events, event_report = index_events(project, groups["dev"] | groups["test"])

    full, excluded = [], []
    for row in train_rows:
        original = index[row["clip_id"]]
        require(original["keep"] == "1" and original["split"] == "train", f"Bad source split/keep: {row['clip_id']}")
        filename, clip_index = original["file"], int(original["clip_idx"])
        bad = events.get((filename, clip_index), set())
        if bad:
            excluded.append({"clip_id": row["clip_id"], "case": row["eval_type"],
                             "foreign_species": sorted(bad),
                             "reason": "dev/test unknown annotation overlaps by any positive duration"})
            continue
        species = [s for s in known + sorted(all_unknown) if original.get(s) == "1"]
        require(len(species) == int(row["n_species"]), f"Species count mismatch: {row['clip_id']}")
        require(not (set(species) & (groups["dev"] | groups["test"])), f"Foreign labelled species: {row['clip_id']}")
        labels = [int(row[s]) for s in known] + [int(row["unknown"])]
        require(labels == [int(k in species) for k in known] + [int(bool(set(species) & groups["train"]))],
                f"Labels inconsistent with annotated species: {row['clip_id']}")
        if row["clip_id"] in old_map:
            item = old_map[row["clip_id"]]
            require(item["species_codes"] == species and item["labels"] == labels and item["recording_id"] == filename
                    and item["case"] == row["eval_type"] and item["species_count"] == int(row["n_species"]),
                    f"Prior manifest disagrees: {row['clip_id']}")
        else:
            require(int(row["n_species"]) <= 1, f"Previously verified multi-species feature missing: {row['clip_id']}")
            item = {"clip_id": row["clip_id"], "split": "train", "site_id": original["site"],
                    "recording_id": filename, "session_id": original["session"],
                    "start_s": float(original["start_s"]), "end_s": float(original["end_s"]),
                    "case": row["eval_type"], "species_count": int(row["n_species"]),
                    "species_codes": species, "labels": labels,
                    "feature": {"kind": "npy", "path": str(output / "additional_features" / f"{row['clip_id']}.npy")},
                    "source_pool": "full_single_empty"}
        full.append(item)
    full.sort(key=lambda row: row["clip_id"])
    m1 = [row for row in full if row["species_count"] <= 1]
    require(len(full) == 26424 and len(m1) == 18820 and len(excluded) == 14,
            f"Unexpected cleaned counts: full={len(full)}, M1={len(m1)}, excluded={len(excluded)}")
    require({r["clip_id"] for r in old_train} <= {r["clip_id"] for r in full},
            "Previously verified M2 subset is not contained in full training")
    for key in ("recording_id", "session_id"):
        subsets = [{r[key] for r in subset} for subset in (full, val, test)]
        require(all(not subsets[i] & subsets[j] for i in range(3) for j in range(i + 1, 3)),
                f"{key} overlaps across train/val/test")
    dup_path = source / "audio_duplicate_audit.json"
    dup = json.loads(dup_path.read_text(encoding="utf-8"))
    require(dup["cross_split_exact_duplicate_group_count"] == 0, "Known exact duplicate audio across splits")
    audited_rec = {(r["recording_id"], r["split"]) for r in dup["records"]}
    current_rec = {(r["recording_id"], r["split"]) for subset in (full, val, test) for r in subset}
    require(audited_rec == current_rec, "Audio duplicate audit does not cover exactly the full manifests")
    for name in ("M1", "M2", "shared", "additional_features"):
        (output / name).mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "M1/train.jsonl", m1)
    write_jsonl(output / "M2/train.jsonl", full)
    write_jsonl(output / "excluded_foreign_unknown.jsonl", excluded)
    for split in ("val", "test"):
        shutil.copyfile(source_paths[split], output / "shared" / f"{split}.jsonl")
        require(digest(output / "shared" / f"{split}.jsonl") == digest(source_paths[split]), f"{split} copy changed")
    missing = [r for r in full if r["source_pool"] == "full_single_empty" and not Path(r["feature"]["path"]).exists()]
    counts = {name: {"clips": len(rows), "cases": dict(Counter(r["case"] for r in rows)),
                     "source_pools": dict(Counter(r["source_pool"] for r in rows)),
                     "recordings": len({r["recording_id"] for r in rows}),
                     "sessions": len({r["session_id"] for r in rows})}
              for name, rows in (("M1", m1), ("M2", full), ("val", val), ("test", test))}
    report = {
        "dataset": "UHH", "description": "Full clean UHH M1/M2; test cases retained from teammate.",
        "source": str(source), "source_audit_sha256": digest(source_audit_path),
        "source_verification_sha256": digest(source_verification_path),
        "input_hashes_sha256": {name: digest(path) for name, path in team_paths.items()},
        "original_annotation_sha256": digest(project / "UHH/annotations.csv"),
        "known_species": known, "species_splits": {k: sorted(v) for k, v in groups.items()},
        "counts": counts, "team_train_count": len(train_rows), "excluded_count": len(excluded),
        "excluded_cases": dict(Counter(row["case"] for row in excluded)),
        "event_audit": event_report, "expected_new_features": len(missing),
        "shared_val_sha256": digest(output / "shared/val.jsonl"),
        "shared_test_sha256": digest(output / "shared/test.jsonl"),
        "train_manifest_sha256": {"M1": digest(output / "M1/train.jsonl"), "M2": digest(output / "M2/train.jsonl")},
        "duplicate_audio_audit": str(dup_path), "duplicate_audio_audit_sha256": digest(dup_path),
        "limitations": ["Metadata verified; new single/empty spectrograms still need generation and full feature verification.",
                        "Train-only normalization still needs to be computed and verified before training.",
                        "Original labels may miss birds; strict zero-duration-overlap filtering cannot rule out unannotated audio.",
                        "Exact FLAC-byte hashes cannot detect partial overlaps or different encodings of the same audio.",
                        "Locations are shared across splits; this is not unseen-site evaluation.",
                        "Original teammate test cases retained, including short below-threshold event flags, and have already been inspected.",
                        "Teammate split construction used overall label-distribution information."]}
    (output / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"M1_train": len(m1), "M2_train": len(full), "val": len(val), "test": len(test),
                      "excluded": len(excluded), "new_features_pending": len(missing),
                      "test_unchanged": True}, indent=2))


if __name__ == "__main__":
    main()
