"""Verify the prepared M2 data, without training or evaluating a model.

This checks generated manifests against the teammate's committed CSVs and
audits, loads every referenced spectrogram, and verifies train-only
normalization provenance. It does not prove the absence of unannotated calls
or acoustic duplicates which are not byte-identical full recordings.
"""
import argparse
import collections
import csv
import json
from pathlib import Path

from dataset import FeatureReader, file_sha256, load_norm_stats, read_manifest


def require(condition, message):
    if not condition:
        raise ValueError(message)


def csv_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def unique_ids(rows, label):
    indexed = {}
    for row in rows:
        cid = row["clip_id"]
        require(cid not in indexed, f"duplicate clip_id {cid!r} in {label}")
        indexed[cid] = row
    return indexed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", required=True, help="Prepared intermediate UHH directory")
    parser.add_argument("--team-root", required=True, help="The cs230-birdset directory")
    args = parser.parse_args()
    root = Path(args.dataset_dir).expanduser().resolve()
    team_root = Path(args.team_root).expanduser().resolve()
    team = team_root / "UHH"
    manifests = root / "manifests"
    output = root / "verification.json"
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    audit_path = manifests / "audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    species = json.loads((team / "species_split.json").read_text(encoding="utf-8"))
    known = species["known"]
    unknown = {"train": set(species["train_unknown"]), "val": set(species["dev_unknown"]),
               "test": set(species["test_unknown"])}
    require(audit["dataset"] == "UHH" and audit["known_species"] == known, "species audit does not match teammate configuration")
    for split, audit_name in (("train", "train"), ("val", "dev"), ("test", "test")):
        require(set(audit["species_splits"][audit_name]) == unknown[split], f"{split} species split changed")
    all_groups = [set(known)] + list(unknown.values())
    require(all(not group.intersection(other) for i, group in enumerate(all_groups) for other in all_groups[i + 1:]),
            "known and unknown species groups overlap")

    sources = {"index": team / "uhh_index.csv", "labels": team / "uhh_labels.csv",
               "m1_train": team / "uhh_m1_train.csv", "dev": team / "uhh_dev.csv",
               "test": team / "uhh_test.csv", "species": team / "species_split.json"}
    for key, path in sources.items():
        require(audit["input_hashes_sha256"][key] == file_sha256(path), f"teammate input changed since audit: {path}")
    index = unique_ids(csv_rows(sources["index"]), "teammate index")
    expected_test = unique_ids(csv_rows(sources["test"]), "teammate test")
    rows = {split: read_manifest(manifests / f"{split}.jsonl", expected_split=split)
            for split in ("train", "val", "test")}
    by_id = {split: unique_ids(data, split) for split, data in rows.items()}
    require(set(by_id["test"]) == set(expected_test), "test clip IDs differ from teammate test set")

    seen = set()
    recording_split, session_split = {}, {}
    site_sets, source_pools = {}, {}
    for split in ("train", "val", "test"):
        cases = collections.Counter()
        pools = collections.Counter()
        site_sets[split] = set()
        for row in rows[split]:
            cid = row["clip_id"]
            require(cid not in seen, f"clip appears in multiple splits: {cid}")
            seen.add(cid)
            require(cid in index, f"clip missing from teammate index: {cid}")
            original = index[cid]
            original_split = "dev" if split == "val" else split
            require(original["split"] == original_split and original["keep"] == "1", f"split/keep mismatch: {cid}")
            require(row["recording_id"] == original["file"] and row["site_id"] == original["site"], f"recording/site mismatch: {cid}")
            require(str(row["session_id"]) == original["session"], f"session mismatch: {cid}")
            for label, val, mapping in (("recording", row["recording_id"], recording_split),
                                        ("session", row.get("session_id", ""), session_split)):
                require(bool(val), f"missing {label}: {cid}")
                require(val not in mapping or mapping[val] == split, f"{label} crosses splits: {val}")
                mapping[val] = split
            present = row["species_codes"]
            require(len(set(present)) == len(present) == row["species_count"], f"species count mismatch: {cid}")
            require(set(present).issubset(set(known) | unknown[split]), f"foreign unknown species in {split}: {cid}")
            require(all(original.get(code) == "1" for code in present), f"species do not match teammate index: {cid}")
            expected_labels = [int(s in present) for s in known] + [int(bool(set(present) & unknown[split]))]
            require(row["labels"] == expected_labels, f"target labels disagree with species: {cid}")
            require(int(original["n_species"]) == len(present), f"index species count mismatch: {cid}")
            require([int(original[k]) for k in known] + [int(original["unknown"])] == row["labels"],
                    f"labels disagree with teammate index: {cid}")
            case = row["case"]
            require(case in {"E1", "E2", "E3", "E4", "empty"}, f"unknown case: {cid}")
            site_sets[split].add(row["site_id"])
            cases[case] += 1
            pools[row["source_pool"]] += 1
            if split == "test":
                source = expected_test[cid]
                require(source["eval_type"] == case, f"test case differs: {cid}")
                require([int(source[k]) for k in known] + [int(source["unknown"])] == row["labels"],
                        f"test target differs: {cid}")
                require(int(source["n_species"]) == row["species_count"], f"test species count differs: {cid}")
        require(len(rows[split]) == audit["counts"][split]["clips"], f"audit count differs: {split}")
        require(dict(cases) == audit["counts"][split]["cases"], f"audit case counts differ: {split}")
        require(dict(pools) == audit["counts"][split]["source_pools"], f"audit source-pool counts differ: {split}")
        source_pools[split] = dict(pools)

    stats_path = root / "train_norm.json"
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    train_manifest = manifests / "train.jsonl"
    load_norm_stats(stats_path, train_manifest)
    require(stats["num_clips"] == len(rows["train"]), "training normalization count differs from training manifest")
    require(stats["num_frames_per_band"] == len(rows["train"]) * 500, "normalization frame count differs")

    dup_path = root / "audio_duplicate_audit.json"
    dup = json.loads(dup_path.read_text(encoding="utf-8"))
    require(dup["cross_split_exact_duplicate_group_count"] == len(dup["cross_split_exact_duplicate_groups"]),
            "duplicate audit count is inconsistent")
    require(dup["cross_split_exact_duplicate_group_count"] == 0, "exact duplicate recordings appear across splits")
    checked = {item["recording_id"]: item["split"] for item in dup["records"]}
    require(len(checked) == dup["recordings_checked"] and checked == recording_split,
            "duplicate report does not cover exactly the manifest recordings")
    require(dup["method"] == "SHA-256 of exact source FLAC file bytes", "unexpected duplicate audit method")

    reader = FeatureReader()
    try:
        for split in ("train", "val", "test"):
            for i, row in enumerate(rows[split], 1):
                reader.load(row["feature"], row["clip_id"])
                if i % 3000 == 0:
                    print(f"Verified {split}: {i}/{len(rows[split])} features", flush=True)
    finally:
        reader.close()

    report = {
        "status": "passed", "dataset": "UHH", "team_root": str(team_root),
        "test_exact_match": {"clip_ids_cases_known_and_unknown_labels": True, "count": len(rows["test"])},
        "counts": {split: len(data) for split, data in rows.items()},
        "source_pools": source_pools, "all_features_readable_correct_shape_and_finite": True,
        "feature_shape": [128, 500], "manifest_sha256": {split: file_sha256(manifests / f"{split}.jsonl") for split in rows},
        "team_input_hashes_match_preparation_audit": True,
        "disjoint_recordings": True, "disjoint_sessions": True,
        "known_and_unknown_species_groups_disjoint": True,
        "shared_site_counts": {f"{a}_{b}": len(site_sets[a] & site_sets[b]) for a, b in (("train", "val"), ("train", "test"), ("val", "test"))},
        "normalization_source": {"split": "train", "train_manifest_sha256": stats["manifest_sha256"], "num_clips": stats["num_clips"]},
        "exact_recording_duplicate_audit": {"path": str(dup_path), "sha256": file_sha256(dup_path),
                                            "method": dup["method"], "recordings_checked": dup["recordings_checked"],
                                            "cross_split_duplicate_groups": dup["cross_split_exact_duplicate_group_count"]},
        "limitations": ["Validation does not prove that manually unannotated sounds are absent.",
                        "Exact full-file FLAC byte hashes cannot exclude overlapping excerpts, near-duplicates or matching audio with different encodings.",
                        "Shared sites mean this split does not measure generalization to unseen sites.",
                        "Teammate test cases use the original overlap threshold; short foreign-species test events remain as in the original.",
                        "The teammate's split was designed with label-distribution information; no modeling or test evaluation was performed here."]
    }
    with output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(f"Verification passed; report: {output}")


if __name__ == "__main__":
    main()
