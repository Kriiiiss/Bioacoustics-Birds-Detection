"""Build the audited intermediate UHH manifests and preserve the fixed test cases.

The script reads metadata only: ZIP member lists are inspected but no audio or
spectrograms are loaded. It preserves the team's complete test set, and filters
training/validation clips if a foreign unknown-species annotation overlaps any
part of the window. Records are references, not generated audio features.
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import math
from pathlib import Path
import zipfile


def read_csv(path: Path, delimiter: str = ",") -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file, delimiter=delimiter))


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def index_events(project: Path, unknown: set[str]):
    """Map (original filename, 5-second clip index) to unknown species.

    Use original annotations, including events excluded in teammate cleaning,
    to avoid missing leakage at segment boundaries. Intervals are half-open.
    """
    events = collections.defaultdict(set)
    audit = {"source_files": 0, "foreign_events": 0, "invalid_intervals": 0}

    def add(filename, species, start, end):
        if species not in unknown:
            return
        start, end = float(start), float(end)
        if not math.isfinite(start) or not math.isfinite(end) or end <= start:
            audit["invalid_intervals"] += 1
            return
        audit["foreign_events"] += 1
        first = max(0, math.floor(start / 5))
        last = math.ceil(end / 5) - 1
        for window in range(first, last + 1):
            if min(end, 5 * (window + 1)) > max(start, 5 * window):
                events[(filename, window)].add(species)

    source = project / "UHH" / "annotations.csv"
    audit["source_files"] = 1
    for row in read_csv(source):
        add(row["Filename"].strip(), row["Species eBird Code"].strip(), row["Start Time (s)"], row["End Time (s)"])
    return events, audit


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project", type=Path, required=True, help="Working directory containing the UHH inputs")
    p.add_argument("--output", type=Path, required=True, help="New output directory, outside all repositories")
    p.add_argument("--multi-features", type=Path, required=True, help="Future directory for additional M2 .npy features")
    args = p.parse_args()
    project = args.project.resolve()
    team = project / "cs230-birdset/UHH"
    paths = {n: team / f"uhh_{n}.csv" for n in ("index", "labels", "m1_train", "dev", "test")}
    paths["species"] = team / "species_split.json"
    archive_matches = list(project.glob("UHH_mels_m1*.zip"))
    if len(archive_matches) != 1:
        raise ValueError(f"Expected exactly one UHH_mels_m1*.zip in {project}")
    archive = archive_matches[0].resolve()
    with paths["species"].open(encoding="utf-8") as f:
        config = json.load(f)
    known = config["known"]
    groups = {s: set(config[f"{s}_unknown"]) for s in ("train", "dev", "test")}
    sets = [set(known), *groups.values()]
    if len(known) != len(set(known)) or any(sets[i] & sets[j] for i in range(4) for j in range(i + 1, 4)):
        raise ValueError("Species groups must be internally unique and mutually disjoint")
    all_unknown = set.union(*groups.values())
    events, event_report = index_events(project, all_unknown)

    index_rows = read_csv(paths["index"])
    index = {r["clip_id"]: r for r in index_rows}
    if len(index) != len(index_rows):
        raise ValueError("Duplicate clip_id in teammate index")
    m1_rows, dev_rows, test_rows, label_rows = (read_csv(paths[n]) for n in ("m1_train", "dev", "test", "labels"))
    for label, rows in (("m1_train", m1_rows), ("dev", dev_rows), ("test", test_rows), ("labels", label_rows)):
        if len({r["clip_id"] for r in rows}) != len(rows):
            raise ValueError(f"Duplicate ID in {label}")
    label_map = {r["clip_id"]: r for r in label_rows}
    if set(label_map) != {r["clip_id"] for r in index_rows if r["keep"] == "1"}:
        raise ValueError("Team labels and kept index IDs differ")
    for row in m1_rows + dev_rows + test_rows:
        indexed = index[row["clip_id"]]
        expected = label_map[row["clip_id"]]
        for k in ("split", "unknown", "n_species", "eval_type", *known):
            if row[k] != expected[k]:
                raise ValueError(f"{row['clip_id']} mismatch for {k}: {row[k]!r} vs {expected[k]!r}")
        if indexed["keep"] != "1":
            raise ValueError(f"{row['clip_id']} not kept")

    with zipfile.ZipFile(archive) as zf:
        all_members = [x.filename for x in zf.infolist() if not x.is_dir() and x.filename.endswith(".npy")]
    member_by_id = {Path(m).stem: m for m in all_members}
    if len(member_by_id) != len(all_members):
        raise ValueError("Duplicate spectrogram IDs in ZIP")
    required = {r["clip_id"] for r in m1_rows + dev_rows + test_rows}
    missing = required - set(member_by_id)
    if missing:
        raise ValueError(f"M1 ZIP missing {len(missing)} files; first: {sorted(missing)[:3]}")
    multi = [r for r in label_rows if r["split"] == "train" and int(r["n_species"]) > 1]
    candidates = [(r, "m1") for r in m1_rows] + [(r, "additional_multi") for r in multi]
    candidates += [(r, "dev") for r in dev_rows] + [(r, "test") for r in test_rows]
    if len({r["clip_id"] for r, _ in candidates}) != len(candidates):
        raise ValueError("Clip appears in more than one selected pool")

    outputs = {"train": [], "val": [], "test": []}
    excluded = []
    issues = collections.Counter()
    group_split, recording_split = {}, {}
    site_sets = collections.defaultdict(set)
    for row, origin in candidates:
        original = index[row["clip_id"]]
        split = row["split"]
        if split not in ("train", "dev", "test"):
            raise ValueError(f"Unknown split: {split}")
        filename = original["file"]
        group = original["session"]
        for key, mapping in ((group, group_split), (filename, recording_split)):
            if key in mapping and mapping[key] != split:
                raise ValueError(f"recording/session assigned to multiple splits: {key}")
            mapping[key] = split
        site_sets[split].add(original["site"])
        foreign = events.get((filename, int(original["clip_idx"])), set()) - groups[split]
        if foreign:
            issues[f"{split}_foreign_unknown_any_positive_overlap"] += 1
            if split != "test":
                excluded.append({"clip_id": row["clip_id"], "split": split,
                                 "case": row["eval_type"], "foreign_species": sorted(foreign),
                                 "reason": "foreign unknown species overlaps by >0 seconds"})
                continue
        species = [s for s in known + sorted(all_unknown) if original.get(s) == "1"]
        if len(species) != int(row["n_species"]):
            raise ValueError(f"{row['clip_id']}: species count doesn't agree with full index")
        targets = [int(row[k]) for k in known] + [int(row["unknown"])]
        if targets != [int(k in species) for k in known] + [int(bool(set(species) & groups[split]))]:
            raise ValueError(f"{row['clip_id']}: label inconsistent with index and species split")
        if set(species) & (all_unknown - groups[split]):
            raise ValueError(f"{row['clip_id']}: retained foreign unknown above team label threshold")
        cid = row["clip_id"]
        feature = ({"kind": "zip", "path": str(archive), "member": member_by_id[cid]} if origin != "additional_multi"
                   else {"kind": "npy", "path": str((args.multi_features.resolve() / f"{cid}.npy"))})
        normalized_split = "val" if split == "dev" else split
        outputs[normalized_split].append({"clip_id": cid, "split": normalized_split,
            "site_id": original["site"], "recording_id": filename,
            "session_id": original.get("session", ""), "start_s": float(original["start_s"]),
            "end_s": float(original["end_s"]), "case": row["eval_type"],
            "species_count": int(row["n_species"]), "species_codes": species, "labels": targets,
            "feature": feature, "source_pool": origin})

    if {r["clip_id"] for r in outputs["test"]} != {r["clip_id"] for r in test_rows}:
        raise ValueError("Test set must remain exactly the teammate's test set")
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite nonempty {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)
    for split, data in outputs.items():
        with (args.output / f"{split}.jsonl").open("w", encoding="utf-8") as f:
            for row in data:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (args.output / "excluded_foreign_unknown.jsonl").open("w", encoding="utf-8") as f:
        for row in excluded:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    counts = {}
    for split, data in outputs.items():
        counts[split] = {"clips": len(data), "cases": dict(collections.Counter(r["case"] for r in data)),
                         "source_pools": dict(collections.Counter(r["source_pool"] for r in data)),
                         "recordings": len({r["recording_id"] for r in data}),
                         "sites": len({r["site_id"] for r in data})}
    report = {"dataset": "UHH", "known_species": known,
        "species_splits": {s: sorted(v) for s, v in groups.items()},
        "input_hashes_sha256": {n: digest(path) for n, path in paths.items()},
        "existing_feature_archive": str(archive), "existing_zip_members": len(all_members),
        "event_audit": event_report, "foreign_unknown_overlap_counts": dict(issues),
        "removed_by_split": dict(collections.Counter(r["split"] for r in excluded)),
        "counts": counts, "shared_sites": {f"{a}_{b}": sorted(site_sets[a] & site_sets[b])
             for a, b in (("train", "dev"), ("train", "test"), ("dev", "test"))},
        "test_unchanged": True,
        "limitations": ["Known annotations may be incomplete; silence cannot be proven from labels.",
            "Teammate test labels and cases kept unchanged; short foreign events in test are counted, not removed.",
            "Site IDs can occur in multiple partitions: cannot claim unseen-site evaluation.",
            "Short foreign training events were identified using annotations; unannotated sounds cannot be ruled out.",
            "Recompute normalization on allowed training input only before model training; existing stats predate filtering.",
            "Audio duplication beyond recording/session ID has not been checked.",
            "Raw features referenced but not checked or produced by this script."]}
    (args.output / "audit.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"dataset": "UHH", "counts": counts, "overlap_audit": dict(issues),
                      "excluded": report["removed_by_split"], "test_unchanged": True}, indent=2))


if __name__ == "__main__":
    main()
