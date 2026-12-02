"""Find exact-byte duplicate source recordings across M2 partitions.

Only metadata needed for source IDs and splits is read from manifests. Audio
files are streamed, never extracted or decoded. A clean report does not rule
out different encodings of the same waveform, overlapping time ranges, or
unannotated sounds.
"""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path
from zipfile import ZipFile, is_zipfile


def hash_stream(stream):
    digest = hashlib.sha256()
    size = 0
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(block)
        size += len(block)
    return digest.hexdigest(), size


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-dir", type=Path, required=True)
    parser.add_argument("--audio-source", type=Path, required=True, help="FLAC directory or complete ZIP")
    parser.add_argument("--output", type=Path, required=True, help="New report file, never overwritten")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite existing report: {args.output}")

    recording_split = {}
    for split in ("train", "val", "test"):
        path = args.manifest_dir / f"{split}.jsonl"
        with path.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("split") != split:
                    raise ValueError(f"{path}:{line_number}: wrong split")
                name = row.get("recording_id")
                if not isinstance(name, str) or not name or Path(name).name != name or not name.lower().endswith(".flac"):
                    raise ValueError(f"{path}:{line_number}: invalid recording_id")
                previous = recording_split.setdefault(name, split)
                if previous != split:
                    raise ValueError(f"recording {name} occurs in {previous} and {split}")
    if not recording_split:
        raise ValueError("No recordings found in manifests")

    with ExitStack() as stack:
        source = args.audio_source
        if source.is_dir():
            entries = ((path.name, path) for path in source.rglob("*") if path.is_file() and path.suffix.lower() == ".flac")
            opener = lambda entry: entry.open("rb")
            source_type = "directory"
        elif source.is_file() and is_zipfile(source):
            archive = stack.enter_context(ZipFile(source))
            entries = ((Path(info.filename).name, info) for info in archive.infolist() if not info.is_dir() and info.filename.lower().endswith(".flac"))
            opener = lambda entry: archive.open(entry, "r")
            source_type = "zip"
        else:
            raise ValueError(f"Audio source must be an existing directory or completed ZIP: {source}")

        files = {}
        for name, entry in entries:
            if name not in recording_split:
                continue
            if name in files:
                raise ValueError(f"Duplicate filename in audio source: {name}")
            files[name] = entry
        missing = set(recording_split) - set(files)
        if missing:
            raise FileNotFoundError(f"{len(missing)} recordings missing from source; first: {sorted(missing)[:5]}")

        digests = defaultdict(list)
        records = []
        for i, name in enumerate(sorted(recording_split), 1):
            with opener(files[name]) as stream:
                sha256, size = hash_stream(stream)
            split = recording_split[name]
            item = {"recording_id": name, "split": split, "sha256": sha256, "bytes": size}
            records.append(item)
            digests[sha256].append(item)
            if i % 100 == 0:
                print(f"Hashed {i}/{len(recording_split)} recordings", flush=True)

    cross_split = []
    for sha256, items in sorted(digests.items()):
        if len({item["split"] for item in items}) > 1:
            cross_split.append({"sha256": sha256, "recordings": [{"recording_id": x["recording_id"], "split": x["split"]} for x in items]})
    report = {
        "method": "SHA-256 of exact source FLAC file bytes",
        "audio_source": str(args.audio_source.resolve()), "source_type": source_type,
        "manifest_dir": str(args.manifest_dir.resolve()),
        "recordings_checked": len(records), "recordings_by_split": dict(Counter(recording_split.values())),
        "cross_split_exact_duplicate_groups": cross_split,
        "cross_split_exact_duplicate_group_count": len(cross_split),
        "records": records,
        "limitations": ["Exact-byte matching does not detect the same waveform in different encodings or partly overlapping recordings.",
                        "This audit does not determine whether annotations omit sounds or whether sites overlap."],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"Checked {len(records)} source recordings; cross-split exact duplicate groups: {len(cross_split)}; report: {args.output}")


if __name__ == "__main__":
    main()
