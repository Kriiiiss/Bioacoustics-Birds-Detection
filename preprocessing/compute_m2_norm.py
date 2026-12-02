"""Compute per-band mean and standard deviation from a training manifest."""
import argparse
import json
from pathlib import Path

import numpy as np

from dataset import FeatureReader, file_sha256, read_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-manifest", required=True, help="JSONL containing train rows only")
    parser.add_argument("--output", required=True, help="New JSON file (never overwritten)")
    parser.add_argument("--min-std", type=float, default=1e-6,
                        help="Floor near-constant mel bands for stable normalization")
    args = parser.parse_args()
    if not np.isfinite(args.min_std) or args.min_std <= 0:
        raise ValueError("--min-std must be finite and positive")
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    rows = read_manifest(args.train_manifest, expected_split="train")
    reader = FeatureReader()
    total, squared = np.zeros(128, dtype=np.float64), np.zeros(128, dtype=np.float64)
    frames = 0
    try:
        for index, row in enumerate(rows, start=1):
            feature = reader.load(row["feature"], row["clip_id"]).astype(np.float64)
            total += feature.sum(axis=1)
            squared += np.square(feature).sum(axis=1)
            frames += feature.shape[1]
            if index % 1000 == 0:
                print(f"{index}/{len(rows)} training clips", flush=True)
    finally:
        reader.close()
    mean = total / frames
    variance = np.maximum(squared / frames - np.square(mean), 0.0)
    raw_std = np.sqrt(variance)
    low_std = np.flatnonzero(raw_std < args.min_std).tolist()
    std = np.maximum(raw_std, args.min_std)
    result = {
        "source_split": "train", "train_manifest": str(Path(args.train_manifest).resolve()),
        "manifest_sha256": file_sha256(args.train_manifest), "num_clips": len(rows),
        "num_frames_per_band": frames, "min_std": args.min_std, "floored_band_indices": low_std,
        "band_mean": mean.tolist(), "band_std": std.tolist(),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(f"Saved training-only normalization for {len(rows)} clips: {output}")


if __name__ == "__main__":
    main()
