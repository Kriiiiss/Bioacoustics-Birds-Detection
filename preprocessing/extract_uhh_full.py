"""Generate missing UHH full-M1 single/empty training features.

Use the team's log-mel recipe. Only `full_single_empty` training rows of the
provided manifest are considered. Existing feature files are checked, never
overwritten. Source audio can be a FLAC directory or official ZIP, which is
extracted one recording at a time. Run a limited CPU smoke check first.
"""
from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .extract_birdset_m2 import (
    CLIP_SAMPLES, FB, HOP, N_FFT, N_FRAMES, SR, WINDOW,
    atomic_save, ffmpeg_decode, flac_info, output_is_valid,
)


def spectrogram(signals: np.ndarray, device: torch.device) -> np.ndarray:
    """Mirror teammate's STFT/mel/log processing; outputs unnormalized float16."""
    inputs = torch.from_numpy(signals).to(device)
    with torch.inference_mode():
        spec = torch.stft(inputs, N_FFT, HOP, window=WINDOW.to(device),
                          center=True, return_complex=True)
        mel = torch.matmul(FB.to(device), spec.abs() ** 2)
        return torch.log(mel + 1e-6)[..., :N_FRAMES].cpu().numpy().astype(np.float16)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", required=True, help="full UHH M1 train.jsonl")
    ap.add_argument("--audio-source", required=True, help="raw FLAC directory or official ZIP")
    ap.add_argument("--ffmpeg", required=True, help="path to executable FFmpeg")
    ap.add_argument("--report", required=True, help="new JSON path; partial status is recorded on failure")
    ap.add_argument("--temporary-dir", help="temporary extraction location when source is ZIP")
    ap.add_argument("--limit-recordings", type=int, help="limit number of raw recordings for smoke test")
    ap.add_argument("--recording", help="limit to exactly this recording filename")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--cpu-threads", type=int, default=1)
    ap.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    args = ap.parse_args()
    if args.batch_size < 1 or args.cpu_threads < 1 or (args.limit_recordings is not None and args.limit_recordings < 1):
        ap.error("batch-size, cpu-threads and limit-recordings must be positive")
    report = Path(args.report)
    if report.exists():
        raise FileExistsError(f"report already exists: {report}")
    ffmpeg = Path(args.ffmpeg)
    if not ffmpeg.is_file():
        raise FileNotFoundError(f"FFmpeg not found: {ffmpeg}")
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable; use --device cpu")
    device = torch.device(args.device)
    torch.set_num_threads(args.cpu_threads)

    groups = defaultdict(list)
    checked, seen = 0, set()
    with open(args.manifest, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            row = json.loads(line)
            if row.get("source_pool") != "full_single_empty":
                continue
            feature = row.get("feature", {})
            if row.get("split") != "train" or feature.get("kind") != "npy":
                raise ValueError(f"line {line_no}: full_single_empty must be a training npy row")
            rec = row["recording_id"]
            if Path(rec).name != rec or not rec.endswith(".flac"):
                raise ValueError(f"line {line_no}: invalid recording ID")
            output = Path(feature["path"])
            if output.name != row["clip_id"] + ".npy" or output in seen:
                raise ValueError(f"line {line_no}: invalid or duplicate output path")
            seen.add(output)
            start, end = float(row["start_s"]), float(row["end_s"])
            if start < 0 or abs(end - start - 5) > 1e-8 or abs(start * SR - round(start * SR)) > 1e-6:
                raise ValueError(f"line {line_no}: expected a 5-second clip at a valid sample offset")
            if output.exists():
                if not output_is_valid(output):
                    raise ValueError(f"existing output invalid; refusing to overwrite: {output}")
                checked += 1
            else:
                groups[rec].append((output, round(start * SR)))
    if args.recording:
        if args.recording not in groups:
            raise ValueError(f"recording has no missing requested features: {args.recording}")
        groups = {args.recording: groups[args.recording]}
    names = sorted(groups)
    if args.limit_recordings is not None:
        names = names[:args.limit_recordings]

    source = Path(args.audio_source)
    is_zip = source.is_file() and zipfile.is_zipfile(source)
    if not is_zip and not source.is_dir():
        raise ValueError(f"audio source must be a FLAC directory or complete ZIP: {source}")
    archive = zipfile.ZipFile(source) if is_zip else None
    done = []
    current = None
    details = {"status": "running", "manifest": str(Path(args.manifest).resolve()),
               "audio_source": str(source.resolve()), "ffmpeg": str(ffmpeg.resolve()),
               "device": str(device), "source_pool": "full_single_empty", "already_valid": checked,
               "limit_recordings": args.limit_recordings, "recording_filter": args.recording,
               "recordings": done}
    report.parent.mkdir(parents=True, exist_ok=True)
    try:
        index = {}
        members = archive.infolist() if archive else source.rglob("*.flac")
        for item in members:
            filename = item.filename if archive else str(item)
            basename = Path(filename).name
            if basename not in groups:
                continue
            if basename in index:
                raise ValueError(f"duplicate raw FLAC filename: {basename}")
            index[basename] = item
        missing = [name for name in names if name not in index]
        if missing:
            raise ValueError(f"missing {len(missing)} requested raw recordings, first: {missing[:3]}")
        with tempfile.TemporaryDirectory(prefix="uhh-full-", dir=args.temporary_dir) as temp:
            for name in names:
                current = name
                if archive:
                    path = Path(temp) / name
                    with archive.open(index[name]) as src, path.open("wb") as dst:
                        shutil.copyfileobj(src, dst, 1024 * 1024)
                else:
                    path = index[name]
                try:
                    frames = flac_info(path)
                    audio = ffmpeg_decode(ffmpeg, path, frames)
                    if not np.isfinite(audio).all():
                        raise ValueError(f"{name}: non-finite decoded audio")
                    clips = groups[name]
                    for first in range(0, len(clips), args.batch_size):
                        batch = clips[first:first + args.batch_size]
                        if any(start + CLIP_SAMPLES > frames for _, start in batch):
                            raise ValueError(f"{name}: requested clip extends beyond recording")
                        signals = np.stack([audio[start:start + CLIP_SAMPLES] for _, start in batch])
                        values = spectrogram(signals, device)
                        for (output, _), mel in zip(batch, values):
                            atomic_save(output, mel)
                    done.append({"recording_id": name, "features_created": len(clips), "frames": frames})
                    print(f"{len(done)}/{len(names)} {name}: {len(clips)} features", flush=True)
                finally:
                    if archive:
                        path.unlink(missing_ok=True)
        details["status"] = "complete"
    except Exception as exc:
        details.update(status="failed", failed_recording=current, error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        details["features_created"] = sum(r["features_created"] for r in done)
        report.write_text(json.dumps(details, indent=2) + "\n", encoding="utf-8")
        if archive:
            archive.close()
    print(f"Wrote report: {report}")


if __name__ == "__main__":
    main()
