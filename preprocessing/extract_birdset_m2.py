"""Extract additional M2 training spectrograms using the team's preprocessing.

Only rows marked `source_pool=additional_multi` are processed. FLACs are read
from a directory or extracted one at a time from an existing source ZIP. All
other features, including the team's original evaluation cases, are untouched.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import shutil
import subprocess
import tempfile
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

SR, N_FFT, HOP, N_MELS = 32000, 1024, 320, 128
FMIN, FMAX = 50.0, 16000.0
CLIP_SAMPLES, N_FRAMES = 5 * SR, 500


def flac_info(path: Path):
    """Read FLAC STREAMINFO; reject unexpected rate or number of channels."""
    with path.open("rb") as handle:
        if handle.read(4) != b"fLaC":
            raise ValueError(f"not a native FLAC file: {path}")
        header = handle.read(4)
        if len(header) != 4 or header[0] & 0x7f != 0 or int.from_bytes(header[1:], "big") != 34:
            raise ValueError(f"missing initial FLAC STREAMINFO: {path}")
        data = handle.read(34)
    if len(data) != 34:
        raise ValueError(f"truncated FLAC STREAMINFO: {path}")
    bits = int.from_bytes(data[10:18], "big")
    rate = bits >> 44
    channels = ((bits >> 41) & 7) + 1
    frames = bits & ((1 << 36) - 1)
    if rate != SR or channels != 1 or not frames:
        raise ValueError(f"{path.name}: expected 32 kHz mono FLAC with known length, got {rate} Hz, {channels} channels, {frames} frames")
    return frames


class SFInfo(ctypes.Structure):
    _fields_ = [("frames", ctypes.c_int64), ("samplerate", ctypes.c_int), ("channels", ctypes.c_int),
                ("format", ctypes.c_int), ("sections", ctypes.c_int), ("seekable", ctypes.c_int)]


class LibSndFile:
    def __init__(self, library):
        self.lib = ctypes.CDLL(str(library))
        self.lib.sf_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.POINTER(SFInfo)]
        self.lib.sf_open.restype = ctypes.c_void_p
        self.lib.sf_readf_float.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int64]
        self.lib.sf_readf_float.restype = ctypes.c_int64
        self.lib.sf_error.argtypes = [ctypes.c_void_p]
        self.lib.sf_error.restype = ctypes.c_int
        self.lib.sf_strerror.argtypes = [ctypes.c_void_p]
        self.lib.sf_strerror.restype = ctypes.c_char_p
        self.lib.sf_close.argtypes = [ctypes.c_void_p]
        self.lib.sf_close.restype = ctypes.c_int

    def decode(self, path, expected_frames):
        info = SFInfo()
        handle = self.lib.sf_open(os.fsencode(path), 0x10, ctypes.byref(info))
        if not handle:
            raise RuntimeError(f"libsndfile cannot open {path.name}: {self.lib.sf_strerror(None).decode(errors='replace')}")
        try:
            if info.samplerate != SR or info.channels != 1 or info.frames != expected_frames:
                raise RuntimeError(f"{path.name}: decoder metadata does not match FLAC STREAMINFO")
            samples = np.empty(info.frames, dtype=np.float32)
            count = self.lib.sf_readf_float(handle, samples.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), info.frames)
            error = self.lib.sf_error(handle)
            if count != expected_frames or error:
                raise RuntimeError(f"{path.name}: incomplete decode: {count}/{expected_frames} frames, error {error}")
            return samples
        finally:
            self.lib.sf_close(handle)


def ffmpeg_decode(executable, path, expected_frames):
    proc = subprocess.run([str(executable), "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "1", "-ar", str(SR), "-"],
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode:
        raise RuntimeError(f"ffmpeg failed for {path.name}: {proc.stderr.decode(errors='replace').strip()}")
    if len(proc.stdout) != expected_frames * 4:
        raise RuntimeError(f"{path.name}: incomplete decode: {len(proc.stdout) // 4}/{expected_frames} frames")
    return np.frombuffer(proc.stdout, dtype="<f4")


def mel_filterbank():
    # Identical HTK filter bank and torch.stft options to teammate's scripts.
    hz2mel = lambda f: 2595.0 * np.log10(1.0 + f / 700.0)
    mel2hz = lambda m: 700.0 * (10 ** (m / 2595.0) - 1.0)
    fft_freqs = np.linspace(0, SR / 2, N_FFT // 2 + 1)
    pts = mel2hz(np.linspace(hz2mel(FMIN), hz2mel(FMAX), N_MELS + 2))
    fb = np.zeros((N_MELS, len(fft_freqs)), dtype=np.float32)
    for m in range(N_MELS):
        lo, c, hi = pts[m], pts[m + 1], pts[m + 2]
        fb[m] = np.maximum(0, np.minimum((fft_freqs - lo) / (c - lo), (hi - fft_freqs) / (hi - c)))
    return torch.from_numpy(fb)


FB = mel_filterbank()
WINDOW = torch.hann_window(N_FFT)


def log_mel(clips):
    spec = torch.stft(clips, N_FFT, HOP, window=WINDOW, center=True, return_complex=True)
    return torch.log(torch.matmul(FB, spec.abs() ** 2) + 1e-6)[..., :N_FRAMES]


def atomic_save(path, array):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(prefix=".mel-", suffix=".npy", dir=path.parent, delete=False) as temp:
            temp_path = Path(temp.name)
            np.save(temp, array, allow_pickle=False)
            temp.flush()
            os.fsync(temp.fileno())
        os.link(temp_path, path)  # no overwrite if a file appeared after the initial check
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def output_is_valid(path):
    try:
        x = np.load(path, allow_pickle=False)
        return x.shape == (N_MELS, N_FRAMES) and x.dtype == np.float16 and bool(np.isfinite(x).all())
    except (OSError, ValueError):
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, help="train.jsonl generated by prepare_birdset_m2.py")
    parser.add_argument("--audio-source", required=True, help="Directory of FLACs or official original ZIP")
    decoder = parser.add_mutually_exclusive_group()
    decoder.add_argument("--ffmpeg", help="Path to ffmpeg executable; defaults to imageio_ffmpeg or PATH")
    decoder.add_argument("--libsndfile", help="Optional libsndfile dynamic library; every decoded frame is checked")
    parser.add_argument("--temporary-dir", help="Directory for at most one extracted FLAC")
    parser.add_argument("--recording", help="Process one named recording (for a smoke test)")
    parser.add_argument("--limit-recordings", type=int, help="Process at most N recordings (for a smoke test)")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--report", required=True, help="New JSON report path; never overwrite")
    args = parser.parse_args()
    if args.batch_size <= 0 or args.cpu_threads <= 0 or (args.limit_recordings is not None and args.limit_recordings <= 0):
        parser.error("batch size, CPU threads and any recording limit must be positive")
    report = Path(args.report)
    if report.exists():
        raise FileExistsError(f"Refusing to overwrite {report}")
    torch.set_num_threads(args.cpu_threads)
    native_decoder = LibSndFile(args.libsndfile) if args.libsndfile else None
    ffmpeg = args.ffmpeg
    if not native_decoder and not ffmpeg:
        try:
            import imageio_ffmpeg
            ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        except ImportError:
            ffmpeg = shutil.which("ffmpeg")
    if not native_decoder and (not ffmpeg or not os.path.isfile(ffmpeg) or not os.access(ffmpeg, os.X_OK)):
        raise RuntimeError("No executable ffmpeg found; pass --ffmpeg or install imageio-ffmpeg; alternatively pass --libsndfile and check failures")
    groups = defaultdict(list)
    seen_outputs = set()
    with open(args.manifest, encoding="utf-8") as handle:
        for line_num, line in enumerate(handle, 1):
            row = json.loads(line)
            if row.get("source_pool") != "additional_multi":
                continue
            if row.get("split") != "train" or row.get("feature", {}).get("kind") != "npy":
                raise ValueError(f"line {line_num}: additional_multi must be a training row with npy feature")
            recording = row["recording_id"]
            if Path(recording).name != recording or not recording.endswith(".flac"):
                raise ValueError(f"line {line_num}: recording_id must be a FLAC filename")
            path = Path(row["feature"]["path"])
            if path.name != row["clip_id"] + ".npy" or path in seen_outputs:
                raise ValueError(f"line {line_num}: invalid or duplicate output path")
            seen_outputs.add(path)
            start, end = float(row["start_s"]), float(row["end_s"])
            if start < 0 or abs(end - start - 5) > 1e-8 or abs(start * SR - round(start * SR)) > 1e-6:
                raise ValueError(f"line {line_num}: expected a valid 5-second clip")
            if path.exists():
                if not output_is_valid(path):
                    raise ValueError(f"Existing feature is invalid; will not overwrite: {path}")
                continue
            groups[recording].append((path, round(start * SR)))
    if args.recording:
        if args.recording not in groups:
            raise ValueError(f"recording has no missing additional features: {args.recording}")
        groups = {args.recording: groups[args.recording]}
    names = sorted(groups)
    if args.limit_recordings is not None:
        names = names[:args.limit_recordings]
    source = Path(args.audio_source)
    is_zip = source.is_file() and zipfile.is_zipfile(source)
    if not is_zip and not source.is_dir():
        raise ValueError(f"audio source must be a directory or complete ZIP: {source}")
    archive = zipfile.ZipFile(source) if is_zip else None
    try:
        index = {}
        members = archive.infolist() if archive else source.rglob("*.flac")
        for item in members:
            filename = item.filename if archive else str(item)
            basename = Path(filename).name
            if not basename.endswith(".flac") or basename not in groups:
                continue
            if basename in index:
                raise ValueError(f"duplicate FLAC filename in source: {basename}")
            index[basename] = item
        missing = [name for name in names if name not in index]
        if missing:
            raise ValueError(f"audio source is missing {len(missing)} needed recordings; first: {missing[:3]}")
        done = []
        report.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="birdset-m2-", dir=args.temporary_dir) as temp:
            for name in names:
                if archive:
                    path = Path(temp) / name
                    with archive.open(index[name]) as src, path.open("wb") as dst:
                        shutil.copyfileobj(src, dst, 1024 * 1024)
                else:
                    path = index[name]
                try:
                    frames = flac_info(path)
                    audio = native_decoder.decode(path, frames) if native_decoder else ffmpeg_decode(ffmpeg, path, frames)
                    if not np.isfinite(audio).all():
                        raise ValueError(f"{name}: non-finite decoded audio")
                    pending = groups[name]
                    for first in range(0, len(pending), args.batch_size):
                        batch = pending[first:first + args.batch_size]
                        if any(start + CLIP_SAMPLES > frames for _, start in batch):
                            raise ValueError(f"{name}: clip extends past the audio")
                        signals = np.stack([audio[start:start + CLIP_SAMPLES] for _, start in batch])
                        with torch.inference_mode():
                            mels = log_mel(torch.from_numpy(signals)).numpy().astype(np.float16)
                        for (out, _), mel in zip(batch, mels):
                            atomic_save(out, mel)
                    done.append({"recording_id": name, "features_created": len(pending), "frames": frames})
                    print(f"{len(done)}/{len(names)} {name}: {len(pending)} features", flush=True)
                finally:
                    if archive:
                        path.unlink(missing_ok=True)
        report.write_text(json.dumps({"status": "complete", "manifest": str(Path(args.manifest).resolve()),
                                      "audio_source": str(source.resolve()), "decoder": "libsndfile" if native_decoder else str(ffmpeg),
                                      "recordings": done, "features_created": sum(r["features_created"] for r in done)}, indent=2) + "\n")
        print(f"Wrote report: {report}")
    finally:
        if archive:
            archive.close()


if __name__ == "__main__":
    main()
