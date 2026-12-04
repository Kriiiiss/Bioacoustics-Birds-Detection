"""Compute a log-mel spectrogram for every clip in hsn_clips.csv (copy of UHH/scripts/make_mels.py).

Settings (from the proposal): 32 kHz audio (no resampling), 1024-point FFT,
320-sample (10 ms) hop, Hann window, 128 mel bands (50 Hz - 16 kHz, HTK mel scale),
natural log of power + 1e-6. Each 5 s clip -> 128 x 500 array, saved as float16
.npy in data/mels/<clip_id>.npy. Normalisation is NOT applied here.

Usage (default HSN folder = HSN/, audio in "soundscape_data" or "soundscape_data (1)"):
  python HSN/scripts/make_mels.py            # all clips (skips files already done)
  python HSN/scripts/make_mels.py --limit 1  # first recording only (smoke test)
"""
import argparse, csv, os, subprocess, sys, time
from collections import defaultdict

import shutil

import numpy as np
import torch

# Audio is read with ffmpeg, as for UHH (libsndfile failed on some UHH FLACs). FLAC decoding is
# lossless, so imageio-ffmpeg's binary and a system ffmpeg give identical samples.
try:
    import imageio_ffmpeg
    FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
except ImportError:
    FFMPEG = shutil.which("ffmpeg") or sys.exit("need ffmpeg: pip install imageio-ffmpeg, or put ffmpeg on PATH")


def load_audio(path):
    out = subprocess.run([FFMPEG, "-v", "error", "-i", path, "-f", "f32le", "-ac", "1", "-ar", str(SR), "-"],
                         capture_output=True, check=True)
    return np.frombuffer(out.stdout, dtype=np.float32)

HERE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(HERE, "data", "mels")
SR, N_FFT, HOP, N_MELS, FMIN, FMAX = 32000, 1024, 320, 128, 50.0, 16000.0
CLIP_SAMPLES, N_FRAMES = 5 * SR, 500


def mel_filterbank():
    hz2mel = lambda f: 2595.0 * np.log10(1.0 + f / 700.0)
    mel2hz = lambda m: 700.0 * (10 ** (m / 2595.0) - 1.0)
    fft_freqs = np.linspace(0, SR / 2, N_FFT // 2 + 1)
    pts = mel2hz(np.linspace(hz2mel(FMIN), hz2mel(FMAX), N_MELS + 2))
    fb = np.zeros((N_MELS, len(fft_freqs)), dtype=np.float32)
    for m in range(N_MELS):
        lo, c, hi = pts[m], pts[m + 1], pts[m + 2]
        up = (fft_freqs - lo) / (c - lo)
        down = (hi - fft_freqs) / (hi - c)
        fb[m] = np.maximum(0, np.minimum(up, down))
    return torch.from_numpy(fb)


FB = mel_filterbank()
WINDOW = torch.hann_window(N_FFT)


def log_mel(clips):
    """clips: (N, 160000) float tensor -> (N, 128, 500) log-mel."""
    spec = torch.stft(clips, N_FFT, HOP, window=WINDOW, center=True, return_complex=True)
    power = spec.abs() ** 2                       # (N, 513, 501)
    mel = torch.matmul(FB, power)                 # (N, 128, 501)
    return torch.log(mel + 1e-6)[..., :N_FRAMES]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hsn_dir", default=os.environ.get("HSN_DIR", HERE), help="HSN dataset folder (default: HSN/)")
    ap.add_argument("--limit", type=int, default=None, help="process only the first N recordings")
    args = ap.parse_args()
    audio_dir = next((p for p in (os.path.join(args.hsn_dir, "soundscape_data"),
                                  os.path.join(args.hsn_dir, "soundscape_data (1)")) if os.path.isdir(p)), None)
    if audio_dir is None:
        sys.exit(f"no soundscape_data folder in {args.hsn_dir!r}")
    os.makedirs(OUT, exist_ok=True)

    by_file = defaultdict(list)
    for r in csv.DictReader(open(os.path.join(HERE, "hsn_clips.csv"))):
        by_file[r["file"]].append((r["clip_id"], int(r["clip_idx"])))
    files = sorted(by_file)[: args.limit]

    t0, done = time.time(), 0
    for n, fn in enumerate(files, 1):
        todo = [(cid, i) for cid, i in by_file[fn] if not os.path.exists(os.path.join(OUT, cid + ".npy"))]
        if todo:
            audio = load_audio(os.path.join(audio_dir, fn))
            assert len(audio) >= (max(i for _, i in todo) + 1) * CLIP_SAMPLES, (fn, len(audio))
            x = torch.from_numpy(np.stack([audio[i * CLIP_SAMPLES:(i + 1) * CLIP_SAMPLES] for _, i in todo]))
            with torch.no_grad():
                mels = log_mel(x).numpy().astype(np.float16)
            for (cid, _), m in zip(todo, mels):
                np.save(os.path.join(OUT, cid + ".npy"), m)
            done += len(todo)
        if n % 20 == 0 or n == len(files):
            print(f"{n}/{len(files)} recordings, {done} clips written, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
