"""Build the reported HSN split and unnormalized log-mel feature package.

Use the 100 extracted BirdSet HSN test soundscapes and their event metadata.
The seeded session/species split, clip filtering, features, normalization and
archive layout follow the experiment's original preparation script.
"""
import argparse
import collections
import csv
import hashlib
import io
import json
import os
import random
import subprocess
import sys
import time
import zipfile
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import torch

ZIP_PREFIX = "HSN_mels_m1"
ZIP_TIME = (2026, 11, 29, 0, 0, 0)
M1_MAX = 500

KNOWN = ["whcspa", "amepip", "rocwre", "gcrfin"]
CLIP, SESSION_GAP_MIN = 5.0, 30
SEED, RESTARTS = 0, 400
TARGET = {"train": 0.8, "dev": 0.1, "test": 0.1}
SPLITS = list(TARGET)
MIN_UNK = {"dev": 20, "test": 40}          # UHH used 60/120 for ~3x as many clips
MANIFEST_SPLIT = {"train": "train", "dev": "val", "test": "test"}

SR, N_FFT, HOP, N_MELS, FMIN, FMAX = 32000, 1024, 320, 128, 50.0, 16000.0
CLIP_SAMPLES, N_FRAMES = int(CLIP * SR), 500


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write("\n")


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, separators=(", ", ": ")) + "\n")


# ---------------------------------------------------------------- clips and labels
def load_events(annotations):
    import pandas as pd

    ev = pd.read_parquet(annotations).reset_index()
    calls, invalid = collections.defaultdict(list), 0
    for fp, s, e, sp in zip(ev["filepath"], ev["start_time"], ev["end_time"], ev["ebird_code"]):
        if not e > s:
            invalid += 1
            continue
        calls[fp[:-4]].append((float(s), float(e), sp))
    return calls, len(ev), invalid


def make_clips(calls, audio_dir):
    import soundfile as sf

    recs = sorted(f[:-4] for f in os.listdir(audio_dir) if f.endswith(".ogg"))
    if len(recs) != 100:
        sys.exit(f"expected 100 HSN recordings in {audio_dir}, found {len(recs)}")
    info = []
    for r in recs:
        _, num, date, hms = r.split("_")
        start = datetime.strptime(date + hms, "%Y%m%d%H%M%S")
        meta = sf.info(os.path.join(audio_dir, r + ".ogg"))
        if meta.samplerate != SR or meta.channels != 1:
            sys.exit(f"{r}: expected 32 kHz mono, got {meta.samplerate} Hz x {meta.channels}")
        info.append((start, r, meta.frames / SR))
    info.sort()
    session, end, clips = -1, None, []
    for start, r, dur in info:
        if end is None or start.date() != end.date() or (start - end).total_seconds() / 60 > SESSION_GAP_MIN:
            session += 1
            end = start
        end = max(end, start + timedelta(seconds=dur))
        for i in range(int(dur // CLIP)):
            t0, t1 = i * CLIP, (i + 1) * CLIP
            present, touched = set(), set()
            for s, e, sp in calls[r]:
                ov = min(e, t1) - max(s, t0)
                if ov > 0:
                    touched.add(sp)
                    if ov >= min(0.5, 0.5 * (e - s)):
                        present.add(sp)
            clips.append({"clip_id": f"{r}_{i:03d}", "recording": r, "date": start.strftime("%Y%m%d"),
                          "rec_start": start.strftime("%H:%M:%S"), "session": session, "clip_idx": i,
                          "start_s": t0, "end_s": t1, "present": present, "touched": touched})
    return clips


# ---------------------------------------------------------------- split search (as UHH make_split.py)
def search_split(clips, unknown):
    ns = 1 + max(c["session"] for c in clips)
    n_clips = [0] * ns
    known_c = [[0] * len(KNOWN) for _ in range(ns)]
    unk_c = [collections.Counter() for _ in range(ns)]      # clips touched by each unknown species
    for c in clips:
        s = c["session"]
        n_clips[s] += 1
        for i, k in enumerate(KNOWN):
            known_c[s][i] += k in c["present"]
        for u in c["touched"] & set(unknown):
            unk_c[s][u] += 1
    total = sum(n_clips)
    known_tot = [sum(known_c[s][i] for s in range(ns)) for i in range(len(KNOWN))]

    def evaluate(a, g):
        drop = sum(n for s in range(ns) for u, n in unk_c[s].items() if g[u] != a[s])
        unk = {k: sum(n for s in range(ns) for u, n in unk_c[s].items() if g[u] == a[s] == k) for k in SPLITS}
        score = 0.0
        for k in SPLITS:
            score += 3 * (sum(n_clips[s] for s in range(ns) if a[s] == k) / total - TARGET[k]) ** 2
            for i in range(len(KNOWN)):
                score += (sum(known_c[s][i] for s in range(ns) if a[s] == k) / known_tot[i] - TARGET[k]) ** 2
            if k not in a:
                score += 10
        score += 0.5 * drop / total
        for k, m in MIN_UNK.items():
            if unk[k] < m:
                score += (m - unk[k]) / m
        return score

    rng = random.Random(SEED)
    best = None
    for _ in range(RESTARTS):
        a = [rng.choices(SPLITS, list(TARGET.values()))[0] for _ in range(ns)]
        g = {u: rng.choice(SPLITS) for u in unknown}
        cur = evaluate(a, g)
        improved = True
        while improved:
            improved = False
            for s in range(ns):
                for k in SPLITS:
                    if k != a[s]:
                        old, a[s] = a[s], k
                        v = evaluate(a, g)
                        if v < cur - 1e-12:
                            cur, improved = v, True
                        else:
                            a[s] = old
            for u in unknown:
                for k in SPLITS:
                    if k != g[u]:
                        old, g[u] = g[u], k
                        v = evaluate(a, g)
                        if v < cur - 1e-12:
                            cur, improved = v, True
                        else:
                            g[u] = old
        if best is None or cur < best[0]:
            best = (cur, a[:], dict(g))
    return best


# ---------------------------------------------------------------- features (as UHH make_mels.py)
def mel_filterbank():
    hz2mel = lambda f: 2595.0 * np.log10(1.0 + f / 700.0)
    mel2hz = lambda m: 700.0 * (10 ** (m / 2595.0) - 1.0)
    fft_freqs = np.linspace(0, SR / 2, N_FFT // 2 + 1)
    pts = mel2hz(np.linspace(hz2mel(FMIN), hz2mel(FMAX), N_MELS + 2))
    fb = np.zeros((N_MELS, len(fft_freqs)), dtype=np.float32)
    for m in range(N_MELS):
        lo, c, hi = pts[m], pts[m + 1], pts[m + 2]
        fb[m] = np.maximum(0, np.minimum((fft_freqs - lo) / (c - lo), (hi - fft_freqs) / (hi - c)))
    return torch.from_numpy(fb)


def make_mels(clips, mels_dir, audio_dir, ffmpeg):
    os.makedirs(mels_dir, exist_ok=True)
    fb, window = mel_filterbank(), torch.hann_window(N_FFT)
    by_rec = collections.defaultdict(list)
    for c in clips:
        by_rec[c["recording"]].append((c["clip_id"], c["clip_idx"]))
    t0, done = time.time(), 0
    for n, rec in enumerate(sorted(by_rec), 1):
        todo = [(cid, i) for cid, i in by_rec[rec] if not os.path.exists(os.path.join(mels_dir, cid + ".npy"))]
        if todo:
            out = subprocess.run([ffmpeg, "-v", "error", "-i", os.path.join(audio_dir, rec + ".ogg"), "-f", "f32le",
                                  "-ac", "1", "-ar", str(SR), "-"], capture_output=True, check=True)
            audio = np.frombuffer(out.stdout, dtype=np.float32)
            assert len(audio) >= (max(i for _, i in todo) + 1) * CLIP_SAMPLES, (rec, len(audio))
            x = torch.from_numpy(np.stack([audio[i * CLIP_SAMPLES:(i + 1) * CLIP_SAMPLES] for _, i in todo]))
            with torch.no_grad():
                spec = torch.stft(x, N_FFT, HOP, window=window, center=True, return_complex=True)
                mels = torch.log(torch.matmul(fb, spec.abs() ** 2) + 1e-6)[..., :N_FRAMES].numpy().astype(np.float16)
            for (cid, _), m in zip(todo, mels):
                np.save(os.path.join(mels_dir, cid + ".npy"), m)
            done += len(todo)
        if n % 20 == 0 or n == len(by_rec):
            print(f"  features: {n}/{len(by_rec)} recordings, {done} clips written, {time.time() - t0:.0f}s", flush=True)


def m1_sample(kept):
    """UHH make_m1_sets.py: single-species and empty training clips, at most M1_MAX per class (seed 0)."""
    pools = collections.defaultdict(list)
    for c in kept:
        if c["split"] == "train" and len(c["codes"]) <= 1:
            cls = "empty" if not c["codes"] else "unknown" if c["own_unknown"] else c["codes"][0]
            pools[cls].append(c["clip_id"])
    rng = random.Random(SEED)
    picked = set()
    for cls in KNOWN + ["unknown", "empty"]:
        pool = sorted(pools[cls])
        picked.update(rng.sample(pool, min(M1_MAX, len(pool))))
    return picked


def build_zip(clip_ids, mels_dir, archive_path):
    """Move the given loose features into the root-level ZIP, byte-for-byte, with fixed member metadata."""
    tmp = archive_path + ".tmp"
    members, total, aggregate = [], 0, hashlib.sha256()
    with zipfile.ZipFile(tmp, "w") as archive:
        folder = zipfile.ZipInfo(ZIP_PREFIX + "/", date_time=ZIP_TIME)
        folder.external_attr = 0o40755 << 16
        archive.writestr(folder, b"")
        for cid in clip_ids:
            blob = Path(mels_dir, cid + ".npy").read_bytes()
            info = zipfile.ZipInfo(f"{ZIP_PREFIX}/{cid}.npy", date_time=ZIP_TIME)
            info.compress_type, info.external_attr = zipfile.ZIP_DEFLATED, 0o644 << 16
            archive.writestr(info, blob)
            digest = hashlib.sha256(blob).hexdigest()
            members.append((info.filename, digest))
            aggregate.update(f"{info.filename}  {digest}\n".encode())
            total += len(blob)
    with zipfile.ZipFile(tmp) as archive:
        entries = [e for e in archive.infolist() if not e.is_dir()]
        match = len(entries) == len(members) and all(
            e.filename == name and hashlib.sha256(archive.read(e)).hexdigest() == digest
            for e, (name, digest) in zip(entries, members))
    if not match:
        sys.exit("feature ZIP does not reproduce the loose features")
    os.replace(tmp, archive_path)
    for cid in clip_ids:
        os.remove(os.path.join(mels_dir, cid + ".npy"))
    return {"status": "passed", "reference_count": len(members), "output_non_directory_entries": len(members),
            "metadata_and_uncompressed_sha256_match": True, "total_uncompressed_bytes_verified": total,
            "ordered_member_sha256_aggregate": aggregate.hexdigest(), "zip_sha256": sha256(archive_path),
            "zip_bytes": os.path.getsize(archive_path),
            "note": "Each member was written from its computed NPY file, re-read and SHA-256 compared before the "
                    "loose file was removed; fixed member timestamps make the archive reproducible."}


class FeatureLoader:
    def __init__(self):
        self.archive = None

    def __call__(self, feature):
        if feature["kind"] == "npy":
            return np.load(feature["path"], allow_pickle=False)
        if self.archive is None:
            self.archive = zipfile.ZipFile(feature["path"])
        return np.load(io.BytesIO(self.archive.read(feature["member"])), allow_pickle=False)


def norm_stats(rows, manifest_path):
    s = np.zeros(N_MELS, dtype=np.float64)
    ss = np.zeros(N_MELS, dtype=np.float64)
    n = 0
    load = FeatureLoader()
    for r in rows:
        x = load(r["feature"]).astype(np.float64)
        s += x.sum(1)
        ss += (x ** 2).sum(1)
        n += x.shape[1]
    mean = s / n
    std = np.sqrt(np.maximum(ss / n - mean ** 2, 0.0))
    floored = [int(i) for i in np.flatnonzero(std < 1e-6)]
    std = np.maximum(std, 1e-6)
    return {"source_split": "train", "train_manifest": manifest_path, "manifest_sha256": sha256(manifest_path),
            "num_clips": len(rows), "num_frames_per_band": n, "min_std": 1e-6, "floored_band_indices": floored,
            "band_mean": mean.tolist(), "band_std": std.tolist()}


def case_of(n_known, has_unknown):
    if has_unknown:
        return "E4" if n_known else "E3"
    return "empty" if n_known == 0 else "E1" if n_known == 1 else "E2"


# ---------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio-dir", type=Path, required=True,
                        help="Directory containing the 100 extracted HSN test .ogg recordings")
    parser.add_argument("--annotations", type=Path, required=True, help="HSN_metadata_test.parquet")
    parser.add_argument("--output", type=Path, required=True, help="New or empty output package directory")
    parser.add_argument("--shards", type=Path, nargs=3, metavar="TAR",
                        help="Optional original HSN test tar files to hash for provenance")
    parser.add_argument("--ffmpeg", help="FFmpeg executable (defaults to the imageio-ffmpeg binary)")
    args = parser.parse_args()

    audio = args.audio_dir.expanduser().resolve()
    annotations = args.annotations.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if not audio.is_dir() or not annotations.is_file():
        parser.error("supply the extracted audio directory and the HSN event parquet file")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error(f"output directory must be new or empty: {output}")
    if args.shards and (
        len({path.name for path in args.shards}) != 3 or any(not path.is_file() for path in args.shards)
    ):
        parser.error("--shards requires three existing tar files with distinct names")
    if args.ffmpeg:
        ffmpeg = args.ffmpeg
    else:
        import imageio_ffmpeg

        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

    package = str(output)
    audio_dir = str(audio)
    events = str(annotations)
    shards = [path.expanduser().resolve() for path in (args.shards or [])]
    out_dir = os.path.join(package, "code/data/full/HSN")
    source_dir = os.path.join(package, "code/data/m2/HSN")
    mels_dir = os.path.join(out_dir, "additional_features")
    archive_path = os.path.join(package, ZIP_PREFIX + ".zip")

    print("1/6 clips and labels", flush=True)
    calls, n_events, invalid = load_events(events)
    clips = make_clips(calls, audio_dir)
    species = collections.Counter(sp for c in clips for sp in c["present"])
    unknown = sorted({sp for cs in calls.values() for _, _, sp in cs} - set(KNOWN))
    if set(KNOWN) - set(species):
        sys.exit(f"known species without clips: {set(KNOWN) - set(species)}")

    print("2/6 session and unknown-species split", flush=True)
    score, assign, unk_split = search_split(clips, unknown)
    split_of = lambda c: assign[c["session"]]
    index = []
    for c in clips:
        split = split_of(c)
        foreign = sorted(u for u in c["touched"] if u in unk_split and unk_split[u] != split)
        own_unknown = sorted(u for u in c["present"] if u in unk_split and unk_split[u] == split)
        known = [k for k in KNOWN if k in c["present"]]
        c.update(split=split, keep=not foreign, foreign=foreign, own_unknown=own_unknown, known=known,
                 case=case_of(len(known), bool(own_unknown)))
        index.append(c)

    print("3/6 features", flush=True)
    make_mels([c for c in clips if c["keep"]], mels_dir, audio_dir, ffmpeg)

    print("4/6 manifests and feature ZIP", flush=True)
    kept = [c for c in clips if c["keep"]]
    for c in kept:
        c["codes"] = [k for k in KNOWN if k in c["present"]] + c["own_unknown"]
    zip_ids = {c["clip_id"] for c in kept if c["split"] != "train"} | m1_sample(kept)
    rows = collections.defaultdict(list)
    for c in kept:
        cid, codes = c["clip_id"], c["codes"]
        if cid in zip_ids:
            feature = {"kind": "zip", "path": archive_path, "member": f"{ZIP_PREFIX}/{cid}.npy"}
            pool = "m1" if c["split"] == "train" else c["split"]
        else:
            feature = {"kind": "npy", "path": os.path.join(mels_dir, cid + ".npy")}
            pool = "full_single_empty" if len(codes) <= 1 else "additional_multi"
        row = {"clip_id": cid, "split": MANIFEST_SPLIT[c["split"]], "site_id": "HSN",
               "recording_id": c["recording"] + ".ogg", "session_id": str(c["session"]),
               "start_s": c["start_s"], "end_s": c["end_s"], "case": c["case"],
               "species_count": len(codes), "species_codes": codes,
               "labels": [int(k in c["present"]) for k in KNOWN] + [int(bool(c["own_unknown"]))],
               "feature": feature, "source_pool": pool}
        rows[c["split"]].append(row)
    zip_check = build_zip(sorted(zip_ids), mels_dir, archive_path)
    m2 = rows["train"]
    m1 = [r for r in m2 if r["species_count"] <= 1]
    paths = {"M1": os.path.join(out_dir, "M1/train.jsonl"), "M2": os.path.join(out_dir, "M2/train.jsonl"),
             "val": os.path.join(out_dir, "shared/val.jsonl"), "test": os.path.join(out_dir, "shared/test.jsonl")}
    for name, data in (("M1", m1), ("M2", m2), ("val", rows["dev"]), ("test", rows["test"])):
        write_jsonl(paths[name], data)
    with open(os.path.join(out_dir, "hsn_index.csv"), "w", newline="") as f:
        cols = ["clip_id", "recording", "date", "rec_start", "session", "clip_idx", "start_s", "end_s", "split",
                "keep", "case", "foreign_unknown"] + KNOWN + unknown
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for c in index:
            w.writerow({**{k: c[k] for k in cols[:10]}, "keep": int(c["keep"]), "case": c["case"] if c["keep"] else "",
                        "foreign_unknown": " ".join(c["foreign"]),
                        **{sp: int(sp in c["present"]) for sp in KNOWN + unknown}})

    print("5/6 normalisation (M1 train only)", flush=True)
    norm_path = os.path.join(out_dir, "shared/train_norm_m1.json")
    write_json(norm_path, norm_stats(m1, paths["M1"]))

    print("6/6 audit, report, verification", flush=True)
    species_splits = {k: sorted(u for u in unknown if unk_split[u] == k) for k in SPLITS}
    sessions = collections.defaultdict(lambda: {"recordings": set(), "clips": 0})
    for c in clips:
        sessions[c["session"]]["recordings"].add(c["recording"])
        sessions[c["session"]]["clips"] += 1
        sessions[c["session"]]["date"] = c["date"]
    session_table = [{"session": s, "split": assign[s], "date": v["date"], "recordings": len(v["recordings"]),
                      "clips": v["clips"]} for s, v in sorted(sessions.items())]
    manifest_sets = {"M1": m1, "M2": m2, "val": rows["dev"], "test": rows["test"]}
    counts = {name: {"clips": len(d), "cases": dict(collections.Counter(r["case"] for r in d)),
                     "source_pools": dict(collections.Counter(r["source_pool"] for r in d)),
                     "recordings": len({r["recording_id"] for r in d}), "sessions": len({r["session_id"] for r in d})}
              for name, d in manifest_sets.items()}
    write_json(os.path.join(package, "zip_verification.json"), zip_check)
    dropped = [c for c in clips if not c["keep"]]
    audit = {"dataset": "HSN", "known_species": KNOWN, "species_splits": species_splits,
             "input_hashes_sha256": {"events": sha256(events),
                                     **{os.path.basename(p): sha256(p) for p in shards if os.path.exists(p)}},
             "audio_dir": audio_dir, "recordings": 100, "clips_total": len(clips),
             "event_audit": {"events": n_events, "invalid_intervals_skipped": invalid},
             "species_clip_counts": dict(species.most_common()),
             "session_rule": f"consecutive recordings, gap <= {SESSION_GAP_MIN} min; no site ids in HSN",
             "sessions": session_table, "split_search": {"seed": SEED, "restarts": RESTARTS, "score": score,
                                                         "targets": TARGET, "min_unknown_clips": MIN_UNK},
             "dropped_foreign_unknown": {"clips": len(dropped),
                                         "by_split": dict(collections.Counter(c["split"] for c in dropped))},
             "label_rule": "present if overlap >= 0.5 s, or >= half the call for calls < 1 s; "
                           "dropped if any call of another split's unknown species overlaps the clip at all"}
    audit_path = os.path.join(source_dir, "manifests/audit.json")
    write_json(audit_path, audit)
    excluded = [{"clip_id": c["clip_id"], "split": MANIFEST_SPLIT[c["split"]], "case": c["case"],
                 "foreign_species": c["foreign"],
                 "reason": "another split's unknown annotation overlaps by any positive duration"} for c in dropped]
    for path in (os.path.join(out_dir, "excluded_foreign_unknown.jsonl"),
                 os.path.join(source_dir, "manifests/excluded_foreign_unknown.jsonl")):
        write_jsonl(path, excluded)
    write_json(os.path.join(package, "cs230-birdset/HSN/species_split.json"),
               {"seed": SEED, "session_gap_min": SESSION_GAP_MIN, "known": KNOWN,
                **{f"{k}_unknown": species_splits[k] for k in SPLITS}})

    rec_split = {c["recording"] + ".ogg": MANIFEST_SPLIT[c["split"]] for c in clips}
    records = [{"recording_id": r, "split": s, "sha256": sha256(os.path.join(audio_dir, r)),
                "bytes": os.path.getsize(os.path.join(audio_dir, r))} for r, s in sorted(rec_split.items())]
    by_hash = collections.defaultdict(list)
    for rec in records:
        by_hash[rec["sha256"]].append(rec)
    dup_groups = [[r["recording_id"] for r in g] for g in by_hash.values() if len({r["split"] for r in g}) > 1]
    dup_path = os.path.join(source_dir, "audio_duplicate_audit.json")
    write_json(dup_path, {"method": "SHA-256 of exact source Ogg Vorbis file bytes", "audio_source": audio_dir,
                          "source_type": "directory", "manifest_dir": os.path.join(source_dir, "manifests"),
                          "recordings_checked": len(records),
                          "recordings_by_split": dict(collections.Counter(r["split"] for r in records)),
                          "cross_split_exact_duplicate_groups": dup_groups,
                          "cross_split_exact_duplicate_group_count": len(dup_groups), "records": records,
                          "limitations": [
                              "Exact-byte matching does not detect the same waveform in different encodings or "
                              "partly overlapping recordings.",
                              "This audit does not determine whether annotations omit sounds or whether "
                              "simultaneous recorders captured the same birds."]})

    # verification: re-read everything from disk
    checks = {}
    loaded = {n: [json.loads(l) for l in open(p, encoding="utf-8")] for n, p in paths.items()}
    m2_by_id = {r["clip_id"]: r for r in loaded["M2"]}
    checks["M1_exact_subset_of_M2"] = all(m2_by_id.get(r["clip_id"]) == r for r in loaded["M1"])
    groups = [{r["recording_id"] for r in loaded[n]} for n in ("M2", "val", "test")]
    sess = [{r["session_id"] for r in loaded[n]} for n in ("M2", "val", "test")]
    checks["recordings_and_sessions_disjoint"] = not any(
        g[i] & g[j] for g in (groups, sess) for i in range(3) for j in range(i + 1, 3))
    sets = [set(KNOWN)] + [set(v) for v in species_splits.values()]
    checks["known_and_unknown_species_groups_disjoint"] = not any(
        sets[i] & sets[j] for i in range(len(sets)) for j in range(i + 1, len(sets)))
    kept_ids = {r["clip_id"] for d in loaded.values() for r in d}
    checks["annotated_foreign_unknown_positive_overlap_in_kept_clips"] = sum(
        1 for c in clips if c["clip_id"] in kept_ids and c["foreign"])
    bad, load = 0, FeatureLoader()
    for d in (loaded["M2"], loaded["val"], loaded["test"]):
        for r in d:
            x = load(r["feature"])
            bad += x.shape != (N_MELS, N_FRAMES) or x.dtype != np.float16 or not np.isfinite(x).all()
    checks["all_features_readable_correct_shape_and_finite"] = bad == 0
    passed = (checks["M1_exact_subset_of_M2"] and checks["recordings_and_sessions_disjoint"] and
              checks["known_and_unknown_species_groups_disjoint"] and not dup_groups and
              checks["annotated_foreign_unknown_positive_overlap_in_kept_clips"] == 0 and
              checks["all_features_readable_correct_shape_and_finite"] and all(len(d) for d in loaded.values()))
    manifest_sha = {n: sha256(p) for n, p in paths.items()}
    report = {"dataset": "HSN",
              "description": "BirdSet HSN test soundscapes (100 recordings), prepared like the UHH M1/M2 dataset.",
              "source": source_dir, "source_audit_sha256": sha256(audit_path), "known_species": KNOWN,
              "duplicate_audio_audit": dup_path, "duplicate_audio_audit_sha256": sha256(dup_path),
              "excluded_count": len(dropped),
              "excluded_cases": dict(collections.Counter(c["case"] for c in dropped)),
              "event_audit": audit["event_audit"], "input_hashes_sha256": audit["input_hashes_sha256"],
              "feature_archive": archive_path, "feature_archive_members": zip_check["reference_count"],
              "feature_archive_contents": f"all validation and test clips plus at most {M1_MAX} single-species "
                                          f"or empty training clips per class (seed {SEED})",
              "species_splits": species_splits, "counts": counts,
              "shared_val_sha256": manifest_sha["val"], "shared_test_sha256": manifest_sha["test"],
              "train_manifest_sha256": {"M1": manifest_sha["M1"], "M2": manifest_sha["M2"]},
              "features": {"dir": mels_dir, "sample_rate": SR, "n_fft": N_FFT, "hop": HOP, "n_mels": N_MELS,
                           "fmin": FMIN, "fmax": FMAX, "mel_scale": "htk", "log": "log(power + 1e-6)",
                           "dtype": "float16", "shape": [N_MELS, N_FRAMES], "decoder": "ffmpeg (imageio-ffmpeg)"},
              "limitations": [
                  f"HSN has no site ids; sessions are mornings split only at gaps over {SESSION_GAP_MIN} min, "
                  f"so there are {len(session_table)} sessions and the splits are coarse.",
                  "Manual annotations may miss bird sounds; acoustic leakage cannot be ruled out completely.",
                  "Features come from the BirdSet HSN test Ogg Vorbis files.",
                  "Zero- or negative-length annotation intervals were skipped."]}
    write_json(os.path.join(out_dir, "report.json"), report)
    verification = {"status": "passed" if passed else "failed", "dataset": "HSN",
                    "source_audit_sha256": report["source_audit_sha256"],
                    "training_counts": {"M1": len(loaded["M1"]), "M2": len(loaded["M2"])},
                    "validation_count": len(loaded["val"]), "test_count": len(loaded["test"]), **checks,
                    "feature_shape": [N_MELS, N_FRAMES], "cases": {n: counts[n]["cases"] for n in counts},
                    "feature_pools": {"train": counts["M2"]["source_pools"], "val": counts["val"]["source_pools"],
                                      "test": counts["test"]["source_pools"]},
                    "manifest_sha256": manifest_sha,
                    "normalization_source": {"split": "M1 train", "num_clips": len(loaded["M1"]),
                                             "train_manifest_sha256": manifest_sha["M1"],
                                             "stats_sha256": sha256(norm_path)},
                    "audio_duplicate_audit": {"sha256": sha256(dup_path), "recordings_checked": len(records),
                                              "cross_split_exact_duplicate_groups": len(dup_groups)},
                    "limitations": report["limitations"],
                    "note": "Verification only; no model training, inference, threshold fitting, or test metrics."}
    write_json(os.path.join(out_dir, "verification.json"), verification)

    with open(os.path.join(package, "SHA256SUMS.txt"), "w", encoding="utf-8") as f:
        for root, dirs, files in os.walk(package):
            dirs[:] = sorted(d for d in dirs if d != "__pycache__")
            for name in sorted(files):
                rel = os.path.relpath(os.path.join(root, name), package)
                if name != ".DS_Store" and rel != "SHA256SUMS.txt":
                    f.write(f"{sha256(os.path.join(root, name))}  {rel}\n")

    print("\nsessions: " + ", ".join(f"{s['date']}({s['recordings']} rec)->{s['split']}" for s in session_table))
    for k in SPLITS:
        print(f"  {k:5s} unknown species {species_splits[k]}")
    for name, cnt in counts.items():
        print(f"  {name:5s} {cnt['clips']:5d} clips  {cnt['cases']}")
    print(f"dropped (foreign unknown): {len(dropped)}; verification {verification['status']}")
    print(f"dataset dir: {out_dir}")
    if not passed:
        sys.exit("Dataset verification failed; inspect verification.json")


if __name__ == "__main__":
    main()
