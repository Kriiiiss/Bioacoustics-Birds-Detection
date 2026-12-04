"""Cut HSN recordings into non-overlapping 5 s clips and label each clip.

Same clip rule as UHH (UHH/scripts/make_clips.py): a species counts as present in a clip if its
call overlaps the clip by >= 0.5 s, or by >= half the call when the call is shorter than 1 s.

Split units ("session" column). HSN is 100 random 10-min segments from 10 lakes recorded in
parallel, and the lake is not given. Two recordings on the same day whose start times are
<= LINK_MIN apart could be one continuous stretch of audio at one lake, so they are linked;
each connected group of linked recordings is one session. Whole sessions go to one split
(make_split.py), so neither clips of one recording nor possibly back-to-back recordings can
end up in different splits.

Labels: one 0/1 column per known species, per unknown-pool species (species_split.json) and
`unidentified` for "????" calls. n_species counts identified species only; clips with
unidentified = 1 are dropped later (make_test_cases.py).
Output: hsn_clips.csv (one row per clip).

Usage: python HSN/scripts/make_clips.py [--hsn_dir HSN] [--link_min 10]
"""
import argparse, collections, csv, json, os
from datetime import datetime

HERE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ap = argparse.ArgumentParser()
ap.add_argument("--hsn_dir", default=os.environ.get("HSN_DIR", HERE),
                help="folder with the annotations csv and soundscape_data folder (default: HSN/)")
ap.add_argument("--link_min", type=float, default=10.0,
                help="link same-day recordings whose start times are at most this many minutes apart")
args = ap.parse_args()


def find(folder, stem, is_dir):
    """The downloaded files carry a ' (1)' suffix; accept either name."""
    for name in (stem, stem.replace(".", " (1).") if not is_dir else stem + " (1)"):
        p = os.path.join(folder, name)
        if (os.path.isdir if is_dir else os.path.isfile)(p):
            return p
    raise SystemExit(f"{stem} not found in {folder}")


ANN = find(args.hsn_dir, "annotations.csv", False)
AUDIO = find(args.hsn_dir, "soundscape_data", True)
OUT = os.path.join(HERE, "hsn_clips.csv")
CLIP = 5.0
sp = json.load(open(os.path.join(HERE, "species_split.json")))
KNOWN, OTHER = sp["known"], sp["unknown_pool"]
UNID = "????"


def flac_duration(path):
    b = open(path, "rb").read(26)
    v = int.from_bytes(b[18:26], "big")
    return (v & ((1 << 36) - 1)) / (v >> 44)


calls = collections.defaultdict(list)
for r in csv.DictReader(open(ANN, encoding="utf-8-sig")):
    calls[r["Filename"]].append((float(r["Start Time (s)"]), float(r["End Time (s)"]), r["Species eBird Code"]))
labelled = {s for cs in calls.values() for _, _, s in cs}
missing = labelled - set(KNOWN) - set(OTHER) - {UNID}
assert not missing, f"species in annotations but not in species_split.json: {missing}"

files = sorted(fn for fn in os.listdir(AUDIO) if fn.endswith(".flac"))
start = {fn: datetime.strptime(fn[:-5].split("_", 2)[2], "%Y%m%d_%H%M%S") for fn in files}

# link possibly back-to-back recordings (same day, starts <= link_min apart) with union-find
parent = {fn: fn for fn in files}


def root(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


for i, a in enumerate(files):
    for b in files[i + 1:]:
        if start[a].date() == start[b].date() and abs((start[b] - start[a]).total_seconds()) <= args.link_min * 60:
            parent[root(a)] = root(b)
groups = sorted({root(f) for f in files}, key=lambda g: min(start[f] for f in files if root(f) == g))
session_of = {f: groups.index(root(f)) for f in files}

rows = []
for fn in sorted(files, key=lambda f: (session_of[f], start[f], f)):
    _, num, date, time = fn[:-5].split("_")
    n_clips = int(flac_duration(os.path.join(AUDIO, fn)) // CLIP)  # leftover piece at the end is dropped
    for i in range(n_clips):
        t0, t1 = i * CLIP, (i + 1) * CLIP
        present = set()
        for s, e, spc in calls[fn]:
            ov = min(e, t1) - max(s, t0)
            if ov > 0 and ov >= min(0.5, 0.5 * (e - s)):
                present.add(spc)
        known = [int(k in present) for k in KNOWN]
        other = [int(o in present) for o in OTHER]
        n = sum(known) + sum(other)
        rows.append({
            "clip_id": f"{fn[:-5]}_{i:03d}", "file": fn, "site": "unknown", "date": date,
            "rec_start": start[fn].strftime("%H:%M:%S"), "session": session_of[fn],
            "clip_idx": i, "start_s": t0, "end_s": t1,
            **dict(zip(KNOWN, known)), **dict(zip(OTHER, other)), "unidentified": int(UNID in present),
            "n_species": n, "n_known": sum(known), "n_other": sum(other),
            "clip_type": "empty" if n == 0 else "single" if n == 1 else "multi",
        })

with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(f"{len(files)} recordings, {len(groups)} sessions (link <= {args.link_min:g} min), "
      f"{len(rows)} clips -> {OUT}")
