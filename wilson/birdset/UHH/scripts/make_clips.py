"""Cut UHH S01/S02 recordings into non-overlapping 5 s clips and label each clip.

A species counts as present in a clip if its call overlaps the clip by
>= 0.5 s, or by >= half the call when the call is shorter than 1 s.
Recordings are grouped into sessions: consecutive recordings at one site with
no gap over 30 minutes. The session is the unit of the train/dev/test split.
Output: uhh_clips.csv (one row per clip).

Usage: python scripts/make_clips.py --uhh_dir /path/to/UHH
       (or set the UHH_DIR environment variable). The UHH folder must contain
       annotations.csv and soundscape_data/.
"""
import argparse, csv, os, collections, sys
from datetime import datetime

ap = argparse.ArgumentParser()
ap.add_argument("--uhh_dir", default=os.environ.get("UHH_DIR"),
                help="UHH dataset folder (default: $UHH_DIR)")
UHH = ap.parse_args().uhh_dir
if not UHH or not os.path.isfile(os.path.join(UHH, "annotations.csv")):
    sys.exit(f"UHH folder not found ({UHH!r}). Pass --uhh_dir or set UHH_DIR to the folder "
             "containing annotations.csv and soundscape_data/.")
OUT = os.path.join(os.path.dirname(__file__), "..", "uhh_clips.csv")
CLIP = 5.0
SESSION_GAP_MIN = 30
KNOWN = ["hawama", "iiwi", "ercfra", "apapan", "houfin", "skylar", "warwhe1", "reblei", "omao"]
SITES = ("S01", "S02")


def flac_duration(path):
    b = open(path, "rb").read(26)
    v = int.from_bytes(b[18:26], "big")
    sr = v >> 44
    return (v & ((1 << 36) - 1)) / sr


calls = collections.defaultdict(list)
for r in csv.DictReader(open(os.path.join(UHH, "annotations.csv"), encoding="utf-8-sig")):
    calls[r["Filename"]].append((float(r["Start Time (s)"]), float(r["End Time (s)"]), r["Species eBird Code"]))

# Non-known species at S01/S02, most-labelled first; each gets its own 0/1 column.
other_counts = collections.Counter(
    sp for fn, cs in calls.items() if fn.split("_")[2] in SITES for _, _, sp in cs if sp not in KNOWN)
OTHER = [sp for sp, _ in other_counts.most_common()]

files = [fn for fn in os.listdir(os.path.join(UHH, "soundscape_data")) if fn.split("_")[2] in SITES]
files.sort(key=lambda fn: (fn.split("_")[2], fn.split("_")[3] + fn.split("_")[4]))

rows, session, prev = [], -1, None
for fn in files:
    _, num, site, date, time = fn[:-5].split("_")
    dur = flac_duration(os.path.join(UHH, "soundscape_data", fn))
    n_clips = int(dur // CLIP)  # leftover piece at the end is dropped
    start = datetime.strptime(date + time, "%Y%m%d%H%M%S")
    if prev is None or prev[0] != site or (start - prev[1]).total_seconds() / 60 - prev[2] > SESSION_GAP_MIN:
        session += 1
    prev = (site, start, n_clips * CLIP / 60)
    for i in range(n_clips):
        t0, t1 = i * CLIP, (i + 1) * CLIP
        present = set()
        for s, e, sp in calls[fn]:
            ov = min(e, t1) - max(s, t0)
            if ov > 0 and ov >= min(0.5, 0.5 * (e - s)):
                present.add(sp)
        known = [int(k in present) for k in KNOWN]
        other = [int(o in present) for o in OTHER]
        n = len(present)
        rows.append({
            "clip_id": f"{fn[:-5]}_{i:03d}", "file": fn, "site": site, "date": date,
            "site_date": f"{site}_{date}", "rec_start": start.strftime("%H:%M:%S"), "session": session,
            "clip_idx": i, "start_s": t0, "end_s": t1,
            **dict(zip(KNOWN, known)),
            **dict(zip(OTHER, other)),
            "n_species": n, "n_known": sum(known), "n_other": sum(other),
            "clip_type": "empty" if n == 0 else "single" if n == 1 else "multi",
        })

with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(f"{len(rows)} clips -> {os.path.abspath(OUT)}")
