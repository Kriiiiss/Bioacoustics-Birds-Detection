"""Write the fixed M1 train / dev / test clip lists.

Train: single-species train clips (n_species == 1) plus empty clips, grouped into classes
       (each known species, 'unknown', 'empty'); at most MAX_PER_CLASS clips per class are
       drawn at random (seed 0). Smaller classes keep all their clips, with no repeats.
Dev / test: every kept clip of that split (never subsampled).

Each output has the same columns as the labels file, plus `class` for the train file.
Usage: python scripts/make_m1_sets.py [--max 500] [--seed 0]
"""
import argparse, csv, glob, json, os, random
from collections import defaultdict

HERE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ap = argparse.ArgumentParser()
ap.add_argument("--max", type=int, default=500)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

labels_path = glob.glob(os.path.join(HERE, "*_labels.csv"))
labels_path = [p for p in labels_path if "by_" not in os.path.basename(p)][0]
prefix = os.path.basename(labels_path).split("_")[0]
known = json.load(open(os.path.join(HERE, "species_split.json")))["known"]
rows = list(csv.DictReader(open(labels_path)))
fields = list(rows[0])


def clip_class(r):
    if r["n_species"] == "0":
        return "empty"
    if r["unknown"] == "1":
        return "unknown"
    return next(k for k in known if r[k] == "1")


pools = defaultdict(list)
for r in rows:
    if r["split"] == "train" and r["n_species"] in ("0", "1"):
        pools[clip_class(r)].append(r)

rng = random.Random(args.seed)
train = []
for c in known + ["unknown", "empty"]:
    pool = sorted(pools[c], key=lambda r: r["clip_id"])
    picked = rng.sample(pool, min(args.max, len(pool)))
    train += [dict(r, **{"class": c}) for r in picked]
    print(f"  {c:8s} {len(picked):4d} of {len(pool)}")
train.sort(key=lambda r: r["clip_id"])

out = {
    f"{prefix}_m1_train.csv": (train, fields + ["class"]),
    f"{prefix}_dev.csv": ([r for r in rows if r["split"] == "dev"], fields),
    f"{prefix}_test.csv": ([r for r in rows if r["split"] == "test"], fields),
}
for name, (data, cols) in out.items():
    with open(os.path.join(HERE, name), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(data)
    print(f"{name}: {len(data)} clips")
