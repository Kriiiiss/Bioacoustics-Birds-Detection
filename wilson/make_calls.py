"""Write the call boxes of every labelled clip, for the frame runs:  birdset/<DATASET>/<dataset>_calls.csv

    python make_calls.py --uhh_ann /path/to/UHH/annotations.csv --hsn_ann "/path/to/HSN/annotations (1).csv"

The outputs are committed, so the frame runs do not need the raw annotations; this script only documents how they
were made (and can rebuild them). One row per (clip, call) for every call that overlaps a labelled clip at all:
  clip_id, species, role, start_s, end_s, counted
  start_s, end_s  the call clipped to the clip, in seconds from the clip start (0-5)
  role     known / train_unknown / dev_unknown / test_unknown / unidentified (HSN "????")
  counted  1 if the call meets the clip-labelling rule of make_clips.py (overlap >= 0.5 s, or >= half the call when
           the call is shorter than 1 s), so it is behind a 1 in the clip's labels; 0 if it overlaps the clip by less
The script checks, clip by clip, that the species of the counted calls are exactly the species in <dataset>_index.csv.
"""
import argparse, collections, csv, json, os

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--uhh_ann", help="UHH annotations.csv")
ap.add_argument("--hsn_ann", help="HSN annotations.csv (downloaded as 'annotations (1).csv')")
ap.add_argument("--data", default=os.path.join(HERE, "birdset"), help="folder with UHH/ and HSN/ (label files)")
args = ap.parse_args()
CLIP = 5.0

for ds, ann in (("uhh", args.uhh_ann), ("hsn", args.hsn_ann)):
    if not ann:
        continue
    d = os.path.join(args.data, ds.upper())
    sp = json.load(open(os.path.join(d, "species_split.json")))
    role = {s: r for r in ("known", "train_unknown", "dev_unknown", "test_unknown") for s in sp[r]}
    role["????"] = "unidentified"
    calls = collections.defaultdict(list)
    for r in csv.DictReader(open(ann, encoding="utf-8-sig")):
        calls[r["Filename"]].append((float(r["Start Time (s)"]), float(r["End Time (s)"]), r["Species eBird Code"]))
    index = {r["clip_id"]: r for r in csv.DictReader(open(os.path.join(d, f"{ds}_index.csv")))}
    labelled = list(csv.DictReader(open(os.path.join(d, f"{ds}_labels.csv"))))
    species_cols = [s for s in role if s in next(iter(index.values()))]
    out, bad, per_role = [], [], collections.Counter()
    for lr in labelled:
        ix = index[lr["clip_id"]]
        t0 = float(ix["start_s"])
        t1 = t0 + CLIP
        counted_species = set()
        for s, e, spc in calls[ix["file"]]:
            ov = min(e, t1) - max(s, t0)
            if ov <= 0:
                continue
            counted = ov >= min(0.5, 0.5 * (e - s))
            if counted:
                counted_species.add(spc)
            if spc not in role:
                raise SystemExit(f"{ds}: species {spc} is in the annotations but not in species_split.json")
            out.append({"clip_id": lr["clip_id"], "species": spc, "role": role[spc],
                        "start_s": f"{max(s, t0) - t0:.3f}", "end_s": f"{min(e, t1) - t0:.3f}",
                        "counted": int(counted)})
            per_role[(role[spc], int(counted), lr["split"])] += 1
        labels = {s for s in species_cols if ix[s] == "1"}
        if counted_species - {"????"} != labels:
            bad.append((lr["clip_id"], sorted(counted_species), sorted(labels)))
    if bad:
        raise SystemExit(f"{ds}: {len(bad)} clips whose counted calls disagree with the index, e.g. {bad[:3]}")
    path = os.path.join(d, f"{ds}_calls.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(f"{ds}: {len(labelled)} labelled clips, {len(out)} calls -> {path}; counted calls match the index labels")
    for k in sorted(per_role):
        print(f"  {k[2]:5s} {k[0]:13s} counted={k[1]}: {per_role[k]}")
