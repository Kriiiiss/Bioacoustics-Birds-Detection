"""Condensed label file for the models: kept clips only, 7 known species + 1 unknown.

Columns: clip_id, session, time (clip start), split, 7 known species, unknown,
n_species, eval_type (E1/E2/E3/E4/empty, filled for every split).
M1 training clips: split == train and n_species == 1.
Output: hsn_labels.csv
"""
import csv, json, os
from datetime import datetime, timedelta

HERE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
KNOWN = json.load(open(os.path.join(HERE, "species_split.json")))["known"]

out = []
for r in csv.DictReader(open(os.path.join(HERE, "hsn_index.csv"))):
    if r["keep"] != "1":
        continue
    t = datetime.strptime(r["date"] + r["rec_start"], "%Y%m%d%H:%M:%S") + timedelta(seconds=float(r["start_s"]))
    nk, unk = int(r["n_known"]), int(r["unknown"])
    if unk:
        ev = "E4" if nk else "E3"
    else:
        ev = "empty" if nk == 0 else "E1" if nk == 1 else "E2"
    out.append({"clip_id": r["clip_id"], "session": r["session"], "time": t.strftime("%Y-%m-%d %H:%M:%S"),
                "split": r["split"], **{k: r[k] for k in KNOWN}, "unknown": unk,
                "n_species": r["n_species"], "eval_type": ev})

with open(os.path.join(HERE, "hsn_labels.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0]))
    w.writeheader()
    w.writerows(out)
print(f"{len(out)} clips -> hsn_labels.csv")
