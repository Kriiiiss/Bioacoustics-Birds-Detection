"""Build the shared clip index: split, keep/drop, unknown label and test case.

Inputs: uhh_clips.csv, session_split.csv, species_split.json (make_split.py).

Per clip:
  split    train / dev / test, from the clip's session
  keep     0 if the clip contains an unknown species that belongs to another
           split (dropped from everything, never moved), else 1
  unknown  1 if the clip contains an unknown species of its own split
  test_case (dev and test clips only; empty for train and dropped clips)
    E1     exactly 1 known species, no unknown
    E2     2+ known species, no unknown
    E3     unknown species only (no known)
    E4     known + unknown species
    empty  no birds

Output: uhh_index.csv
"""
import csv, json, os

HERE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

sp = json.load(open(os.path.join(HERE, "species_split.json")))
session_split = {r["session"]: r["split"] for r in csv.DictReader(open(os.path.join(HERE, "session_split.csv")))}
unknown_split = {u: k for k in ("train", "dev", "test") for u in sp[f"{k}_unknown"]}

rows = list(csv.DictReader(open(os.path.join(HERE, "uhh_clips.csv"))))
for r in rows:
    split = session_split[r["session"]]
    present = [u for u in unknown_split if r[u] == "1"]
    foreign = any(unknown_split[u] != split for u in present)
    unknown = int(bool(present) and not foreign)
    nk = int(r["n_known"])
    case = ""
    if split != "train" and not foreign:
        if unknown:
            case = "E4" if nk else "E3"
        else:
            case = "empty" if nk == 0 else "E1" if nk == 1 else "E2"
    r.update(split=split, keep=int(not foreign), unknown=unknown, test_case=case)

with open(os.path.join(HERE, "uhh_index.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(f"{len(rows)} clips -> uhh_index.csv")
