"""Build the shared HSN clip index: split, keep/drop, unknown label and test case.

Same as UHH/scripts/make_test_cases.py, plus one HSN rule: clips with an unidentified ("????")
call are dropped too (the call could be a known species).
Inputs: hsn_clips.csv, session_split.csv, species_split.json (make_split.py).

Per clip:
  split        train / dev / test, from the clip's session
  keep         0 if the clip contains an unknown species of another split, or an unidentified
               call (dropped from everything, never moved), else 1
  drop_reason  foreign_unknown / unidentified / "" (foreign_unknown wins if both)
  unknown      1 if the clip contains an unknown species of its own split
  test_case    (dev and test kept clips only)
    E1  exactly 1 known species, no unknown      E3  unknown species only (no known)
    E2  2+ known species, no unknown             E4  known + unknown species
    empty  no identified bird

Output: hsn_index.csv
"""
import csv, json, os

HERE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

sp = json.load(open(os.path.join(HERE, "species_split.json")))
session_split = {r["session"]: r["split"] for r in csv.DictReader(open(os.path.join(HERE, "session_split.csv")))}
unknown_split = {u: k for k in ("train", "dev", "test") for u in sp[f"{k}_unknown"]}
assert set(unknown_split) == set(sp["unknown_pool"]), "every unknown-pool species needs exactly one split"

rows = list(csv.DictReader(open(os.path.join(HERE, "hsn_clips.csv"))))
for r in rows:
    split = session_split[r["session"]]
    present = [u for u in unknown_split if r[u] == "1"]
    foreign = any(unknown_split[u] != split for u in present)
    unid = r["unidentified"] == "1"
    keep = not (foreign or unid)
    unknown = int(bool(present) and keep)
    nk = int(r["n_known"])
    case = ""
    if split != "train" and keep:
        if unknown:
            case = "E4" if nk else "E3"
        else:
            case = "empty" if nk == 0 else "E1" if nk == 1 else "E2"
    r.update(split=split, keep=int(keep), drop_reason="foreign_unknown" if foreign else "unidentified" if unid else "",
             unknown=unknown, test_case=case)

with open(os.path.join(HERE, "hsn_index.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(f"{len(rows)} clips -> hsn_index.csv")
