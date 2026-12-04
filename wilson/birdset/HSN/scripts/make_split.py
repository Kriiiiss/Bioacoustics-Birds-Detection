"""Assign HSN split units ("sessions", see make_clips.py) and unknown species to train/dev/test.

Same rules and search as UHH/scripts/make_split.py:
  * The unit is the session (linked, possibly back-to-back recordings), so no clip of one
    recording, and no two recordings that could be continuous audio, end up in two splits.
  * Each unknown-pool species belongs to exactly one split (fully segregated).
  * A clip containing an unknown species from another split is dropped later
    (make_test_cases.py), never moved. Clips with unidentified ("????") calls are also
    dropped and are not counted here.

The search (seed 0, RESTARTS random starts + greedy improvement) scores a candidate on
  - total clips and each known species close to 80/10/10,
  - few dropped clips,
  - at least MIN_UNK unknown clips in dev and test, and at least MIN_KNOWN clips of every
    known species in dev and test (HSN is small, so these are hard floors in the score).

Outputs: session_split.csv (session -> split); fills train/dev/test_unknown in species_split.json.
"""
import collections, csv, json, os, random

HERE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SEED, RESTARTS = 0, 2000
SP_FILE = os.path.join(HERE, "species_split.json")
sp = json.load(open(SP_FILE))
KNOWN, UNKNOWN = sp["known"], sp["unknown_pool"]
TARGET = {"train": 0.8, "dev": 0.1, "test": 0.1}
SPLITS = list(TARGET)
MIN_UNK = {"dev": 30, "test": 60}
MIN_KNOWN = 15

rows = [r for r in csv.DictReader(open(os.path.join(HERE, "hsn_clips.csv"))) if r["unidentified"] == "0"]
NS = 1 + max(int(r["session"]) for r in rows)
clips = [0] * NS
recs = [set() for _ in range(NS)]
known_c = [[0] * len(KNOWN) for _ in range(NS)]
unk_c = [collections.Counter() for _ in range(NS)]  # clips per unknown species
unk_clips = [[] for _ in range(NS)]                 # set of unknown species per clip (for drop counts)
info = {}
for r in rows:
    s = int(r["session"])
    clips[s] += 1
    recs[s].add(r["file"])
    info.setdefault(s, (r["date"], r["rec_start"]))
    for i, k in enumerate(KNOWN):
        known_c[s][i] += r[k] == "1"
    us = frozenset(u for u in UNKNOWN if r[u] == "1")
    for u in us:
        unk_c[s][u] += 1
    if us:
        unk_clips[s].append(us)
N = sum(clips)
known_tot = [sum(known_c[s][i] for s in range(NS)) for i in range(len(KNOWN))]


def evaluate(a, g):
    # a clip is dropped if any of its unknown species belongs to another split;
    # it is an unknown clip of its split if all its unknown species belong to that split
    drop, unk = 0, dict.fromkeys(SPLITS, 0)
    for s in range(NS):
        for us in unk_clips[s]:
            if all(g[u] == a[s] for u in us):
                unk[a[s]] += 1
            else:
                drop += 1
    score = 0.0
    for k in SPLITS:
        score += 3 * (sum(clips[s] for s in range(NS) if a[s] == k) / N - TARGET[k]) ** 2
        for i in range(len(KNOWN)):
            n = sum(known_c[s][i] for s in range(NS) if a[s] == k)
            score += (n / known_tot[i] - TARGET[k]) ** 2
            if k != "train" and n < MIN_KNOWN:
                score += (MIN_KNOWN - n) / MIN_KNOWN
    score += 0.5 * drop / N
    for k, m in MIN_UNK.items():
        if unk[k] < m:
            score += (m - unk[k]) / m
    return score, drop, unk


rng = random.Random(SEED)
best = None
for _ in range(RESTARTS):
    a = [rng.choices(SPLITS, list(TARGET.values()))[0] for _ in range(NS)]
    g = {u: rng.choice(SPLITS) for u in UNKNOWN}
    cur = evaluate(a, g)[0]
    improved = True
    while improved:
        improved = False
        for s in range(NS):
            for k in SPLITS:
                if k == a[s]:
                    continue
                old, a[s] = a[s], k
                v = evaluate(a, g)[0]
                if v < cur - 1e-12:
                    cur, improved = v, True
                else:
                    a[s] = old
        for u in UNKNOWN:
            for k in SPLITS:
                if k == g[u]:
                    continue
                old, g[u] = g[u], k
                v = evaluate(a, g)[0]
                if v < cur - 1e-12:
                    cur, improved = v, True
                else:
                    g[u] = old
    if best is None or cur < best[0]:
        best = (cur, a[:], dict(g))

score, a, g = best
_, drop, unk = evaluate(a, g)

with open(os.path.join(HERE, "session_split.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["session", "split", "date", "first_rec_start", "recordings", "clips"])
    for s in range(NS):
        w.writerow([s, a[s], *info[s], len(recs[s]), clips[s]])

for k in SPLITS:
    sp[f"{k}_unknown"] = sorted(u for u in UNKNOWN if g[u] == k)
sp.pop("note", None)
sp.update(seed=SEED, link_min=10, split_unit="session = same-day recordings with starts <= 10 min apart, linked")
json.dump(sp, open(SP_FILE, "w"), indent=2)

print(f"best score {score:.4f}")
for k in SPLITS:
    n = sum(clips[s] for s in range(NS) if a[s] == k)
    print(f"{k:5s} sessions {sum(1 for x in a if x == k):2d}  recordings {sum(len(recs[s]) for s in range(NS) if a[s] == k):3d}  "
          f"clips {n:5d} ({100 * n / N:.1f}%)  unknown clips {unk[k]:3d}  species {sp[f'{k}_unknown']}")
print("known species clips (train / dev / test):")
for i, kn in enumerate(KNOWN):
    c = [sum(known_c[s][i] for s in range(NS) if a[s] == k) for k in SPLITS]
    print(f"  {kn:7s} {c[0]:5d} {c[1]:4d} {c[2]:4d}   ({100 * c[1] / known_tot[i]:.0f}% / {100 * c[2] / known_tot[i]:.0f}%)")
print(f"clips to drop (unknown species of another split): {drop}")
