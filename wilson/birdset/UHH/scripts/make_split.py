"""Assign recording sessions and unknown species to train/dev/test.

Rules
  * The unit is the recording session (see make_clips.py), so clips from one
    stretch of recording never end up in two splits.
  * Each of the 16 unknown species belongs to exactly one split.
  * A clip containing an unknown species from another split is dropped later
    (make_test_cases.py), never moved.

The search (seed 0, 400 random starts + greedy improvement) scores a candidate on
  - total clips and each known species close to 80/10/10,
  - few dropped clips,
  - at least 60 unknown clips in dev and 120 in test.

Outputs: session_split.csv (session -> split), species_split.json.
"""
import collections, csv, json, os, random

HERE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SEED, RESTARTS = 0, 400
KNOWN = ["hawama", "iiwi", "ercfra", "apapan", "houfin", "skylar", "warwhe1", "reblei", "omao"]
UNKNOWN = ["melthr", "akepa1", "hawcre", "jabwar", "hawhaw", "elepai", "yefcan", "norcar",
           "calqua", "wiltur", "chukar", "palila", "kalphe", "comwax", "blkfra", "hawgoo"]
TARGET = {"train": 0.8, "dev": 0.1, "test": 0.1}
SPLITS = list(TARGET)
MIN_UNK = {"dev": 60, "test": 120}

rows = list(csv.DictReader(open(os.path.join(HERE, "uhh_clips.csv"))))
NS = 1 + max(int(r["session"]) for r in rows)
clips = [0] * NS
known_c = [[0] * len(KNOWN) for _ in range(NS)]
unk_c = [collections.Counter() for _ in range(NS)]
info = {}
for r in rows:
    s = int(r["session"])
    clips[s] += 1
    info.setdefault(s, (r["site"], r["date"], r["rec_start"]))
    for i, k in enumerate(KNOWN):
        known_c[s][i] += r[k] == "1"
    for u in UNKNOWN:
        if r[u] == "1":
            unk_c[s][u] += 1
N = sum(clips)
known_tot = [sum(known_c[s][i] for s in range(NS)) for i in range(len(KNOWN))]


def evaluate(a, g):
    drop = sum(n for s in range(NS) for u, n in unk_c[s].items() if g[u] != a[s])
    unk = {k: sum(n for s in range(NS) for u, n in unk_c[s].items() if g[u] == a[s] == k) for k in SPLITS}
    score = 0.0
    for k in SPLITS:
        score += 3 * (sum(clips[s] for s in range(NS) if a[s] == k) / N - TARGET[k]) ** 2
        for i in range(len(KNOWN)):
            score += (sum(known_c[s][i] for s in range(NS) if a[s] == k) / known_tot[i] - TARGET[k]) ** 2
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

_, a, g = best
_, drop, unk = evaluate(a, g)

with open(os.path.join(HERE, "session_split.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["session", "split", "site", "date", "first_rec_start", "clips"])
    for s in range(NS):
        w.writerow([s, a[s], *info[s], clips[s]])

split = {"seed": SEED, "session_gap_min": 30, "known": KNOWN}
for k in SPLITS:
    split[f"{k}_unknown"] = sorted(u for u in UNKNOWN if g[u] == k)
json.dump(split, open(os.path.join(HERE, "species_split.json"), "w"), indent=2)

for k in SPLITS:
    n = sum(clips[s] for s in range(NS) if a[s] == k)
    print(f"{k:5s} sessions {sum(1 for s in a if s == k):2d}  clips {n:5d} ({100 * n / N:.1f}%)  "
          f"unknown clips {unk[k]:4d}  species {split[f'{k}_unknown']}")
print(f"clip-species occurrences to drop: {drop}")
