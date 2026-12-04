"""HSN normalisation statistics from TRAINING clips only (copy of UHH/scripts/make_norm_stats.py).

split == train in hsn_labels.csv -> norm_stats.json. Also norm_stats_m1.json from the M1 pool only
(train clips with 0 or 1 species), for runs that normalise with M1-only stats.

Saves norm_stats.json with
  band_mean, band_std : 128 values, one per mel band (recommended); band_std is floored at STD_FLOOR
  band_std_raw        : band_std before the floor
  mean, std           : single scalars over everything
Use in the dataloader:  x = (x - band_mean[:, None]) / band_std[:, None]
All train clips (empty, single, multi) are used, so M1, M2 and M4 share the same stats.
"""
import csv, json, os

import numpy as np

HERE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MEL_DIR = os.path.join(HERE, "data", "mels")
# Floor on band_std (log-mel units), the same for every dataset. A near-silent band has a tiny std, and
# normalising by it blows up any sound that does reach it (HSN's top two bands, std 0.13 and 0.34, gave
# z-scores up to ~70). 0.45 is just under the smallest band std of UHH (0.76) and ACAD (0.49), so only HSN changes.
STD_FLOOR = 0.45

rows = [r for r in csv.DictReader(open(os.path.join(HERE, "hsn_labels.csv"))) if r["split"] == "train"]


def stats(ids, source, out_name):

    s = np.zeros(128, dtype=np.float64)
    ss = np.zeros(128, dtype=np.float64)
    n = 0
    for i, cid in enumerate(ids, 1):
        x = np.load(os.path.join(MEL_DIR, cid + ".npy")).astype(np.float64)  # (128, 500)
        s += x.sum(1)
        ss += (x ** 2).sum(1)
        n += x.shape[1]
        if i % 5000 == 0:
            print(f"{i}/{len(ids)}", flush=True)

    band_mean = s / n
    band_std_raw = np.sqrt(ss / n - band_mean ** 2)
    band_std = np.maximum(band_std_raw, STD_FLOOR)
    mean = s.sum() / (n * 128)
    std = float(np.sqrt(ss.sum() / (n * 128) - mean ** 2))

    json.dump({"n_clips": len(ids), "source": source,
               "mean": float(mean), "std": std,
               "band_mean": band_mean.round(6).tolist(), "band_std": band_std.round(6).tolist(),
               "std_floor": STD_FLOOR, "band_std_raw": band_std_raw.round(6).tolist()},
              open(os.path.join(HERE, out_name), "w"), indent=1)
    print(f"{len(ids)} train clips; global mean {mean:.3f} std {std:.3f}; "
          f"raw band std range {band_std_raw.min():.3f}-{band_std_raw.max():.3f}, "
          f"{int((band_std_raw < STD_FLOOR).sum())} band(s) floored at {STD_FLOOR}")


stats([r["clip_id"] for r in rows], "hsn_labels.csv split == train", "norm_stats.json")
stats([r["clip_id"] for r in rows if r["n_species"] in ("0", "1")],
      "hsn_labels.csv split == train, n_species 0-1 (M1 pool)", "norm_stats_m1.json")
