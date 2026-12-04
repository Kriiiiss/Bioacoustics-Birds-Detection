"""Check that every clip of the label files has its mel spectrogram:  python check_data.py [hsn] [uhh]

Data folder as in run_v.py: $BIRDSET_DATA, else birdset/ next to this file, else ../Birdset. Per dataset it needs
<DATASET>/<dataset>_labels.csv, <dataset>_index.csv, species_split.json and data/mels/<clip_id>.npy (128 x 500
float16 log-mel, from birdset/<DATASET>/scripts/make_mels.py).
"""
import csv, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BIRDSET = next(p for p in (os.path.join(HERE, "birdset"), os.path.join(HERE, "..", "Birdset")) if os.path.isdir(p))
DATA_ROOT = os.environ.get("BIRDSET_DATA") or BIRDSET
ok = True
for ds in sys.argv[1:] or ["hsn", "uhh"]:
    d = os.path.join(DATA_ROOT, ds.upper())
    rows = list(csv.DictReader(open(os.path.join(d, f"{ds}_labels.csv"))))
    mel = os.path.join(d, "data", "mels")
    missing = [r["clip_id"] for r in rows if not os.path.exists(os.path.join(mel, r["clip_id"] + ".npy"))]
    by_split = {s: sum(r["split"] == s for r in rows) for s in ("train", "dev", "test")}
    print(f"{ds}: {len(rows)} clips in {ds}_labels.csv {by_split}; mels in {mel}: {len(missing)} missing"
          + (f" (first: {missing[:3]})" if missing else ""))
    if missing:
        ok = False
        continue
    x = np.load(os.path.join(mel, rows[0]["clip_id"] + ".npy"))
    print(f"  sample {rows[0]['clip_id']}: shape {x.shape} dtype {x.dtype} (expected (128, 500) float16)")
    ok &= x.shape == (128, 500) and x.dtype == np.float16
print("data OK" if ok else "data NOT ready")
sys.exit(0 if ok else 1)
