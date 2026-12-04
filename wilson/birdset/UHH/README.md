# CS230 BirdSet: open-set bird detection on UHH soundscapes

Shared data preprocessing for our CS230 project (M1 baseline CNN, M2 multi-species
training, M4 CNN-LSTM). Everyone uses the same clips, split, labels and
normalisation; models differ only in which training clips they use and the architecture.

## Data

UHH Hawaiian soundscapes (the dataset behind BirdSet's UHH test set): 32 kHz FLAC recordings with
`annotations.csv`. We use sites **S01 and S02** only (556 recordings), cut into
non-overlapping **5 s clips** (33,791 clips).

Download the UHH dataset separately, then point the scripts at it:

```bash
export UHH_DIR=/path/to/UHH        # folder with annotations.csv and soundscape_data/
```

## Labels

- **9 known species:** hawama, iiwi, ercfra, apapan, houfin, skylar, warwhe1, reblei, omao
- **16 unknown species**, each assigned to exactly one split (`species_split.json`):
  - train: akepa1, chukar, elepai, hawcre, hawgoo, hawhaw, norcar, palila, wiltur
  - dev: calqua, melthr
  - test: blkfra, comwax, jabwar, kalphe, yefcan
- A species is present in a clip if its call overlaps the clip by >= 0.5 s
  (or by >= half the call for calls shorter than 1 s).

## Split

The unit is the **recording session**: consecutive recordings at one site with no gap over
30 minutes (63 sessions). Whole sessions go to train/dev/test (44/11/8 sessions,
~80/10/10 of clips and of each known species). Clips containing an unknown species that
belongs to another split are dropped (756 clips), never moved, so no species and no
session spans two splits. Rebuilt deterministically by `scripts/make_split.py` (seed 0).

## Files

| File | Contents |
|---|---|
| `uhh_labels.csv` | **What the models use.** Kept clips only: `clip_id, session, time, split`, 9 known species + `unknown` (0/1), `n_species`, `eval_type` |
| `uhh_index.csv` | Full table: every clip, every species column, `keep`, `test_case` |
| `uhh_clips.csv` | Raw per-clip labels and session ids (before the split) |
| `session_split.csv` | Session -> split |
| `species_split.json` | Known and per-split unknown species |
| `norm_stats.json` | Train-only mean/std, per mel band (`band_mean`, `band_std`) and overall. `band_std` is floored at 0.45 (`std_floor`; unfloored values in `band_std_raw`), see `../HSN/README.md`; no UHH band is that low |
| `data/mels/<clip_id>.npy` | Log-mel spectrograms, 128 x 500 float16 (**not in git**, 4.2 GB) |
| `uhh_m1_train.csv`, `uhh_dev.csv`, `uhh_test.csv` | M1 sets: train = single-species + empty train clips, max 500 per class (seed 0, `scripts/make_m1_sets.py`); dev/test = all clips |
| `data/mels_m1/<clip_id>.npy` | Only the spectrograms of those three sets (10,956 clips, 1.40 GB, **not in git**) for uploading |

**Test cases** (`eval_type`): E1 = one known species, E2 = 2+ known, E3 = unknown only,
E4 = known + unknown, `empty` = no birds.

| | train | dev | test |
|---|---|---|---|
| E1 | 11,967 | 1,622 | 1,567 |
| E2 | 6,641 | 850 | 724 |
| E3 | 189 | 65 | 52 |
| E4 | 963 | 90 | 68 |
| empty | 6,678 | 782 | 777 |

## Using it

```python
import json, numpy as np, pandas as pd

labels = pd.read_csv("uhh_labels.csv")
st = json.load(open("norm_stats.json"))
m, s = np.array(st["band_mean"])[:, None], np.array(st["band_std"])[:, None]

def load(clip_id, mel_dir="data/mels"):
    return (np.load(f"{mel_dir}/{clip_id}.npy").astype(np.float32) - m) / s   # (128, 500)

m1_train = labels[(labels.split == "train") & (labels.n_species == 1)]   # 12,152 clips
test = labels[labels.split == "test"]                                     # group by eval_type
```

## Rebuilding everything

Python 3.11 with `numpy torch imageio-ffmpeg` (ffmpeg is used to decode FLAC because
libsndfile fails on ~130 of these files).

```bash
python scripts/make_clips.py --uhh_dir $UHH_DIR   # 5 s clips, labels, sessions
python scripts/make_split.py                      # session + unknown-species split (~35 s)
python scripts/make_test_cases.py                 # uhh_index.csv
python scripts/make_labels.py                     # uhh_labels.csv
python scripts/make_mels.py --uhh_dir $UHH_DIR    # spectrograms (~4 min on CPU)
python scripts/make_norm_stats.py                 # norm_stats.json
```

Spectrogram settings: 32 kHz (no resampling), 1024-point FFT, 320-sample (10 ms) hop,
Hann window, 128 HTK mel bands 50 Hz-16 kHz, `log(power + 1e-6)`.

## Related

Team repo (CS230 starter code): https://github.com/Kriiiiss/Bioacoustics-Birds-Detection
