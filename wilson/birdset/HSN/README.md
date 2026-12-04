# HSN (High Sierra Nevada) preprocessing

Third dataset, built with the same pipeline as UHH (`../UHH/README.md`): 5 s clips, same
presence rule, same log-mel settings, known species + one `unknown` output, E1-E4 / empty test cases.

## Data

100 ten-minute recordings (32 kHz FLAC, 2015-07-08 to 07-12, 06:08-09:21 PDT) from **10 lakes**
in Sequoia and Kings Canyon National Parks, recorded in parallel; the lake of each recording is
not given (`description (1).pdf`). 10,975 box annotations, 21 species + `????` (unidentified).
Raw files keep the download names (`annotations (1).csv`, `soundscape_data (1)/` ...); the scripts
accept both these and the plain names.

Audio is not in git. Put the FLACs in `HSN/soundscape_data (1)/` (or `soundscape_data/`).

## Labels (`species_split.json`)

- **7 known species** (present in >= 10 of the 100 recordings):
  whcspa, amepip, rocwre, gcrfin, clanut, herthr, daejun
- **14 unknown species**, each in exactly one split:
  - train: amerob, brebla, casfin, mallar3, orcwar, yelwar, yerwar
  - dev: foxspa, sposan, warvir
  - test: dusfly, moublu, mouchi, norfli
- Present in a clip if the call overlaps it by >= 0.5 s (or >= half the call if shorter than 1 s).
- Clips with a `????` call are dropped (459), as are clips with another split's unknown species (76).

## Split

No sessions are given, and recordings from different lakes overlap in time. Same-day recordings
whose start times are <= 10 min apart could be continuous audio from one lake, so they are linked;
each linked group is one unit (21 units, `session` column). Whole units go to one split, found by the
same search as UHH (`scripts/make_split.py`, seed 0): 13 / 5 / 3 units, 73 / 11 / 16 recordings.
No recording, and no possibly back-to-back pair of recordings, spans two splits.

| | E1 | E2 | E3 | E4 | empty | total |
|---|---|---|---|---|---|---|
| train | 3,267 | 470 | 63 | 89 | 4,424 | 8,313 |
| dev | 417 | 96 | 27 | 3 | 728 | 1,271 |
| test | 547 | 126 | 39 | 22 | 1,129 | 1,863 |

Train clips with 0-1 species (the M1 pool): 7,752; all train clips: 8,313. Dev E4 (3 clips) and E3 are
too small to read much into; herthr has only 10 dev clips.

## Files

| File | Contents |
|---|---|
| `hsn_labels.csv` | **What the models use.** Kept clips: `clip_id, session, time, split`, 7 known + `unknown`, `n_species`, `eval_type` |
| `hsn_index.csv` | Every clip, every species column, `keep`, `drop_reason`, `test_case` |
| `hsn_clips.csv` | Raw per-clip labels and units (before the split) |
| `session_split.csv` | Unit -> split |
| `species_split.json` | Known species, unknown pool and per-split unknowns |
| `norm_stats.json` | Mean/std per mel band from all train clips; `band_std` floored at 0.45 (unfloored in `band_std_raw`) |
| `norm_stats_m1.json` | Same, from the M1 pool only |
| `data/mels/<clip_id>.npy` | Log-mel 128 x 500 float16, 11,982 clips (**not in git**, 1.5 GB) |

HSN audio is much quieter than UHH (mean log-mel -8.2 vs -5.1), so always normalise HSN with its own stats.

The top two mel bands (~15-16 kHz) are almost constant in HSN (std 0.13 and 0.34; every UHH and ACAD band is
>= 0.49), so dividing by their std turns the occasional sound there into values up to z = 69, which destabilised
training. `band_std` is therefore floored at 0.45 for every dataset (only these two HSN bands change): the worst
value drops to z = 20 and no train clip exceeds 30. If you compute your own per-band stats, apply the same floor.

## Rebuilding

From the repo root, in order (Python with `numpy torch`; ffmpeg from `imageio-ffmpeg` or on PATH):

```bash
python HSN/scripts/make_clips.py       # hsn_clips.csv (needs species_split.json known + unknown_pool)
python HSN/scripts/make_split.py       # session_split.csv, per-split unknowns (~2.5 min)
python HSN/scripts/make_test_cases.py  # hsn_index.csv
python HSN/scripts/make_labels.py      # hsn_labels.csv
python HSN/scripts/make_mels.py        # data/mels/ (~8 min)
python HSN/scripts/make_norm_stats.py  # norm_stats.json, norm_stats_m1.json
```
