# Wilson's experiments: please run them on your GPU

**For Jing (and Jing's Claude).** Branch `wilson` of this repo. The `wilson/` folder holds Wilson's whole pipeline
(code, data lists, splits) and 32 training runs that need a faster GPU than Wilson's laptop: 16 runs and their 16
"frame twins". This is a copy of `wilson/README.md` (on branch `wilson`); paths below are relative to `wilson/`.

**Please run the two smoke tests first** (in "Short version", a minute or two each). The 16 original runs were
smoke-tested on Wilson's laptop before the frame code was added. The frame code is new: its frame targets were
checked against the clip labels on every train clip, but nothing has trained with it yet. If a smoke test fails, a
minimal fix is fine: commit it on its own and mention it in your logger note.

## Short version

```bash
git fetch origin && git checkout wilson && cd wilson
pip install torch numpy imageio-ffmpeg      # a CUDA build of torch; no sklearn needed
# make or link the mel spectrograms (see "Data"), then:
python check_data.py                        # must end with "data OK"
python run_v.py --dataset hsn --variant v3 --epochs 2 --max_batches 3 --frame_w 1 --out smoke_v3
python run_replica.py --dataset hsn --model slim --train_set m1 --schedule warmup_linear --epochs 2 \
    --full_epochs --clip_grad 5 --max_batches 3 --frame_w 1 --out smoke_m1
rm -rf smoke_v3 smoke_m1                    # smoke tests: a minute or two each
TORCH_THREADS=8 python run_all.py jobs.txt  # all 32 runs; after any interruption run the same command again
python report.py                            # writes report.html
```

Then push the results back (see "What to send back").

## The 32 runs (`jobs.txt`)

8 models, each on HSN and on UHH (16 runs), then each of these 16 again as a frame twin (`--frame_w 1`):

| Model | Script and flags (see `jobs.txt`) | What it is |
|---|---|---|
| M1 | `run_replica.py --model slim --train_set m1` | SlimCNN (our small CNN, `birdset/models/common.py`) on the train clips with 0 or 1 species |
| M1.5 | `run_replica.py --model slim --train_set m2` | SlimCNN on all train clips |
| M2 | `run_v.py --variant m2 --tmix_p 0` | ImprovedBirdCNN (team `model.py`, 1.35M params) on all train clips; outputs: known species + Unknown; no mixing |
| M3 | `run_v.py --variant m3 --tmix_p 0.25 --rank_fn relu` | M2 + the team's matched-pair rank loss `0.25 * relu(1 + s_neg - s_pos)` on the Unknown logit (E2/E4 pairs, team `m3_ranking.py`) + targeted mixing |
| M3' | `run_v.py --variant m3 --tmix_p 0.25 --rank_fn tanh` | As M3, with `0.25 * tanh(1 + s_neg - s_pos)` in place of relu |
| V1 | `run_v.py --variant v1 --tmix_p 0.25` | ImprovedBirdCNN with known species + P(>=1 species), no Unknown output; + targeted mixing |
| V2 | `run_v.py --variant v2 --tmix_p 0.25` | V1 + P(>=2 species) |
| V3 | `run_v.py --variant v3 --tmix_p 0.25` | V1 + P(>=2) + P(>=3) |

For V1-V3 the Unknown score is computed: `max_k P'(>=k) * (1 - k-th highest known probability)`, where P' is the
running minimum over k (so it never rises with k). Species count = distinct species in the clip, known or not.

**Shared settings (both scripts):** 40 epochs; learning-rate warmup over epoch 1, then linear decay to 0, set per
batch; Adam, lr 1e-3; batch 16; gradient-norm clipping at 5; seed 0; the team's augmentation (gain, cyclic time
shift, 2 time masks and 2 frequency masks); per-band normalisation from the 0-1-species train clips (std floored at
0.45); no early stopping; every epoch saved (`ckpt_epXX.pt`, exact resume); known and Unknown thresholds chosen on
dev after every epoch. At the end each run scores two epochs on test: the epoch with the best dev known macro-AP
(files `*_valap.*`) and the epoch the val-loss / patience-4 rule picks (`*_valloss.*`).

**Targeted mixing** (`--tmix_p 0.25`: M3, M3', V1-V3; training only). Each empty or E1 train clip, with probability
0.25, gets a random E3 train clip added in the power domain (partner gain uniform in +-1 in natural-log power). That
makes a new E3 (empty + E3) or E4 (E1 + E3) example. Labels are the union of both clips (Unknown = 1); for V the
count is the number of distinct species. There are only 189 E3 train clips on UHH and 63 on HSN, so each is reused
many times. With mixing, about 22% (UHH) and 25% (HSN) of training clips contain an unknown species, against 4% and
2% without it.

Clip types: E1 = one known species, E2 = two or more known, E3 = unknown species only, E4 = known + unknown,
empty = no birds.

HSN has only 8 matched E2/E4 pairs on this split, so on HSN, M3 and M3' are close to M2 + targeted mixing.

## Frame runs (`--frame_w 1`, folders `results_*_frame_lin40`)

Both CNNs keep 31 time frames of 160 ms before they pool over time (four 2x2 pools: 500 mel frames -> 31). A clip
score cannot tell whether an unknown bird calls at the same moment as a known one or at another time; in the test
sets, 60% of UHH's unknown calls and 83% of HSN's never overlap a known call in time. A frame twin is its run
plus two things (code in `frames.py`):

1. **Frame-level loss** (weight 1, added to the unchanged clip loss): a score per frame for each known species and
   for Unknown (M*) or each count level (V*), trained against the annotated call start/end times
   (`birdset/<DATASET>/<dataset>_calls.csv`). A frame is positive if a call covers any part of it; for count level
   k, if calls of at least k distinct species do. Left out of the frame loss: frames covered by calls that are not
   behind the clip labels (shorter overlap than the labelling rule, dev/test-unknown species, HSN "????" calls), for
   the outputs such a call could change, and frames at least half hidden by a time mask. Frame targets follow the
   time-shift augmentation and are mixed with the clips.
   - ImprovedBirdCNN (M2, M3, M3', V1-V3): the loss is on the model's own frame scores (`frame_scores`, before its
     attention pooling over time); the model is unchanged.
   - SlimCNN (M1, M1.5): a frame head (1x1 convolution; 2,056 parameters on HSN, 2,570 on UHH) on the 31 frames of the
     frequency-averaged conv features, before SlimCNN's max + mean pooling.
2. **Unknown scored per frame:** max over the 31 frames of the frame Unknown probability (M*), or of the V score
   computed per frame (V*). This is the main Unknown score of a frame twin (`p_unknown`, thresholds, metrics).

Known-species scores stay clip-level in every run. Every run also reports the other Unknown score of the same
model: `p_unknown_clip` and `p_unknown_frame` in `test_predictions_*.csv`, `unknown_score_clip` and
`unknown_score_frame` in `test_extras_*.json` (`test_unknown_scores_*.json` for SlimCNN). In a run without frame
loss the frame score is post hoc: ImprovedBirdCNN's frame scores as trained through the pooling, and for SlimCNN
the clip heads applied to each frame. So each pair separates the effect of scoring per frame from that of
training per frame. Validation loss is the clip loss in all runs; `train_frame_loss` in `history.csv` is the
frame loss.

## Data

The splits and labels are in `birdset/UHH` and `birdset/HSN` (from Wilson's preprocessing repo,
github.com/wyy1048576/cs230-birdset; see the READMEs there). UHH is the team's shared UHH split (test: 3,188 clips).
**HSN is Wilson's own split** (test: 1,863 clips), not the one behind `model_runs/HSN_*` (2,200 test clips).

The scripts read `birdset/<DATASET>/data/mels/<clip_id>.npy`: 128 x 500 float16 log-mel per 5 s clip (32 kHz,
1024-point FFT, 320-sample hop, 128 mel bands from 50 Hz to 16 kHz, natural log of power + 1e-6). To make them from
the raw audio (needs `pip install imageio-ffmpeg`):

```bash
python birdset/UHH/scripts/make_mels.py --uhh_dir /path/to/UHH   # folder with soundscape_data/; 33,791 clips, 4.2 GB
python birdset/HSN/scripts/make_mels.py --hsn_dir /path/to/HSN   # folder with soundscape_data/ or "soundscape_data (1)/"; 11,982 clips
```

If you already have UHH mels from the shared preprocessing (same settings, same clip ids), link that folder instead
of recomputing. To keep the data somewhere else, set `BIRDSET_DATA` to a folder holding `UHH/` and `HSN/` laid out
like `birdset/` (CSV files + `data/mels/`). `python check_data.py` checks that every labelled clip has its mel.

The call boxes for the frame runs, `birdset/<DATASET>/<dataset>_calls.csv`, are committed (made from the raw
annotations by `make_calls.py`, which checks that the counted calls give exactly the clip labels). The scripts read
them from the data folder if they are there, else from `birdset/`.

## Running

- `python run_all.py jobs.txt` runs the 32 jobs in order: the 16 runs (HSN first), then their frame twins. It skips
  finished runs (`DONE`), resumes an interrupted run exactly from its last saved epoch, and retries a failed run up
  to 3 times. Each run gets a folder `results_<dataset>_<model>_lin40/` (`..._frame_lin40/` for a frame twin), with
  per-try logs `stdout_try<N>.txt`; a summary is kept in `run_all_status.json`.
- The GPU is picked automatically (cuda, then xpu, then mps, then cpu). `TORCH_THREADS` sets the CPU threads
  (default 2).
- Disk: every epoch is saved (about 16 MB per epoch for ImprovedBirdCNN, 13 MB for SlimCNN), about 20 GB in all.
  Please keep the checkpoints until Wilson has picked epochs from the curves. Wilson may ask to score a given epoch:
  `python run_v.py <same flags as in jobs.txt> --out <run folder> --eval_epoch N`.
- On Wilson's Intel laptop GPU a run took about 0.75 h on HSN and 2.5 h on UHH; a desktop GPU should be several
  times faster. A frame twin costs about the same as its run.
- Please don't change settings or code. If something has to change to make it run, keep the change minimal,
  commit it on its own, and mention it in your logger note.

## What to send back

On branch `wilson`:

1. `wilson/results_jing/<run folder>/` for every run: all files except the checkpoints and `stdout_try*.txt`
   (`history.csv`, `log.txt`, `test_metrics_*.json`, `test_extras_*.json`, `test_unknown_scores_*.json`,
   `test_predictions_*.csv`, `pairs_audit.json`, `train_norm_m1.json`, `DONE`). `*.pt` and `*.jsonl` are
   gitignored anyway.
2. `wilson/results_jing/report.html` and `wilson/results_jing/run_all_status.json`.
3. A note `logger/<date>_jing_results.md`: GPU model, torch and CUDA versions, time per run, any failures,
   retries or code changes, and the two summary tables from `report.html`.

```bash
mkdir -p results_jing
for d in results_*_lin40; do mkdir -p results_jing/$d
  find $d -maxdepth 1 -type f ! -name '*.pt' ! -name 'stdout_try*' -exec cp {} results_jing/$d/ \; ; done
cp report.html run_all_status.json results_jing/
```

## Reference: Wilson's earlier runs (`reference_results/`, Intel Arc GPU)

Test scores at the best-dev-AP epoch (our `evaluate.py`; 95% session-bootstrap CI):

| Earlier run (folder) | Differs from `jobs.txt` | Known macro-AP | Unknown AP |
|---|---|---|---|
| HSN M2 (`results_hsn_m2_lin40`) | no: should come out close | 0.730 (0.69-0.77) | 0.380 |
| HSN M1.5 (`results_hsn_slim_m2_lin40`) | no | 0.638 (0.60-0.78) | 0.260 |
| HSN M3 (`results_hsn_m3_lin40`) | no mixing | 0.693 (0.67-0.73) | 0.382 |
| HSN V1, V2 | random two-clip mixing (p 0.5), no targeted | 0.689, 0.701 | 0.430, 0.412 |
| UHH M1 (`results_uhh_slim_lin40`) | possibly no gradient clipping | 0.561 (0.47-0.60) | 0.031 |
| UHH M1.5 (`results_uhh_slim_allclips_lin40`) | possibly no gradient clipping | 0.695 (0.52-0.78) | 0.033 |
| UHH M3 (`results_uhh_m3_lin40`) | no mixing | 0.684 (0.53-0.75) | 0.048 |
| UHH V1, V2 | random two-clip mixing (p 0.5), no targeted | 0.694, 0.705 | 0.084, 0.093 |

Unknown clips are 3.3% of the HSN test set and 3.8% of UHH, so those are the chance levels for Unknown AP. There
are no earlier frame runs.

## Folder layout

| Path | Contents |
|---|---|
| `run_v.py` | M2, M3, M3', V1-V3 and their frame twins (and M5, not in this batch) |
| `run_replica.py` | M1, M1.5 (SlimCNN) and their frame twins |
| `frames.py` | Frame targets, frame loss and the per-frame Unknown score |
| `run_all.py`, `jobs.txt` | Job runner and the 32 jobs |
| `report.py` | `report.html`: per-run curves, a test summary table, each run next to its frame twin |
| `check_data.py` | Checks that the mels are in place |
| `make_calls.py` | Builds `birdset/<DATASET>/<dataset>_calls.csv` from the raw annotations (already done) |
| `jing_code/` | Jing's `metrics.py`, `evaluate.py`, `model.py` at d3bbcba, unchanged |
| `team_code_e3d1e96/` | Team `model.py` (ImprovedBirdCNN), `m3_ranking.py`, `m4_model.py`, unchanged |
| `birdset/models/` | Our SlimCNN (`common.py`) and `evaluate.py` |
| `birdset/UHH/`, `birdset/HSN/` | Labels, index, call boxes, splits, norm stats, preprocessing scripts, READMEs |
| `reference_results/` | Wilson's earlier runs (no checkpoints) |
