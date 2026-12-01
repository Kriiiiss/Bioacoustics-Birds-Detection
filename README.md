# Open-set Bird Detection in Soundscapes

This CS230 project studies multi-label detection of known bird species and the presence of birds outside the known set in real soundscape recordings. A compact CNN receives a five-second log-mel spectrogram and outputs one independent logit per known species (nine for UHH, four for HSN) plus an independent Unknown-presence logit. Unknown indicates that at least one species outside the known set is present; it does not identify or count those species.

This repository contains the selected CNN (M1, M2), the context model M4 that uses the same CNN architecture (trained from new random weights) and its gated variant M5, with training and evaluation code for the UHH and HSN datasets; other team models are not included here. M1 and M2 use the **same model** and differ in their training examples:

- **M1:** clips annotated with one known species, one auxiliary unknown species, or no qualifying bird annotation.
- **M2:** the M1 pool plus naturally occurring multi-species clips, including clips with known and auxiliary unknown species.

Clips are real recordings, not synthetically mixed. Several species annotated within one five-second clip do not necessarily vocalize at exactly the same time. Both settings use the same validation and test clips. Because M2 has more examples and more optimizer updates per epoch, an M1–M2 difference cannot by itself isolate the effect of multi-species examples from the effect of sample count or training budget.

## Data and reproducibility

The experiments use the UHH and HSN soundscapes from [BirdSet](https://arxiv.org/abs/2403.10380). The dataset and its license are not included in this repository; obtain and use the source data under the terms supplied by its provider.

**A BirdSet download alone is not enough to run this code.** Training and evaluation require the separately prepared, audited UHH manifests, per-band training normalization, preparation report and source audit, and the corresponding precomputed spectrograms. These large inputs and derived artifacts are not included here. In particular, the teammate's original M1 CSV and normalization are not a replacement for the expanded, cleaned M1/M2 manifests and shared M1-only normalization used by these experiments. The preparation and auditing steps for those expanded artifacts are not currently packaged as a raw-audio-to-training command in this repository.

The experiments also use a second dataset, HSN (BirdSet's High Sierra Nevada test soundscapes, 100 recordings), prepared with the same layout, labeling rules, split procedure and log-mel settings as UHH. It is built only from `HSN_test_shard_000{1,2,3}.tar` and the event annotations in `HSN_metadata_test.parquet`; the known species are `whcspa`, `amepip`, `rocwre` and `gcrfin`, and every other annotated species is an Unknown species assigned to a single split. The HSN package ships its own preparation script (`scripts/prepare_hsn.py`) and checker (`check_dataset.py`). HSN has no site ids, so recordings are grouped into sessions (consecutive recordings with no gap over 30 minutes) and whole sessions are assigned to splits: test is a single morning used by no other split, whereas validation shares a morning with five training recordings, separated by a gap of about 40 minutes. Unknown support is small (28 validation and 45 test Unknown-positive clips).

Each prepared dataset directory has this layout:

```text
prepared-uhh/
  M1/train.jsonl
  M2/train.jsonl
  shared/val.jsonl
  shared/test.jsonl
  shared/train_norm_m1.json
  report.json
  verification.json
```

The source audit referenced by `report.json` and all spectrogram files or ZIP archives referenced by the manifests must also be available locally. The stored features are unnormalized log-mel arrays of shape `128 x 500`; the loader applies the M1 training-only per-band normalization when reading individual `.npy` files or `.npy` members of a ZIP archive. The manifest labels must preserve the prepared order of the known species, followed by Unknown. That species order is read from the report and checked against the source audit. Each record identifies its clip, split, feature location, labels, and relevant recording/session and test-case metadata.

The prepared UHH experiment contains 18,820 M1 training clips, 26,424 M2 training clips, 3,402 validation clips, and 3,188 test clips; HSN contains 7,008, 7,524, 1,886 and 2,200. The normalization parameters are computed from M1 training clips only and shared across M1 and M2. Recording sessions are disjoint across splits; locations are shared, so this is **not** an unseen-site evaluation. Empty means no bird annotation met the labeling threshold, not verified silence or verified absence of all birds. Annotation omissions, partial audio duplication, and re-encoding cannot be ruled out solely by the supplied file-hash audit.

The prepared manifests and normalization files are provenance-bound: normalization records the SHA-256 of the M1 training manifest, and the reports and checkpoints reference manifest and normalization hashes. **Do not edit a manifest merely to move its feature files.** Instead, preserve the prepared manifest and report bytes and provide explicit path-prefix mappings at runtime. A changed manifest requires regeneration and verification of dependent normalization and audit artifacts; an old checkpoint must not be treated as provenance-compatible merely because its paths were rewritten. Prefix mappings can point to an individual ZIP or to its parent directory; the member names inside the ZIP must match the manifest. These metadata checks do **not** verify that each mapped NPY or ZIP has the original contents: check relocated data files against trusted checksums separately.

## Environment

Python 3.9 or later, NumPy and PyTorch are required. Create an isolated environment and install the requirements:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

For GPU acceleration, install a PyTorch build appropriate for the platform. The reported full experiments used PyTorch with Apple Metal (`mps`) on a Mac mini. `cuda` can be selected where a compatible NVIDIA GPU and PyTorch build are available; `auto` lets the code choose an available device.

## Train and evaluate

Replace the paths below with your own local paths. `--path-map` maps a prefix recorded in the original prepared metadata to its new location **without rewriting the metadata**. Repeat the option when the feature ZIP, feature directories, and source audit do not share a common relocated root. If the paths in the metadata remain valid, omit `--path-map`. The same commands run on HSN by pointing `--dataset-dir` at the prepared HSN directory (`code/data/full/HSN` in its package); the scripts read the dataset name and known species from its `report.json`.

You can check a manifest, its normalization provenance, and two feature files before training:

```bash
python inspect_dataset.py \
  --manifest /path/to/prepared-uhh/M1/train.jsonl \
  --split train \
  --norm /path/to/prepared-uhh/shared/train_norm_m1.json \
  --train-manifest /path/to/prepared-uhh/M1/train.jsonl \
  --path-map /original/project-root /local/project-root \
  --check-features 2
```

This checks the specified manifest and normalization, not the complete train/validation/test audit. Set `--check-features` to `-1` to read every referenced feature in that manifest.

```bash
python train.py \
  --dataset-dir /path/to/prepared-uhh \
  --variant M1 \
  --output /path/to/output/M1 \
  --device mps \
  --path-map /original/project-root /local/project-root

python train.py \
  --dataset-dir /path/to/prepared-uhh \
  --variant M2 \
  --output /path/to/output/M2 \
  --device mps \
  --path-map /original/project-root /local/project-root
```

The selected setup uses Adam, binary cross-entropy for known and Unknown outputs, a 16-clip batch, seed 0, up to 20 epochs, cosine learning-rate scheduling, and validation-loss early stopping. Per-output thresholds are selected on validation data and saved with the best checkpoint. Training does not load test spectrograms or select thresholds on test labels. Use a new or empty output directory for each run.

After the model and thresholds are fixed, run evaluation separately:

```bash
python evaluate.py \
  --dataset-dir /path/to/prepared-uhh \
  --checkpoint /path/to/output/M2/best.pt \
  --output /path/to/output/M2/test_metrics.json \
  --device mps \
  --path-map /original/project-root /local/project-root
```

Evaluation reports known-species macro average precision, Unknown average precision, and overall Unknown precision and recall across the whole test set, as well as case-specific metrics for E1 (one known species), E2 (multiple known species only), E3 (unknown only), E4 (known and unknown), and Empty. The prediction output is intended for error analysis. With `--split val`, `evaluate.py` and `evaluate_m4.py` score the validation set instead (for example, to choose an operating point on validation before applying it to test). Unknown recall alone does not establish correct known-species predictions; E4 joint correctness requires all known labels and Unknown to be correct together.

The UHH test results were inspected during development and should be described as exploratory, not as a previously unseen blind test. The HSN test set was not used for any model, epoch or threshold selection; the `note` field of each metrics file states which applies. Existing reported results use one seed; validation and test unknown-species support is limited and uneven. Do not use the test set to choose models, epochs, thresholds, or hyperparameters. A fresh held-out dataset would be needed for a genuinely independent final evaluation after development.

## M4: earlier-clip context on the M2 architecture

M4 predicts the species in a clip from that clip **and the three clips before it in the same recording**. It uses the M1/M2 architecture (`ImprovedBirdCNN`) as both the clip encoder and the classifier of the target clip (`ContextCNN` in `m4_model.py`). Only the architecture is shared: the CNN starts from new random weights and is trained together with the context layers; no trained M1/M2 checkpoint is loaded. Each real clip is encoded once; the target clip is classified by the CNN's own temporal-attention head, as in M2, and the time-averaged frame features of all four clips go through a 256-unit LSTM that skips padded steps. Its final state gives a correction that is added to the CNN's logits only when at least one earlier clip exists: `logits = CNN_logits(t) + has_history * correction(state)`. The correction layer is initialized to zero, so at the start of training M4 computes exactly what its (randomly initialized) CNN computes (1.75 M parameters for UHH). A control with the three earlier clips masked uses the identical pipeline (`--no-context`); without history the correction is zero, so the control has exactly the M2 architecture and training recipe. The effect of context is measured by M4 against this control; an M2-versus-M4 difference also includes run-to-run variation, which with one seed and validation-loss early stopping can be large. M4 uses the same prepared dataset as M1 and M2: it trains on the M2 training manifest (all kept training clips), selects the checkpoint and thresholds on the shared validation manifest, uses the shared training-only M1 normalization, the same loss, optimizer, schedule, augmentation recipe and early stopping, and is evaluated by the same `evaluate.evaluate_predictions` on the same test clips.

The earlier clips of a target are found in the same manifest by `recording_id` and clip index (`clip_index`/`clip_idx` if present, otherwise the integer after the last underscore of `clip_id`). A slot with no such clip (start of a recording, or an excluded clip) is zero-padded and masked. Augmentation is drawn once per sequence and applied to all real clips. With the default `--workers 0` the draws come from the same seeded generator as in `train.py`, so the no-context control receives the same augmented inputs as M2.

```bash
python train_m4.py --dataset-dir /path/to/prepared-uhh --output /path/to/output/M4 --device mps \
  --path-map /original/project-root /local/project-root
python train_m4.py --dataset-dir /path/to/prepared-uhh --output /path/to/output/M4_noctx --no-context --device mps \
  --path-map /original/project-root /local/project-root
python evaluate_m4.py --dataset-dir /path/to/prepared-uhh --checkpoint /path/to/output/M4/best.pt \
  --output /path/to/output/M4/test_metrics.json --device mps --path-map /original/project-root /local/project-root
```

`evaluate_m4.py` also records how many test sequences have all four clips real versus at least one padded slot.

## M5: M4 with a learned history gate

M5 (`--gate`; `GatedContextCNN` in `m4_model.py`) is M4 with an additional learned gate controlling the influence of the earlier clips. A sigmoid gate per output, computed from the LSTM history state and the target clip's embedding, scales the context correction: `logits = CNN_logits(t) + has_history * g * correction(state)` (1.75 M parameters for UHH). Data, training and evaluation are otherwise identical to M4. `--gate` cannot be combined with `--no-context`.

```bash
python train_m4.py --dataset-dir /path/to/prepared-uhh --output /path/to/output/M5 --gate --device mps \
  --path-map /original/project-root /local/project-root
python evaluate_m4.py --dataset-dir /path/to/prepared-uhh --checkpoint /path/to/output/M5/best.pt \
  --output /path/to/output/M5/test_metrics.json --device mps --path-map /original/project-root /local/project-root
```

For M5 checkpoints, `evaluate_m4.py` also reports the mean gate value (`history_gate_mean`; 0 keeps the CNN's own logits and 1 applies the full correction) overall, for sequences with at least one earlier clip (the only ones where the gate acts), for sequences with all four clips real, and per test case.

## Bootstrap intervals and false alarms at 90% Unknown recall

Two scripts analyze the saved per-clip predictions of the evaluated runs (M1, M2, M4_noctx, M4 and M5 by default; `--models` changes the list). Each `--dataset` option gives the dataset name, the prepared dataset directory (for its test manifest's recording ids) and a run-directory pattern containing `{model}`. Datasets are resampled in the order given, from one generator (`--seed`, default 2302026; `--n-boot`, default 2000).

`bootstrap_ci.py` reports paired recording-level bootstrap intervals for known macro-AP and Unknown AP differences between models. It needs each run's `test_metrics.predictions.csv`.

`far_at_90.py` chooses, for the Unknown output and for the `1 - max_k p_k` uncertainty baseline, the highest threshold that flags 90% (`--target-recall`) of validation Unknown-positive clips, applies it unchanged to test, and reports the achieved test recall, false-alarm rates (overall and for E1, E2 and Empty clips) and false alarms per hour, with bootstrap intervals at the fixed threshold. It also reports the test false-positive rate at a threshold tuned on test to the target recall, a retrospective ranking diagnostic rather than a deployable threshold. It needs each run's validation predictions as well, so evaluate every run once more with `--split val`:

```bash
python evaluate.py --dataset-dir /path/to/prepared-uhh --checkpoint /path/to/output/M2/best.pt \
  --output /path/to/output/M2/val_metrics.json --split val --device mps --path-map /original/project-root /local/project-root
python evaluate_m4.py --dataset-dir /path/to/prepared-uhh --checkpoint /path/to/output/M4/best.pt \
  --output /path/to/output/M4/val_metrics.json --split val --device mps --path-map /original/project-root /local/project-root

python bootstrap_ci.py --dataset UHH /path/to/prepared-uhh '/path/to/output/{model}' \
  --dataset HSN /path/to/prepared-hsn '/path/to/output/HSN_{model}' --output /path/to/output/analysis/bootstrap_summary.json
python far_at_90.py --dataset UHH /path/to/prepared-uhh '/path/to/output/{model}' \
  --dataset HSN /path/to/prepared-hsn '/path/to/output/HSN_{model}' --output /path/to/output/analysis/far_at_90_summary.json
```

## Acknowledgments

The project code organization was informed by the [CS230 code examples](https://github.com/cs230-stanford/cs230-code-examples); the original CS230 examples' MIT notice is retained in `third_party/CS230_LICENSE.txt`. Neither the source dataset nor the prepared data is included in this repository.
