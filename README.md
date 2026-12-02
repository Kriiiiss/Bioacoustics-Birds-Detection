# Open-Set Bird Detection in Soundscapes

CS230 final project by Jing Chen, Wilson Ying, and Tarun Kumar. We detect known bird species and the presence of out-of-vocabulary birds in five-second BirdSet soundscape clips. The frequency-aware CNN outputs one independent logit per known species and one Unknown-presence logit.

| Variant | Training experiment |
| --- | --- |
| M1 | Train a CNN on single-species and annotation-empty clips. |
| M2 | Add naturally annotated multi-species clips to the M1 pool. |
| M3 | Add a matched-pair ranking loss on the Unknown logit while training on the full M2 pool. |
| M4 | Add a causal correction based on up to three earlier clips in the same recording. |
| M5 | Add an output-specific gate that scales the M4 correction. |

M3 uses a BCE-only control and a shuffled-pair control with the same clips and batches. M4 uses a separate no-history control. Each model starts from a new initialization.

## Environment

Use Python 3.11 or later and install [PyTorch](https://pytorch.org/get-started/locally/) for your platform.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The experiment scripts accept `--device mps` for Apple Metal, `--device cuda` for CUDA, or `--device auto` to select an available device. The M3 runs reported in the paper used Apple Metal. Optional dependencies for regenerating features are described in [preprocessing](preprocessing/README.md).

## Data

| Dataset | Known species | M1 train | M2–M5 train | Validation | Test |
| --- | ---: | ---: | ---: | ---: | ---: |
| UHH | 9 | 18,820 | 26,424 | 3,402 | 3,188 |
| HSN | 4 | 7,008 | 7,524 | 1,886 | 2,200 |

Get the prepared UHH or HSN package from the project team or follow the [preparation instructions](preprocessing/README.md). The experiments need precomputed spectrograms and verified project-specific splits. A raw BirdSet download alone is insufficient. Keep dataset packages, checkpoints, and generated predictions outside the repository.

Set `DATASET_DIR` to the directory containing `M1/train.jsonl`, `M2/train.jsonl`, `shared/val.jsonl`, `shared/test.jsonl`, `shared/train_norm_m1.json`, `report.json`, and `verification.json`. The loader also needs the original source audit and feature paths referenced by the metadata. Preserve manifest bytes and use `--path-map OLD_ROOT NEW_ROOT` to relocate the package. This option can be repeated if its files moved to different locations.

Each dataset uses its own ordered known-species vocabulary and M1 training-only per-band normalization. Train, validation, and test use disjoint recording sessions. HSN has no true site identifiers. UHH sites occur in each split, and earlier UHH test results were inspected during development. Empty means no qualifying annotation. A five-second window with several annotated species can contain calls at different times.

## Train

The following Bash example uses the same inputs for training and evaluation. Adjust the paths and device for your machine.

```bash
DATASET_DIR=/path/to/prepared-dataset
RUN_DIR=/path/to/new-run-directory
DEVICE=mps
PATH_MAP=()
# If the package was moved, set PATH_MAP=(--path-map /original/root /local/root).
```

M1 and M2 use the same CNN, BCE objective, seed 0, Adam at `1e-3`, 16 clips per batch, and cosine decay. They train for up to 20 epochs with validation-loss patience four. The M1–M2 comparison changes the sample count and updates per epoch along with the training composition.

```bash
for variant in M1 M2; do
  python train.py --dataset-dir "$DATASET_DIR" --device "$DEVICE" "${PATH_MAP[@]}" \
    --variant "$variant" --output "$RUN_DIR/$variant"
done
```

For the M3 comparison, fix 20 epochs across all three runs. Each clip contributes to BCE once per epoch. The ranking term uses margin 1 and weight 0.25 on paired batches. UHH pairs match within a real site (362 controlled pairs at seed 0). HSN pairs match within one recording session (14 pairs). Each pair spans distinct recordings.

```bash
python train.py --dataset-dir "$DATASET_DIR" --device "$DEVICE" "${PATH_MAP[@]}" \
  --variant M2 --pair-mode bce --epochs 20 --patience 20 --output "$RUN_DIR/paired_bce"
python train.py --dataset-dir "$DATASET_DIR" --device "$DEVICE" "${PATH_MAP[@]}" \
  --variant M3 --pair-mode matched --epochs 20 --patience 20 --output "$RUN_DIR/M3"
python train.py --dataset-dir "$DATASET_DIR" --device "$DEVICE" "${PATH_MAP[@]}" \
  --variant M3 --pair-mode shuffled --epochs 20 --patience 20 --output "$RUN_DIR/shuffled"
```

M4, its no-history control, and M5 use the M2 training set. The LSTM processes the CNN embeddings of up to three preceding five-second clips from the same recording, followed by the current clip's embedding. Missing or excluded history slots are padded and masked. Augmentation draws are shared across the real clips in each sequence. M4 adds the LSTM's correction to the current clip's CNN logits only when at least one preceding clip is available. M5 uses a learned sigmoid gate for each known-species output and the Unknown output to scale that correction. The no-history control masks all preceding clips, so its predictions come from the current clip's CNN logits.

```bash
python train_m4.py --dataset-dir "$DATASET_DIR" --device "$DEVICE" "${PATH_MAP[@]}" \
  --output "$RUN_DIR/M4"
python train_m4.py --dataset-dir "$DATASET_DIR" --device "$DEVICE" "${PATH_MAP[@]}" \
  --no-context --output "$RUN_DIR/M4_noctx"
python train_m4.py --dataset-dir "$DATASET_DIR" --device "$DEVICE" "${PATH_MAP[@]}" \
  --gate --output "$RUN_DIR/M5"
```

Each run saves its configuration, validation history, and best checkpoint. M3 runs also save the matched and shuffled clip IDs. Use a new run directory each time. `--epochs 1 --smoke-batches 2` checks the data and model pipeline. Smoke checkpoints are rejected by the test evaluator.

## Evaluate

Run the evaluator after fixing the checkpoint and thresholds on validation. Use `evaluate.py` for the current-clip CNN and M3 controls, and `evaluate_m4.py` for M4, `M4_noctx`, and M5.

```bash
python evaluate.py --dataset-dir "$DATASET_DIR" --device "$DEVICE" "${PATH_MAP[@]}" \
  --checkpoint "$RUN_DIR/M3/best.pt" --output "$RUN_DIR/M3/test_metrics.json"
python evaluate_m4.py --dataset-dir "$DATASET_DIR" --device "$DEVICE" "${PATH_MAP[@]}" \
  --checkpoint "$RUN_DIR/M5/best.pt" --output "$RUN_DIR/M5/test_metrics.json"
```

Both evaluators support `--split val` with a separate output path. Each writes metric JSON and per-clip scores. Metrics cover known-species macro AP, Unknown AP, and the E1–E4 and Empty cases. AP uses scores before thresholding. The operating thresholds stored in checkpoints maximize validation F1. See [analysis](analysis/README.md) for paired recording bootstrap intervals and the separate validation-targeted 90% Unknown recall analysis.

## Source layout

- `model.py`, `m4_model.py` contain the CNN and temporal architectures.
- `dataset.py`, `m4_dataset.py` load the shared split manifests and spectrograms.
- `train.py`, `m3_ranking.py`, `train_m4.py` define training and controls.
- `evaluate.py`, `evaluate_m4.py`, `metrics.py` score frozen models.
- `preprocessing/` and `analysis/` contain data preparation and report analysis source.

The project uses [BirdSet](https://huggingface.co/datasets/DBD-research-group/BirdSet) soundscapes and the [team preprocessing project](https://github.com/wyy1048576/cs230-birdset). The organization follows the [CS230 code examples](https://github.com/cs230-stanford/cs230-code-examples). The course example MIT notice is retained in `third_party/CS230_LICENSE.txt`.
