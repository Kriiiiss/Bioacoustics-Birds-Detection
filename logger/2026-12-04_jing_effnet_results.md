# Jing's EfficientNet-B0 M1.5 results (2026-12-04)

Completed both 40-epoch runs on krismini. EfficientNet-B0 replaced the SlimCNN backbone and used the same M1.5 training and evaluation protocol.

- Machine: krismini, Apple M6, Apple Metal (MPS), macOS 27.2.
- PyTorch 2.11.0, torchvision 0.26.0, CUDA not applicable.
- Source: Wilson commit `e6b6ed7bebc83e40469b78c56acc10ed53228223`. No tracked source changes. Both jobs explicitly selected ImageNet initialization and MPS.
- ImageNet `IMAGENET1K_V1` file SHA-256: `7f5810bc96def8f7552d5b7e68d53c4786f81167d28291b21c0d90e1fca14934`.
- The HSN smoke test completed 80 MPS updates. Both full runs retained all epoch checkpoints locally.

## Data and timing

| Dataset | Train / validation / test clips | Runner wall time (h) | Sum of epoch times (h) | Retries | Skipped batches | Failure diagnostics |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| HSN | 8,313 / 1,271 / 1,863 | 1.20 | 1.19 | 0 | 0 | None |
| UHH | 26,438 / 3,409 / 3,188 | 3.73 | 3.71 | 0 | 0 | None |

## Held-out test comparison

Each row compares the two backbones using the same validation checkpoint rule. Differences are EfficientNet-B0 minus SlimCNN in percentage points.

- HSN baseline: `wilson/reference_results/results_hsn_slim_m2_lin40/test_metrics_ours_{valap,valloss}.json`.
- UHH baseline: `wilson/reference_results/results_uhh_slim_allclips_lin40/test_metrics_ours_{valap,valloss}.json`.

### Best validation known macro-AP

| Dataset | SlimCNN epoch | EfficientNet epoch | SlimCNN known macro-AP | EfficientNet known macro-AP | Δ (pp) | SlimCNN Unknown AP | EfficientNet Unknown AP | Δ (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HSN | 38 | 17 | 0.637591 | 0.676083 | +3.85 | 0.259863 | 0.199010 | -6.09 |
| UHH | 29 | 11 | 0.694641 | 0.711790 | +1.71 | 0.032733 | 0.064136 | +3.14 |

### Validation-loss rule with patience four

| Dataset | SlimCNN epoch | EfficientNet epoch | SlimCNN known macro-AP | EfficientNet known macro-AP | Δ (pp) | SlimCNN Unknown AP | EfficientNet Unknown AP | Δ (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HSN | 2 | 6 | 0.145262 | 0.663248 | +51.80 | 0.123307 | 0.287640 | +16.43 |
| UHH | 12 | 4 | 0.657779 | 0.657228 | -0.06 | 0.029609 | 0.052242 | +2.26 |
