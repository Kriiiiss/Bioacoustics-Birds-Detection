# Jing's UHH and HSN results (2026-12-04)

All 16 jobs completed. UHH ran on krismini and HSN ran on the MacBook Pro. Both used PyTorch's Apple Metal backend (MPS).

- UHH on krismini: Apple M6, PyTorch 2.11.0, device MPS, CUDA not applicable, macOS 27.2.
- HSN on the MacBook Pro: Apple M1 Pro, PyTorch 2.11.0, device MPS, CUDA not applicable, macOS 27.2.1.
- Each job used 40 epochs, seed 0, explicit MPS selection, and a targeted E3 mixing probability of 0.25.
- Source plan: Wilson commit `cb3f957`. Local commit `fc8184b` saves and restores the MPS random state on resume.
- UHH feature staging reused 33,022 verified spectrograms and regenerated 13 missing spectrograms with the pinned preprocessing.
- All checkpoints are retained separately for later evaluation if needed.

### Local commits

- `fc8184b Restore Apple MPS RNG state on training resume`

## Dataset splits

Wilson's labels and train, validation, and test assignments were preserved. Unknown positives are clips with at least one test-only species.

| Dataset | Train clips | Validation clips | Test clips | Test Unknown positives |
| --- | --- | --- | --- | --- |
| UHH | 26,438 | 3,409 | 3,188 | 120 |
| HSN | 8,313 | 1,271 | 1,863 | 61 |

## Runtime and retries

Runner times are the recorded wall time for the runner invocation. Summed epoch times come from each complete training history.

| Dataset | Run | Runner wall time (h) | Sum of epoch times (h) | Launches | Skipped batches | Earlier attempt diagnostics |
| --- | --- | --- | --- | --- | --- | --- |
| UHH | `results_uhh_m3_tmix_lin40` | 1.46 | 1.45 | 1 | 0 | None recorded |
| UHH | `results_uhh_m3tanh_tmix_lin40` | 1.46 | 1.45 | 1 | 0 | None recorded |
| UHH | `results_uhh_v1_tmix_lin40` | 1.47 | 1.46 | 1 | 0 | None recorded |
| UHH | `results_uhh_v2_tmix_lin40` | 1.49 | 1.47 | 1 | 0 | None recorded |
| UHH | `results_uhh_m3_tmix_frame_lin40` | 1.51 | 1.50 | 1 | 0 | None recorded |
| UHH | `results_uhh_m3tanh_tmix_frame_lin40` | 1.51 | 1.50 | 1 | 0 | None recorded |
| UHH | `results_uhh_v1_tmix_frame_lin40` | 1.51 | 1.50 | 1 | 0 | None recorded |
| UHH | `results_uhh_v2_tmix_frame_lin40` | 1.50 | 1.49 | 1 | 0 | None recorded |
| HSN | `results_hsn_m3_tmix_lin40` | 0.70 | 0.69 | 1 | 0 | None recorded |
| HSN | `results_hsn_m3tanh_tmix_lin40` | 0.68 | 0.67 | 1 | 0 | None recorded |
| HSN | `results_hsn_v1_tmix_lin40` | 0.74 | 0.73 | 1 | 0 | None recorded |
| HSN | `results_hsn_v2_tmix_lin40` | 0.75 | 0.74 | 1 | 0 | None recorded |
| HSN | `results_hsn_m3_tmix_frame_lin40` | 0.80 | 0.79 | 1 | 0 | None recorded |
| HSN | `results_hsn_m3tanh_tmix_frame_lin40` | 0.76 | 0.76 | 1 | 0 | None recorded |
| HSN | `results_hsn_v1_tmix_frame_lin40` | 0.77 | 0.76 | 1 | 0 | None recorded |
| HSN | `results_hsn_v2_tmix_frame_lin40` | 0.78 | 0.77 | 1 | 0 | None recorded |

## Wilson report tables

The test column lists known macro-AP / Unknown AP / Unknown AUROC / E4 vs E2 AUROC / E3 vs E1 AUROC at the best validation known macro-AP epoch.

| Run | Status | Epochs | Min val loss | Best val known AP | Best dev Unknown AP | Test (best val AP epoch) | Other Unknown score: AP / AUROC / E4 vs E2 / E3 vs E1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| results_uhh_m3_tmix_lin40 | DONE | 40 | 0.3859 (ep 17) | 0.734 (ep 27) | 0.064 (ep 17) | 0.693 / 0.045 / 0.566 / 0.473 / 0.510 (ep 27) | frame: 0.043 / 0.551 / 0.513 / 0.481 |
| results_uhh_m3tanh_tmix_lin40 | DONE | 40 | 0.4276 (ep 8) | 0.741 (ep 27) | 0.054 (ep 6) | 0.696 / 0.045 / 0.580 / 0.501 / 0.529 (ep 27) | frame: 0.039 / 0.544 / 0.511 / 0.445 |
| results_uhh_v1_tmix_lin40 | DONE | 40 | 0.4353 (ep 9) | 0.739 (ep 17) | 0.069 (ep 7) | 0.681 / 0.079 / 0.650 / 0.576 / 0.772 (ep 17) | frame: 0.042 / 0.577 / 0.518 / 0.494 |
| results_uhh_v2_tmix_lin40 | DONE | 40 | 0.4879 (ep 14) | 0.739 (ep 27) | 0.112 (ep 9) | 0.687 / 0.082 / 0.694 / 0.673 / 0.681 (ep 27) | frame: 0.041 / 0.540 / 0.465 / 0.364 |
| results_uhh_m3_tmix_frame_lin40 | DONE | 40 | 0.3956 (ep 10) | 0.768 (ep 33) | 0.056 (ep 10) | 0.703 / 0.039 / 0.494 / 0.450 / 0.376 (ep 33) | clip: 0.038 / 0.469 / 0.419 / 0.398 |
| results_uhh_m3tanh_tmix_frame_lin40 | DONE | 40 | 0.3887 (ep 10) | 0.765 (ep 38) | 0.059 (ep 10) | 0.703 / 0.040 / 0.509 / 0.446 / 0.433 (ep 38) | clip: 0.039 / 0.490 / 0.443 / 0.431 |
| results_uhh_v1_tmix_frame_lin40 | DONE | 40 | 0.4160 (ep 9) | 0.765 (ep 17) | 0.106 (ep 19) | 0.668 / 0.064 / 0.651 / 0.509 / 0.632 (ep 17) | clip: 0.085 / 0.652 / 0.586 / 0.762 |
| results_uhh_v2_tmix_frame_lin40 | DONE | 40 | 0.4637 (ep 17) | 0.768 (ep 15) | 0.107 (ep 13) | 0.690 / 0.063 / 0.676 / 0.521 / 0.684 (ep 15) | clip: 0.068 / 0.660 / 0.580 / 0.741 |
| results_hsn_m3_tmix_lin40 | DONE | 40 | 0.2507 (ep 16) | 0.550 (ep 36) | 0.085 (ep 14) | 0.708 / 0.320 / 0.906 / 0.838 / 0.849 (ep 36) | frame: 0.328 / 0.868 / 0.762 / 0.748 |
| results_hsn_m3tanh_tmix_lin40 | DONE | 40 | 0.2587 (ep 16) | 0.543 (ep 26) | 0.087 (ep 28) | 0.682 / 0.316 / 0.902 / 0.793 / 0.832 (ep 26) | frame: 0.309 / 0.878 / 0.710 / 0.767 |
| results_hsn_v1_tmix_lin40 | DONE | 40 | 0.3986 (ep 3) | 0.540 (ep 35) | 0.162 (ep 8) | 0.647 / 0.316 / 0.886 / 0.725 / 0.888 (ep 35) | frame: 0.126 / 0.849 / 0.415 / 0.724 |
| results_hsn_v2_tmix_lin40 | DONE | 40 | 0.3593 (ep 8) | 0.566 (ep 34) | 0.190 (ep 4) | 0.656 / 0.254 / 0.868 / 0.609 / 0.828 (ep 34) | frame: 0.064 / 0.774 / 0.206 / 0.514 |
| results_hsn_m3_tmix_frame_lin40 | DONE | 40 | 0.2573 (ep 16) | 0.592 (ep 36) | 0.308 (ep 24) | 0.727 / 0.148 / 0.881 / 0.785 / 0.808 (ep 36) | clip: 0.143 / 0.888 / 0.847 / 0.826 |
| results_hsn_m3tanh_tmix_frame_lin40 | DONE | 40 | 0.2359 (ep 17) | 0.582 (ep 29) | 0.315 (ep 24) | 0.738 / 0.175 / 0.872 / 0.807 / 0.778 (ep 29) | clip: 0.192 / 0.897 / 0.833 / 0.830 |
| results_hsn_v1_tmix_frame_lin40 | DONE | 40 | 0.3963 (ep 6) | 0.566 (ep 35) | 0.377 (ep 23) | 0.706 / 0.359 / 0.890 / 0.659 / 0.777 (ep 35) | clip: 0.387 / 0.898 / 0.836 / 0.882 |
| results_hsn_v2_tmix_frame_lin40 | DONE | 40 | 0.3450 (ep 6) | 0.593 (ep 28) | 0.186 (ep 15) | 0.689 / 0.247 / 0.867 / 0.519 / 0.753 (ep 28) | clip: 0.196 / 0.840 / 0.666 / 0.809 |

### Original and frame-loss runs

| Run | Without frame loss | With frame loss (frame twin) |
| --- | --- | --- |
| results_uhh_m3_tmix_lin40 | 0.693 / 0.045 / 0.566 / 0.473 / 0.510 (ep 27) | 0.703 / 0.039 / 0.494 / 0.450 / 0.376 (ep 33) |
| results_uhh_m3tanh_tmix_lin40 | 0.696 / 0.045 / 0.580 / 0.501 / 0.529 (ep 27) | 0.703 / 0.040 / 0.509 / 0.446 / 0.433 (ep 38) |
| results_uhh_v1_tmix_lin40 | 0.681 / 0.079 / 0.650 / 0.576 / 0.772 (ep 17) | 0.668 / 0.064 / 0.651 / 0.509 / 0.632 (ep 17) |
| results_uhh_v2_tmix_lin40 | 0.687 / 0.082 / 0.694 / 0.673 / 0.681 (ep 27) | 0.690 / 0.063 / 0.676 / 0.521 / 0.684 (ep 15) |
| results_hsn_m3_tmix_lin40 | 0.708 / 0.320 / 0.906 / 0.838 / 0.849 (ep 36) | 0.727 / 0.148 / 0.881 / 0.785 / 0.808 (ep 36) |
| results_hsn_m3tanh_tmix_lin40 | 0.682 / 0.316 / 0.902 / 0.793 / 0.832 (ep 26) | 0.738 / 0.175 / 0.872 / 0.807 / 0.778 (ep 29) |
| results_hsn_v1_tmix_lin40 | 0.647 / 0.316 / 0.886 / 0.725 / 0.888 (ep 35) | 0.706 / 0.359 / 0.890 / 0.659 / 0.777 (ep 35) |
| results_hsn_v2_tmix_lin40 | 0.656 / 0.254 / 0.868 / 0.609 / 0.828 (ep 34) | 0.689 / 0.247 / 0.867 / 0.519 / 0.753 (ep 28) |

## Held-out scores by checkpoint selection

Main Unknown scores use clip pooling in the original runs and maxima over 31 frames in the frame-loss runs.

### Best validation known macro-AP

| Dataset | Model | Frame loss | Epoch | Known macro-AP | Unknown AP | Unknown AUROC | E4 vs E2 AUROC | E3 vs E1 AUROC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| UHH | M3 (ReLU) | No | 27 | 0.693 | 0.045 | 0.566 | 0.473 | 0.510 |
| UHH | M3 (tanh) | No | 27 | 0.696 | 0.045 | 0.580 | 0.501 | 0.529 |
| UHH | V1 | No | 17 | 0.681 | 0.079 | 0.650 | 0.576 | 0.772 |
| UHH | V2 | No | 27 | 0.687 | 0.082 | 0.694 | 0.673 | 0.681 |
| UHH | M3 (ReLU) | Yes | 33 | 0.703 | 0.039 | 0.494 | 0.450 | 0.376 |
| UHH | M3 (tanh) | Yes | 38 | 0.703 | 0.040 | 0.509 | 0.446 | 0.433 |
| UHH | V1 | Yes | 17 | 0.668 | 0.064 | 0.651 | 0.509 | 0.632 |
| UHH | V2 | Yes | 15 | 0.690 | 0.063 | 0.676 | 0.521 | 0.684 |
| HSN | M3 (ReLU) | No | 36 | 0.708 | 0.320 | 0.906 | 0.838 | 0.849 |
| HSN | M3 (tanh) | No | 26 | 0.682 | 0.316 | 0.902 | 0.793 | 0.832 |
| HSN | V1 | No | 35 | 0.647 | 0.316 | 0.886 | 0.725 | 0.888 |
| HSN | V2 | No | 34 | 0.656 | 0.254 | 0.868 | 0.609 | 0.828 |
| HSN | M3 (ReLU) | Yes | 36 | 0.727 | 0.148 | 0.881 | 0.785 | 0.808 |
| HSN | M3 (tanh) | Yes | 29 | 0.738 | 0.175 | 0.872 | 0.807 | 0.778 |
| HSN | V1 | Yes | 35 | 0.706 | 0.359 | 0.890 | 0.659 | 0.777 |
| HSN | V2 | Yes | 28 | 0.689 | 0.247 | 0.867 | 0.519 | 0.753 |

### Validation loss with patience four

| Dataset | Model | Frame loss | Epoch | Known macro-AP | Unknown AP | Unknown AUROC | E4 vs E2 AUROC | E3 vs E1 AUROC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| UHH | M3 (ReLU) | No | 6 | 0.588 | 0.039 | 0.533 | 0.418 | 0.528 |
| UHH | M3 (tanh) | No | 8 | 0.607 | 0.046 | 0.570 | 0.485 | 0.524 |
| UHH | V1 | No | 9 | 0.646 | 0.061 | 0.624 | 0.547 | 0.784 |
| UHH | V2 | No | 14 | 0.684 | 0.062 | 0.612 | 0.549 | 0.659 |
| UHH | M3 (ReLU) | Yes | 10 | 0.671 | 0.044 | 0.587 | 0.486 | 0.514 |
| UHH | M3 (tanh) | Yes | 10 | 0.664 | 0.044 | 0.567 | 0.458 | 0.488 |
| UHH | V1 | Yes | 9 | 0.677 | 0.058 | 0.670 | 0.519 | 0.693 |
| UHH | V2 | Yes | 17 | 0.681 | 0.059 | 0.636 | 0.488 | 0.588 |
| HSN | M3 (ReLU) | No | 5 | 0.479 | 0.425 | 0.926 | 0.876 | 0.941 |
| HSN | M3 (tanh) | No | 5 | 0.437 | 0.270 | 0.938 | 0.826 | 0.931 |
| HSN | V1 | No | 3 | 0.428 | 0.315 | 0.869 | 0.444 | 0.875 |
| HSN | V2 | No | 8 | 0.569 | 0.193 | 0.826 | 0.534 | 0.677 |
| HSN | M3 (ReLU) | Yes | 3 | 0.422 | 0.169 | 0.881 | 0.657 | 0.831 |
| HSN | M3 (tanh) | Yes | 17 | 0.696 | 0.156 | 0.868 | 0.742 | 0.782 |
| HSN | V1 | Yes | 6 | 0.543 | 0.197 | 0.871 | 0.471 | 0.743 |
| HSN | V2 | Yes | 6 | 0.616 | 0.362 | 0.884 | 0.520 | 0.774 |
