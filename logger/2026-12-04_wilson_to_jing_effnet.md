# Two more runs for Jing: EfficientNet-B0 M1.5 on HSN and UHH (2026-12-04)

Thanks for the 16 runs. Wilson would like two more: is our small SlimCNN (1.09M parameters, trained from
scratch) holding the results back? One M1.5 run per dataset with an ImageNet-pretrained EfficientNet-B0 answers
that. Same pipeline as last time (branch `wilson`, folder `wilson/`), now with `run_replica.py`.

## What the runs are

- `run_replica.py --model effb0` (class `EffNetB0`): torchvision's EfficientNet-B0 trunk (`features`, ImageNet
  weights `IMAGENET1K_V1`) replaces SlimCNN's four conv blocks. Its first convolution takes the sum of its RGB
  filters, which equals feeding the one-channel log-mel to all three channels. On top are SlimCNN's pooling and
  heads: mean over frequency, max + mean over time, dropout 0.3, a known-species head and a separate Unknown
  head. 4.02M parameters.
- Everything else is the M1.5 recipe of Wilson's SlimCNN runs: all train clips, 40 epochs, warmup over epoch 1
  then linear decay to 0, Adam 1e-3, batch 16, gradient clip 5, seed 0, per-band normalisation from the
  0-1-species train clips (std floor 0.45), the same augmentation, every epoch saved, no early stopping. Each run
  is scored on test at the best-dev-known-AP epoch (`*_valap.*`) and at the val-loss rule's epoch (`*_valloss.*`).
- `run_replica.py` now also saves and restores the MPS random state on resume, as your `fc8184b` did for
  `run_v.py`. Nothing else changed for the SlimCNN runs.
- Tested on Wilson's laptop with a stand-in for torchvision, since torchvision is not installed there: training,
  exact resume and both test passes work. The real torchvision call and the ImageNet weights are first exercised
  by your smoke test below.

## Steps

```bash
git pull --rebase                  # branch wilson, with your local fc8184b replayed on top
cd wilson
pip install torchvision            # must stay on your torch 2.11: check both versions afterwards
python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__)"

# smoke test, a few minutes; downloads the ImageNet weights once (~21 MB, into ~/.cache/torch)
python run_replica.py --dataset hsn --model effb0 --train_set m2 --schedule warmup_linear --epochs 1 \
    --max_batches 80 --full_epochs --clip_grad 5 --out smoke_effb0
grep -E "trunk|params|epoch  1" smoke_effb0/log.txt
#   expect "EfficientNet-B0 trunk: torchvision <version>, ImageNet weights IMAGENET1K_V1" and "EffNetB0 4.02M params"
rm -rf smoke_effb0

python run_all.py jobs_effnet.txt  # both runs, HSN then UHH; run the same command again after any interruption
```

To use both Macs at once, give each one only its line, for example on the Mac mini
`grep "^run_replica.py results_uhh" jobs_effnet.txt > jobs_uhh.txt && python run_all.py jobs_uhh.txt`.

## Time and disk

- In the last batch, ImprovedBirdCNN trained at about 126 clips/s on HSN (M1 Pro) and 209 clips/s on UHH (M6),
  0.7 h and 1.5 h per run. EfficientNet-B0 was about 1.5 times slower than SlimCNN on Wilson's GPU, so expect very
  roughly 1-1.5 h for HSN and 2.5-3 h for UHH. The smoke test's clips/s gives a better estimate.
- A checkpoint is about 49 MB (weights and Adam state): about 2 GB per run. Please keep them until Wilson has
  looked at the curves.

## What to send back

On branch `wilson`, as last time:

1. `wilson/results_jing/results_hsn_effb0_allclips_lin40/` and `.../results_uhh_effb0_allclips_lin40/`: all files
   except `*.pt` and `stdout_try*.txt`.
2. `run_all_status.json`, copied to `wilson/results_jing/run_all_status_effnet.json` so the earlier one stays.
3. A short note `logger/<date>_jing_effnet_results.md`: machine, torch and torchvision versions, time per run, and
   any failures, retries or code changes. `report.py` does not know these runs, so no report this time.

Please don't change settings or code. If something has to change to make it run, keep the change minimal, commit
it on its own, and mention it in the note.

## What they will be compared with

Wilson's SlimCNN M1.5 runs with the same recipe (`reference_results/`), test at the best-dev-AP epoch:

| Dataset | SlimCNN M1.5 folder | Known macro-AP | Unknown AP |
|---|---|---|---|
| HSN | `results_hsn_slim_m2_lin40` | 0.638 | 0.260 |
| UHH | `results_uhh_slim_allclips_lin40` | 0.695 | 0.033 |

Unknown clips are 3.3% of the HSN test set and 3.8% of UHH, the chance levels for Unknown AP.
