# Final report metrics

`report_metrics.py` reads saved per-clip predictions and the original validation and test manifests. Predictions must have the evaluator's `clip_id,case,true_*,score_*` columns in the dataset's species order, with Unknown last. The script verifies the manifest hashes and checks each prediction's clip ID, case, and labels against that manifest in the original order.

Generate predictions from each frozen checkpoint with the project's evaluator. Pass `--split val` to save validation predictions and `--split test` to save test predictions. Use separate output paths for each split and model. The analysis reads the manifest and prediction files only.

```sh
python analysis/report_metrics.py \
  --dataset UHH /path/to/prepared/UHH \
  --test-predictions UHH paired_bce /path/to/paired_bce.test.predictions.csv \
  --val-predictions UHH paired_bce /path/to/paired_bce.val.predictions.csv \
  --test-predictions UHH M3 /path/to/M3.test.predictions.csv \
  --val-predictions UHH M3 /path/to/M3.val.predictions.csv \
  --compare M3 paired_bce \
  --output /path/to/report_metrics.json
```

Repeat `--dataset`, `--test-predictions`, and `--val-predictions` to include HSN. To reproduce the report's bootstrap draws, pass the datasets in the order **UHH, HSN** and use the defaults of 2,000 resamples and seed 2302026. Repeat `--compare` for each report comparison, with the model of interest first and the reference second. Use the same model identifiers in both datasets. For M3's matched-pair ablation, supply the same-batch BCE and shuffled ranking predictions as additional models and compare M3 with each.

Each bootstrap resample draws recordings with replacement and retains all of their clips, counting a recording's clips once per draw of that recording. The same draw is used for every model within a dataset. Known macro AP averages the known classes with both positive and negative support. Unknown AP draws without both classes are excluded. The result gives the full test-set AP difference, its percentile 95% interval, and the number of evaluable draws. Differences and their intervals are in percentage points.

The operating-point analysis evaluates both the dedicated Unknown score and `1 - max(known probabilities)`. The validation-targeted threshold is the highest score cutoff achieving at least 90% Unknown recall on validation. The threshold is applied unchanged to test, including scores tied at the cutoff. The output includes test recall, precision, false-alarm rate, false alarms per hour of scored audio, E2 false-alarm rate, Empty false-alarm rate, and the test recording-bootstrap interval for the false-alarm rate with the threshold fixed. Rates and their intervals are fractions in the JSON. Without validation predictions the validation-targeted result is null.

The separately labeled retrospective test-tuned diagnostic computes the cutoff on test and reports the resulting test false-positive rate at the target recall. Use this diagnostic to compare rankings and use the validation-targeted result to assess a threshold chosen before test.
