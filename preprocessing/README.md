# Prepare the experiment datasets

Run these commands from the submission repository root. Put the input audio and generated packages outside the repository. If you already have a verified package from the project team, start with the [training instructions](../README.md#train).

```sh
python -m pip install -r preprocessing/requirements.txt
```

## HSN

Download the event annotations and three full-length soundscape shards from the [BirdSet HSN data release](https://huggingface.co/datasets/DBD-research-group/BirdSet/tree/data/HSN). The source files are `HSN_metadata_test.parquet` and `HSN_test_shard_000{1,2,3}.tar.gz`. Extract the shards and place the 100 `.ogg` recordings together in a single directory. Keep the original basenames. The BirdSet upstream test recordings supply the source pool for all three project splits.

```sh
python -m preprocessing.prepare_hsn \
  --audio-dir /path/to/HSN_audio \
  --annotations /path/to/HSN_metadata_test.parquet \
  --output /path/to/new-hsn-package
```

The script splits clips by recording session and partitions unknown species across train, validation, and test. It computes five-second log-mels, training-only normalization, and verifies the manifests and features. The training dataset directory is `/path/to/new-hsn-package/code/data/full/HSN`. Expect 7,008 M1 training clips, 7,524 M2 training clips, 1,886 validation clips, and 2,200 test clips. Keep the entire package because the manifests reference its shared feature ZIP and audit metadata.

To record the hashes of the downloaded archives, pass `--shards` followed by their three paths. The report package originally recorded the hashes of the uncompressed `.tar` files. SHA-256 for the corresponding source files is below.

| Input | SHA-256 |
| --- | --- |
| `HSN_metadata_test.parquet` | `3adc8e0d6e5f8fc4d1c9ae03b4df7f8d0d3afcdf68c253d8e7a025c118c66326` |
| `HSN_test_shard_0001.tar` | `031d4f8eebc96b576378029ad23e9314e62b7e977beb02d0767b04e00e4a98ac` |
| `HSN_test_shard_0002.tar` | `0dbdf6e9b389f10bb10abf30e0011400ae55caa04da8cea9165d2aea614c6e68` |
| `HSN_test_shard_0003.tar` | `4aadc8ddcf73d63a9ecee282b2b68ffc4963d1df1b9a99f5070f605abf27e402` |

## UHH

Use the [UHH soundscape release](https://zenodo.org/records/7078499) for the original annotations and `soundscape_data.zip`. The extraction commands accept the original ZIP or an extracted directory containing its FLAC files. In a working directory outside this repository, place the original event CSV at `UHH/annotations.csv` and check out the [team's fixed split and labels](https://github.com/wyy1048576/cs230-birdset/tree/faabf1ae5bcc6eb9799c64c6b36743071802d5f5/UHH) under `cs230-birdset/` at commit `faabf1ae5bcc6eb9799c64c6b36743071802d5f5`.

The stages also expect one `UHH_mels_m1*.zip` in the working directory. The project team can supply the original archive of 10,956 features for the capped M1 subset and fixed validation and test clips. For a fresh run, use the pinned checkout's `UHH/scripts/make_mels.py --uhh_dir /path/to/UHH` with the extracted `soundscape_data/`. In a ZIP named `UHH_mels_m1.zip`, include one resulting `.npy` per unique `clip_id` in `uhh_m1_train.csv`, `uhh_dev.csv`, or `uhh_test.csv`. The stage indexes archive members by filename stem. Regenerated features can vary with decoder and PyTorch versions.

```bash
work=/path/to/uhh-work
audio="$work/UHH/soundscape_data.zip"
sample="$work/prepared/m2/UHH"
full="$work/prepared/full/UHH"
ffmpeg="$(python -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')"

python -m preprocessing.prepare_birdset_m2 --project "$work" \
  --output "$sample/manifests" --multi-features "$sample/additional_features"
python -m preprocessing.extract_birdset_m2 --manifest "$sample/manifests/train.jsonl" \
  --audio-source "$audio" --ffmpeg "$ffmpeg" --report "$sample/extraction_report.json"
python -m preprocessing.compute_m2_norm --train-manifest "$sample/manifests/train.jsonl" \
  --output "$sample/train_norm.json"
python -m preprocessing.audit_audio_duplicates --manifest-dir "$sample/manifests" \
  --audio-source "$audio" --output "$sample/audio_duplicate_audit.json"
python -m preprocessing.verify_birdset_m2 --dataset-dir "$sample" \
  --team-root "$work/cs230-birdset"

python -m preprocessing.prepare_uhh_full --project "$work" --source "$sample" --output "$full"
python -m preprocessing.extract_uhh_full --manifest "$full/M1/train.jsonl" \
  --audio-source "$audio" --ffmpeg "$ffmpeg" --report "$full/extraction_report.json" --device mps
python -m preprocessing.compute_m2_norm --train-manifest "$full/M1/train.jsonl" \
  --output "$full/shared/train_norm_m1.json"
python -m preprocessing.verify_uhh_full --dataset-dir "$full" --project "$work"
```

Use `--device cpu` for extraction when Apple Metal is unavailable. The verified dataset directory is `$full`. Expect 18,820 M1 training clips, 26,424 M2 training clips, 3,402 validation clips, and 3,188 test clips. Keep the intermediate reports and feature paths because the full dataset reuses them.

Regenerating a package writes the new machine's paths into its manifests. To evaluate a previously saved checkpoint, use the verified source package and relocate it with `--path-map`. For a regenerated package, train a fresh checkpoint.
