# Architecture Overview

The pipeline is linear. By default it stops with a clear error when something is missing.

## Flow

1. `data`: download UCI HAR and load the raw 128x9 inertial signals with the official train/test split. Each channel is normalized with training-set mean and std.
2. `train`: train a tiny 1D CNN with TensorFlow. A subject-wise validation set (about 20% of the training subjects) is used for early stopping on validation loss. Macro-F1 and accuracy are measured on the official test set.
3. `export`: write the TFLite variants (`fp32`, `fp16`, `int8`, `drq`) and an `export_manifest.json`. The `int8` model is calibrated with 128 training windows sampled at random with a fixed seed.
4. `bench host`: run each TFLite model on the CPU: latency (median of many timed runs) and test macro-F1 and accuracy.
5. `bench android` (optional): run the ADB benchmark if adb, a device and the `benchmark_model` binary are available; otherwise write a stub CSV with the reason.
6. `report`: aggregate all artifacts into `results/summary.md` and `results/leaderboard.csv`.

## Main artifacts

- `artifacts/data_summary.json`
- `artifacts/train_metrics.json`
- `artifacts/export_manifest.json`
- `results/bench_host.csv`
- `results/bench_android.csv`
- `results/summary.md`
- `results/leaderboard.csv`

## Failure model

- Dataset download fails: the run stops with an error.
- TensorFlow is not installed: the run stops with an error.
- Full int8 conversion fails: the `drq` variant is the fallback and the reason is recorded in the manifest.
- Android is not available: the optional Android benchmark writes a stub CSV with the reason.

Two opt-in fallbacks exist for offline tests: `dataset.synthetic_fallback` (synthetic data) and `training.allow_stub_training` (centroid stub model). Both are off by default and only `configs/smoke.yaml` turns them on. When one is used, the first line of `results/summary.md` says so.
