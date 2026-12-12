# har-to-tflite

[![CI](https://github.com/sumeyye-agac/har-to-tflite/actions/workflows/ci.yml/badge.svg)](https://github.com/sumeyye-agac/har-to-tflite/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.9%2B-blue.svg)](pyproject.toml)

Train a tiny HAR classifier and export reproducible TensorFlow Lite variants (`fp32`, `fp16`, `int8`, `drq`) with a host CPU benchmark. The Android benchmark is an optional command that has not been run yet, so there are no Android results.

## Results

The model is a small 1D CNN. It uses the raw 128x9 inertial signals of UCI HAR with the official subject-wise train/test split. About 20% of the training subjects are held out for validation, and training stops early on validation loss.

Run with `configs/default.yaml` on Apple M3 Pro (macOS, Python 3.11.5, TensorFlow 2.22.0, 1 CPU thread). Macro-F1 and accuracy are measured on the official test set (2947 windows) with each exported `.tflite` file.

| variant | size (KB) | host CPU median latency (ms) | test macro-F1 | test accuracy |
|---|---|---|---|---|
| fp32 | 27.7 | 0.0109 | 0.9073 | 0.9070 |
| fp16 | 18.6 | 0.0110 | 0.9073 | 0.9070 |
| int8 | 15.3 | 0.0055 | 0.9041 | 0.9036 |
| drq | 15.7 | 0.0076 | 0.9076 | 0.9074 |

Latency is the median of 2000 timed single-window runs after 100 warm-up runs (1 CPU thread). The `int8` model is calibrated with 128 training windows chosen at random with a fixed seed. The full report is in `results/summary.md`.

## Quickstart

```bash
pip install -e .
h2t run-all --config configs/smoke.yaml
cat results/summary.md
```

`configs/smoke.yaml` is CPU-only and offline (synthetic data), and completes quickly. It is the only config that turns on the synthetic-data and stub-model fallbacks; the summary then starts with a `WARNING: fallback used` line.

For the real run, install TensorFlow (`pip install -e '.[ml]'`) and use `configs/default.yaml`. It downloads UCI HAR and stops with an error if the download or TensorFlow is missing.

## Why this repo

- End-to-end CLI: data -> train -> export -> bench -> report
- No silent fallbacks: a missing dataset or TensorFlow stops the run, unless a config opts in (`dataset.synthetic_fallback`, `training.allow_stub_training`)
- Missing ADB, device, or benchmark binary only affects the optional Android benchmark, which then writes a stub CSV with the reason
- Reproducibility output: `results/env.txt`, deterministic seeds, structured manifests/CSVs

## Quantization modes

- `fp32`: baseline float model, highest fidelity, largest size
- `fp16`: reduced size with float16 weights
- `int8` (full integer): representative-dataset calibration for best edge latency/size
- `drq` (dynamic-range quantization): automatic fallback when full-int8 conversion fails

Export details are written to `artifacts/export_manifest.json`.

## CLI

```bash
h2t data --config configs/default.yaml
h2t train --config configs/default.yaml
h2t export --config configs/default.yaml
h2t bench host --config configs/default.yaml --threads 4
h2t bench android --config configs/default.yaml --serial <device> --benchmark-bin /path/to/benchmark_model
h2t report --config configs/default.yaml
h2t run-all --config configs/default.yaml
```

Host benchmark runtime resolution order:

1. `tensorflow.lite.Interpreter`
2. `tflite_runtime.interpreter.Interpreter`
3. Stub CSV with reason when neither is available

Extra docs:

- `docs/ARCHITECTURE.md`

## Example output tree

```text
artifacts/
  data_summary.json
  train_metrics.json
  export_manifest.json
  models/
    student.keras
  tflite/
    model_fp32.tflite
    model_fp16.tflite
    model_int8.tflite
    model_drq.tflite
results/
  run.log
  env.txt
  config_effective.yaml
  git_rev.txt
  bench_host.csv
  bench_android.csv
  summary.md
  leaderboard.csv
  android_raw/
    *.log
```

## Android prerequisites

Android benchmarking is optional. `run-all` still succeeds without Android.

Required for real Android runs:

- `adb` in `PATH`
- Connected device (`adb devices` shows `device`)
- TFLite `benchmark_model` binary (host path via `--benchmark-bin` or `bench.android.benchmark_bin`)

If missing, `results/bench_android.csv` is written as a stub with the reason.

See:

- `scripts/android/README_android_bench.md`
- `scripts/android/build_or_get_benchmark_model.md`

## Common problems

- Dataset download blocked/offline: the run stops with an error (set `dataset.synthetic_fallback=true` to use synthetic data)
- TensorFlow missing: the run stops with an error (set `training.allow_stub_training=true` for a centroid stub model)
- Full int8 conversion fails: DRQ fallback is exported and reason is recorded
- ADB/device/binary missing: Android benchmark writes stub CSV and pipeline continues
- Android output parse variance: multiple regex patterns + raw log capture to `results/android_raw/`

## Configuration

`configs/default.yaml` is the full run profile. `configs/smoke.yaml` is fast and offline.

Override any key at runtime:

```bash
h2t run-all --config configs/default.yaml --set training.epochs=1 --set bench.host.threads=2
```

## Development

```bash
python -m pip install -e .
PYTHONPATH=tests/stubs:. pytest -q
```

## Roadmap

- Better per-op profiling summaries for TFLite backends
- Device matrix leaderboard export for multi-phone comparisons

## License

MIT. See `LICENSE`.
