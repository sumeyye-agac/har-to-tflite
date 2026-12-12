# har-to-tflite summary

## Results
| variant | size (KB) | host CPU median latency (ms) | test macro-F1 | test accuracy |
|---|---|---|---|---|
| drq | 15.7 | 0.0076 | 0.9076 | 0.9074 |
| fp16 | 18.6 | 0.0110 | 0.9073 | 0.9070 |
| fp32 | 27.7 | 0.0109 | 0.9073 | 0.9070 |
| int8 | 15.3 | 0.0055 | 0.9041 | 0.9036 |

## Machine
- cpu: Apple M3 Pro
- os: macOS-27.2.1-arm64-arm-64bit
- python: 3.11.5
- tensorflow: 2.22.0
- numpy: 2.4.6

## Run status
- complete_artifacts_present: True
- best_host_ms: 0.0055
- best_android_ms: n/a

## Artifacts
- data_summary.json: True
- train_metrics.json: True
- export_manifest.json: True
- bench_host.csv: True
- bench_android.csv: True

## Dataset
- source: uci_har
- train shape: [7352, 128, 9]
- test shape: [2947, 128, 9]

## Training
- backend: tensorflow
- test_accuracy: 0.907024085521698
- test_macro_f1: 0.9072692528707607
- epochs_run: 16 (best epoch 11)
- model: artifacts/models/student.keras

## Export
- drq: status=ok size=16072 reason=
- fp16: status=ok size=19092 reason=
- fp32: status=ok size=28348 reason=
- int8: status=ok size=15632 reason=

## Host Benchmark
- drq: status=ok median_ms=0.007583 runs=2000 reason=runtime=tensorflow
- fp16: status=ok median_ms=0.011042 runs=2000 reason=runtime=tensorflow
- fp32: status=ok median_ms=0.010917 runs=2000 reason=runtime=tensorflow
- int8: status=ok median_ms=0.0055 runs=2000 reason=runtime=tensorflow

## Android Benchmark
- none: status=stub mean_ms=0.0 reason=adb_missing
