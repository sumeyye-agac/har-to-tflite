from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")

from h2t.bench.host import benchmark_host  # noqa: E402


def test_host_benchmark_reports_test_quality(tmp_path: Path) -> None:
    model = tf.keras.Sequential([tf.keras.layers.Input(shape=(8, 2)), tf.keras.layers.Flatten(), tf.keras.layers.Dense(3, activation="softmax")])
    tflite_path = tmp_path / "model.tflite"
    tflite_path.write_bytes(tf.lite.TFLiteConverter.from_keras_model(model).convert())
    x_test = np.random.default_rng(0).normal(size=(12, 8, 2)).astype(np.float32)
    y_test = np.arange(12) % 3
    cfg = {"paths": {"results_dir": str(tmp_path / "results")}, "bench": {"host": {"warmup_runs": 0, "num_runs": 2, "threads": 1}}}
    manifest = {"variants": {"fp32": {"status": "ok", "path": str(tflite_path)}}}
    dataset = {"x_test": x_test, "y_test": y_test, "num_classes": 3}

    path = benchmark_host(cfg, dataset, manifest, logging.getLogger("test-host-quality"))
    header, row = path.read_text(encoding="utf-8").splitlines()[:2]
    assert "test_macro_f1" in header
    fields = dict(zip(header.split(","), row.split(",")))
    assert fields["status"] == "ok"
    assert 0.0 <= float(fields["test_accuracy"]) <= 1.0
    assert 0.0 <= float(fields["test_macro_f1"]) <= 1.0
