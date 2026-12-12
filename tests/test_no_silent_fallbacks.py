from __future__ import annotations

import logging
from pathlib import Path

import pytest

from h2t.config import load_config
from h2t.data import registry
from h2t.data.uci_har import UCIHARDownloadError
from h2t.reporting.report import write_summary
from h2t.training import train as train_mod
from h2t.utils.jsonio import write_json

LOGGER = logging.getLogger("test-fallbacks")


def _failing_loader(**_kwargs):
    raise UCIHARDownloadError("offline")


def test_defaults_have_fallbacks_off_and_smoke_turns_them_on() -> None:
    default = load_config("configs/default.yaml")
    smoke = load_config("configs/smoke.yaml")
    assert default["dataset"]["synthetic_fallback"] is False
    assert default["training"]["allow_stub_training"] is False
    assert smoke["dataset"]["synthetic_fallback"] is True
    assert smoke["training"]["allow_stub_training"] is True


def test_download_failure_raises_without_fallback(monkeypatch) -> None:
    monkeypatch.setattr(registry, "load_uci_har", _failing_loader)
    with pytest.raises(UCIHARDownloadError, match="synthetic_fallback"):
        registry.load_dataset({"dataset": {"name": "uci_har"}, "paths": {}}, LOGGER)


def test_download_failure_uses_synthetic_only_when_allowed(monkeypatch) -> None:
    monkeypatch.setattr(registry, "load_uci_har", _failing_loader)
    cfg = {"dataset": {"name": "uci_har", "synthetic_fallback": True, "synthetic_samples": {"train": 12, "test": 6}}, "paths": {}}
    payload = registry.load_dataset(cfg, LOGGER)
    assert "offline" in payload["fallback"]


def test_stub_training_needs_opt_in(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(train_mod, "set_tensorflow_determinism", lambda _seed: False)
    cfg = {"paths": {"artifacts_dir": str(tmp_path / "artifacts")}, "training": {}}
    with pytest.raises(RuntimeError, match="TensorFlow is not installed"):
        train_mod.train_pipeline(cfg, {}, LOGGER)


def test_summary_first_line_reports_fallback(tmp_path: Path) -> None:
    artifacts, results = tmp_path / "artifacts", tmp_path / "results"
    artifacts.mkdir()
    results.mkdir()
    write_json(artifacts / "data_summary.json", {"source": "synthetic", "fallback": "synthetic data used because UCI HAR is unavailable (offline)"})
    write_json(artifacts / "train_metrics.json", {"backend": "numpy_stub", "eval_accuracy": 0.1})
    summary_path, _ = write_summary({"paths": {"artifacts_dir": str(artifacts), "results_dir": str(results)}})
    first_line = summary_path.read_text(encoding="utf-8").splitlines()[0]
    assert first_line.startswith("WARNING: fallback used:")
    assert "centroid stub" in first_line


def test_summary_without_fallback_starts_with_title(tmp_path: Path) -> None:
    artifacts, results = tmp_path / "artifacts", tmp_path / "results"
    artifacts.mkdir()
    results.mkdir()
    write_json(artifacts / "data_summary.json", {"source": "uci_har", "fallback": ""})
    write_json(artifacts / "train_metrics.json", {"backend": "tensorflow", "eval_accuracy": 0.9})
    summary_path, _ = write_summary({"paths": {"artifacts_dir": str(artifacts), "results_dir": str(results)}})
    assert summary_path.read_text(encoding="utf-8").splitlines()[0] == "# har-to-tflite summary"
