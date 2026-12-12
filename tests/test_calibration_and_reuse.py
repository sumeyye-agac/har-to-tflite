from __future__ import annotations

import numpy as np
import pytest

from h2t.cli import _read_saved, build_parser
from h2t.export.representative_data import representative_dataset, select_calibration_indices


def test_calibration_windows_are_random_fixed_and_spread() -> None:
    first = select_calibration_indices(7352, 128, seed=1337)
    again = select_calibration_indices(7352, 128, seed=1337)
    assert np.array_equal(first, again)
    assert len(set(first.tolist())) == 128
    assert first.max() > 7352 // 2  # not just the first 128 windows
    assert not np.array_equal(first, np.arange(128))
    assert not np.array_equal(first, select_calibration_indices(7352, 128, seed=1))


def test_representative_dataset_yields_single_windows() -> None:
    x = np.random.default_rng(0).normal(size=(50, 8, 2)).astype(np.float32)
    samples = list(representative_dataset(x, 10, seed=3))
    assert len(samples) == 10
    assert samples[0][0].shape == (1, 8, 2)


def test_reuse_model_flag_and_missing_files(tmp_path) -> None:
    args = build_parser().parse_args(["export", "--reuse-model"])
    assert args.reuse_model is True
    assert build_parser().parse_args(["bench", "host", "--reuse-model"]).reuse_model is True
    with pytest.raises(FileNotFoundError, match="reuse-model"):
        _read_saved({"paths": {"artifacts_dir": str(tmp_path)}}, "train_metrics.json")
