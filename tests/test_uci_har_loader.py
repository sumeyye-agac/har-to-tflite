from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np

from h2t.data import uci_har
from h2t.data.uci_har import SIGNAL_NAMES, load_uci_har


def _write_rows(zf: zipfile.ZipFile, name: str, array: np.ndarray, fmt: str) -> None:
    buffer = io.StringIO()
    np.savetxt(buffer, array, fmt=fmt)
    zf.writestr(name, buffer.getvalue())


def _fake_download(path: Path) -> None:
    """Write an outer zip that contains 'UCI HAR Dataset.zip', like the real UCI download."""
    rng = np.random.default_rng(0)
    inner_bytes = io.BytesIO()
    with zipfile.ZipFile(inner_bytes, "w") as inner:
        for split, count in (("train", 10), ("test", 4)):
            base = f"UCI HAR Dataset/{split}"
            for index, name in enumerate(SIGNAL_NAMES):
                data = rng.normal(index, 2.0, size=(count, 128))
                _write_rows(inner, f"{base}/Inertial Signals/{name}_{split}.txt", data, "%.6f")
            _write_rows(inner, f"{base}/y_{split}.txt", np.arange(count) % 6 + 1, "%d")
            _write_rows(inner, f"{base}/subject_{split}.txt", np.arange(count) % 3 + 1, "%d")
        inner.writestr("__MACOSX/UCI HAR Dataset/._junk", "x")
    with zipfile.ZipFile(path, "w") as outer:
        outer.writestr("UCI HAR Dataset.names", "names")
        outer.writestr("UCI HAR Dataset.zip", inner_bytes.getvalue())


def test_loader_reads_raw_signals_from_nested_zip(monkeypatch, tmp_path: Path) -> None:
    class _Response(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    fake_zip = tmp_path / "fake.zip"
    _fake_download(fake_zip)
    monkeypatch.setattr(uci_har.urllib.request, "urlopen", lambda *a, **k: _Response(fake_zip.read_bytes()))

    data = load_uci_har(tmp_path / "data")

    assert data.x_train.shape == (10, 128, 9)
    assert data.x_test.shape == (4, 128, 9)
    assert data.y_train.min() == 0 and data.y_train.max() <= 5
    assert data.subjects_train.shape == (10,)
    assert (tmp_path / "data" / "raw" / "UCI HAR Dataset" / "train" / "Inertial Signals").is_dir()
    assert not (tmp_path / "data" / "raw" / "__MACOSX").exists()
    # Each channel is normalized with training statistics only.
    assert np.allclose(data.x_train.mean(axis=(0, 1)), 0.0, atol=1e-4)
    assert np.allclose(data.x_train.std(axis=(0, 1)), 1.0, atol=1e-3)
