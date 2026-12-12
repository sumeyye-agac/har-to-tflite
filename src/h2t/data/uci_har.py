from __future__ import annotations

import io
import logging
import shutil
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from h2t.constants import UCI_HAR_ZIP_URL


class UCIHARDownloadError(RuntimeError):
    """Raised when downloading or extracting UCI HAR fails."""


SIGNAL_NAMES = (
    "body_acc_x",
    "body_acc_y",
    "body_acc_z",
    "body_gyro_x",
    "body_gyro_y",
    "body_gyro_z",
    "total_acc_x",
    "total_acc_y",
    "total_acc_z",
)
INNER_ZIP_NAME = "UCI HAR Dataset.zip"
DATASET_DIR_NAME = "UCI HAR Dataset"


@dataclass
class UCIHARData:
    x_train: np.ndarray
    y_train: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    subjects_train: np.ndarray
    subjects_test: np.ndarray
    source: str


def load_uci_har(data_dir: str | Path, force_download: bool = False, logger: logging.Logger | None = None) -> UCIHARData:
    root = Path(data_dir)
    raw_dir = root / "raw"
    cache_zip = raw_dir / "uci_har.zip"
    extracted = raw_dir / DATASET_DIR_NAME
    raw_dir.mkdir(parents=True, exist_ok=True)

    if force_download and extracted.exists():
        shutil.rmtree(extracted, ignore_errors=True)

    if not _signals_present(extracted):
        shutil.rmtree(extracted, ignore_errors=True)
        _download_and_extract(cache_zip, extracted.parent, logger=logger)
    if not _signals_present(extracted):
        raise UCIHARDownloadError(f"'Inertial Signals' folders not found under {extracted} after extraction")

    try:
        x_train = _load_signals(extracted / "train" / "Inertial Signals", "train")
        x_test = _load_signals(extracted / "test" / "Inertial Signals", "test")
        y_train = _load_vector(extracted / "train" / "y_train.txt")
        y_test = _load_vector(extracted / "test" / "y_test.txt")
        subjects_train = _load_vector(extracted / "train" / "subject_train.txt")
        subjects_test = _load_vector(extracted / "test" / "subject_test.txt")
    except OSError as exc:
        raise UCIHARDownloadError(f"UCI HAR cache exists but dataset files are invalid: {exc}") from exc

    # UCI labels are 1..6; normalize to 0..5.
    y_train = y_train - 1
    y_test = y_test - 1

    x_train, x_test = _normalize_per_channel(x_train, x_test)
    return UCIHARData(
        x_train=x_train,
        y_train=y_train,
        x_test=x_test,
        y_test=y_test,
        subjects_train=subjects_train,
        subjects_test=subjects_test,
        source="uci_har",
    )


def _signals_present(extracted: Path) -> bool:
    return all(
        (extracted / split / "Inertial Signals" / f"{name}_{split}.txt").exists()
        for split in ("train", "test")
        for name in SIGNAL_NAMES
    )


def _download_and_extract(zip_path: Path, extract_root: Path, logger: logging.Logger | None = None) -> None:
    if logger:
        logger.info("Downloading UCI HAR dataset from %s", UCI_HAR_ZIP_URL)
    try:
        with urllib.request.urlopen(UCI_HAR_ZIP_URL, timeout=60) as response:
            payload = response.read()
        zip_path.write_bytes(payload)
        _extract_dataset(zip_path, extract_root)
    except (urllib.error.URLError, TimeoutError, zipfile.BadZipFile, OSError) as exc:
        raise UCIHARDownloadError(str(exc)) from exc


def _extract_dataset(zip_path: Path, extract_root: Path) -> None:
    """Extract the dataset. The UCI download is an outer zip that contains 'UCI HAR Dataset.zip'."""
    with zipfile.ZipFile(zip_path, "r") as outer:
        if INNER_ZIP_NAME in outer.namelist():
            with zipfile.ZipFile(io.BytesIO(outer.read(INNER_ZIP_NAME)), "r") as inner:
                _safe_extract(inner, extract_root)
        else:
            _safe_extract(outer, extract_root)


def _safe_extract(archive: zipfile.ZipFile, extract_root: Path) -> None:
    root = extract_root.resolve()
    for member in archive.infolist():
        if member.filename.startswith("__MACOSX"):
            continue
        target = (root / member.filename).resolve()
        if root != target and root not in target.parents:
            raise zipfile.BadZipFile(f"Unsafe path in archive: {member.filename}")
        archive.extract(member, root)


def _load_signals(signals_dir: Path, split: str) -> np.ndarray:
    channels = [np.loadtxt(signals_dir / f"{name}_{split}.txt", dtype=np.float32) for name in SIGNAL_NAMES]
    return np.stack(channels, axis=-1).astype(np.float32)  # (N, 128, 9)


def _normalize_per_channel(x_train: np.ndarray, x_test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Z-score each channel with mean and std computed on the training set only."""
    mean = x_train.mean(axis=(0, 1), keepdims=True)
    std = x_train.std(axis=(0, 1), keepdims=True)
    std = np.where(std < 1e-8, 1.0, std)
    return ((x_train - mean) / std).astype(np.float32), ((x_test - mean) / std).astype(np.float32)


def _load_vector(path: Path) -> np.ndarray:
    return np.loadtxt(path, dtype=np.int32)
