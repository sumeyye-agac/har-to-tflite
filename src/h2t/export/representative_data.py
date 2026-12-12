from __future__ import annotations

import numpy as np


def select_calibration_indices(num_windows: int, num_samples: int, seed: int) -> np.ndarray:
    """Pick calibration windows at random (fixed seed) from all training windows, not the first ones."""
    count = min(int(num_samples), int(num_windows))
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(num_windows, size=count, replace=False))


def representative_dataset(x_data: np.ndarray, num_samples: int, seed: int = 0):
    for idx in select_calibration_indices(x_data.shape[0], num_samples, seed):
        sample = x_data[idx : idx + 1].astype(np.float32)
        yield [sample]
