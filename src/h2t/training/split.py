from __future__ import annotations

import numpy as np


def split_by_subject(subjects: np.ndarray, validation_fraction: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (train_idx, val_idx). Whole subjects go to validation, so no subject is in both sets."""
    unique = np.unique(subjects)
    if unique.size < 2:
        raise ValueError("Need at least 2 subjects for a subject-wise validation split")
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(unique)
    n_val = int(round(validation_fraction * unique.size))
    n_val = min(max(n_val, 1), unique.size - 1)
    val_subjects = shuffled[:n_val]
    is_val = np.isin(subjects, val_subjects)
    return np.flatnonzero(~is_val), np.flatnonzero(is_val)
