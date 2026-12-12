from __future__ import annotations

import numpy as np

from h2t.training.metrics import macro_f1
from h2t.training.split import split_by_subject


def test_split_keeps_subjects_apart_and_is_about_20_percent() -> None:
    subjects = np.repeat(np.arange(1, 22), 5)  # 21 subjects, 5 windows each
    train_idx, val_idx = split_by_subject(subjects, 0.2, seed=1)
    assert set(subjects[train_idx]).isdisjoint(set(subjects[val_idx]))
    assert len(train_idx) + len(val_idx) == len(subjects)
    assert len(set(subjects[val_idx])) == 4  # round(0.2 * 21)


def test_split_is_repeatable_and_needs_two_subjects() -> None:
    subjects = np.repeat(np.arange(10), 3)
    first = split_by_subject(subjects, 0.2, seed=7)
    second = split_by_subject(subjects, 0.2, seed=7)
    assert np.array_equal(first[1], second[1])
    try:
        split_by_subject(np.zeros(5, dtype=int), 0.2, seed=7)
    except ValueError:
        return
    raise AssertionError("expected ValueError for a single subject")


def test_macro_f1_known_values() -> None:
    y_true = np.array([0, 0, 1, 1, 2, 2])
    assert macro_f1(y_true, y_true, 3) == 1.0
    y_pred = np.array([0, 1, 1, 1, 2, 0])
    # class0: tp1 fp1 fn1 -> 0.5 ; class1: tp2 fp1 fn0 -> 0.8 ; class2: tp1 fp0 fn1 -> 0.6667
    assert abs(macro_f1(y_true, y_pred, 3) - (0.5 + 0.8 + 2 / 3) / 3) < 1e-9
