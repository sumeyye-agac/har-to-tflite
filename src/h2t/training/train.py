from __future__ import annotations

import logging
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from h2t.models.registry import build_model
from h2t.training.metrics import classification_accuracy, history_tail, macro_f1
from h2t.training.split import split_by_subject
from h2t.utils.jsonio import write_json
from h2t.utils.paths import ensure_dir
from h2t.utils.reproducibility import set_seed, set_tensorflow_determinism


def train_pipeline(config: dict[str, Any], dataset: dict[str, Any], logger: logging.Logger) -> dict[str, Any]:
    seed = int(config.get("seed", 1337))
    set_seed(seed)
    tf_ready = set_tensorflow_determinism(seed)

    paths = config["paths"]
    artifacts_dir = ensure_dir(paths["artifacts_dir"])
    models_dir = ensure_dir(artifacts_dir / "models")

    started = perf_counter()
    if tf_ready:
        result = _train_tensorflow(config, dataset, models_dir, logger)
    else:
        if not bool(config.get("training", {}).get("allow_stub_training", False)):
            raise RuntimeError(
                "TensorFlow is not installed. Install it with: pip install -e '.[ml]' "
                "(or set training.allow_stub_training=true to train a centroid stub instead)."
            )
        logger.warning("TensorFlow unavailable; using deterministic centroid-based stub model.")
        result = _train_stub(dataset, models_dir)
    result["duration_s"] = round(perf_counter() - started, 4)

    metrics_path = artifacts_dir / "train_metrics.json"
    write_json(metrics_path, result)
    logger.info("Saved training metrics to %s", metrics_path)
    return result


def _train_tensorflow(config: dict[str, Any], dataset: dict[str, Any], models_dir: Path, logger: logging.Logger) -> dict[str, Any]:
    train_cfg = config.get("training", {})
    model_cfg = config.get("model", {})
    model_name = model_cfg.get("name", "tiny_cnn")
    learning_rate = float(model_cfg.get("learning_rate", 1e-3))

    model = build_model(
        model_name=model_name,
        input_shape=tuple(dataset["input_shape"]),
        num_classes=int(dataset["num_classes"]),
        learning_rate=learning_rate,
    )
    subjects = dataset.get("subjects_train")
    if subjects is None:
        raise ValueError("Subject ids are needed for the subject-wise validation split, but the dataset has none")
    train_idx, val_idx = split_by_subject(
        np.asarray(subjects),
        float(train_cfg.get("validation_fraction", 0.2)),
        seed=int(config.get("seed", 1337)),
    )
    x_train, y_train = dataset["x_train"][train_idx], dataset["y_train"][train_idx]
    x_val, y_val = dataset["x_train"][val_idx], dataset["y_train"][val_idx]
    n_val_subjects = int(np.unique(np.asarray(subjects)[val_idx]).size)
    logger.info(
        "Subject-wise split: train=%d windows, validation=%d windows (%d subjects)", len(train_idx), len(val_idx), n_val_subjects
    )

    import tensorflow as tf

    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=int(train_cfg.get("early_stopping_patience", 5)),
        restore_best_weights=True,
    )
    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=int(train_cfg.get("epochs", 50)),
        batch_size=int(train_cfg.get("batch_size", 64)),
        callbacks=[early_stopping],
        verbose=0,
    )
    eval_loss, eval_acc = model.evaluate(dataset["x_test"], dataset["y_test"], verbose=0)
    test_pred = model.predict(dataset["x_test"], verbose=0).argmax(axis=1)
    test_f1 = macro_f1(dataset["y_test"], test_pred, int(dataset["num_classes"]))
    val_losses = history.history["val_loss"]
    student_path = models_dir / "student.keras"
    model.save(student_path)

    result = {
        "status": "ok",
        "backend": "tensorflow",
        "model_name": model_name,
        "train_source": dataset["source"],
        "student_model_path": str(student_path),
        "eval_loss": float(eval_loss),
        "eval_accuracy": float(eval_acc),
        "eval_macro_f1": test_f1,
        "epochs_run": len(val_losses),
        "best_epoch": int(np.argmin(val_losses)) + 1,
        "train_windows": int(len(train_idx)),
        "validation_windows": int(len(val_idx)),
        "validation_subjects": n_val_subjects,
        "history_tail": history_tail(history),
    }
    return result


def _train_stub(dataset: dict[str, Any], models_dir: Path) -> dict[str, Any]:
    x_train = dataset["x_train"]
    y_train = dataset["y_train"]
    x_test = dataset["x_test"]
    y_test = dataset["y_test"]
    num_classes = int(dataset["num_classes"])
    centroids = []
    for label in range(num_classes):
        class_data = x_train[y_train == label]
        if class_data.size == 0:
            centroids.append(np.zeros(dataset["input_shape"], dtype=np.float32))
        else:
            centroids.append(class_data.mean(axis=0))
    centroid_arr = np.stack(centroids).astype(np.float32)

    flat_test = x_test.reshape(x_test.shape[0], -1)
    flat_centroids = centroid_arr.reshape(num_classes, -1)
    distances = ((flat_test[:, None, :] - flat_centroids[None, :, :]) ** 2).sum(axis=2)
    preds = distances.argmin(axis=1).astype(np.int32)
    acc = classification_accuracy(y_test, preds)

    stub_path = models_dir / "student_stub.npz"
    np.savez_compressed(stub_path, centroids=centroid_arr, input_shape=np.asarray(dataset["input_shape"]))
    return {
        "status": "ok",
        "backend": "numpy_stub",
        "model_name": "centroid_classifier",
        "train_source": dataset["source"],
        "student_model_path": str(stub_path),
        "eval_loss": 0.0,
        "eval_accuracy": acc,
        "eval_macro_f1": macro_f1(y_test, preds, num_classes),
        "history_tail": {"accuracy": acc},
    }
