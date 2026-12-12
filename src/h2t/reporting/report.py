from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from h2t.reporting.leaderboard import update_leaderboard
from h2t.utils.jsonio import read_json


def write_summary(config: dict[str, Any]) -> tuple[Path, Path]:
    artifacts_dir = Path(config["paths"]["artifacts_dir"])
    results_dir = Path(config["paths"]["results_dir"])
    summary_path = results_dir / "summary.md"
    leaderboard_path = results_dir / "leaderboard.csv"

    data_summary = _read_json_if_exists(artifacts_dir / "data_summary.json")
    train_metrics = _read_json_if_exists(artifacts_dir / "train_metrics.json")
    export_manifest = _read_json_if_exists(artifacts_dir / "export_manifest.json")
    host_rows = _read_csv_if_exists(results_dir / "bench_host.csv")
    android_rows = _read_csv_if_exists(results_dir / "bench_android.csv")
    best_host = _best_latency(host_rows)
    best_android = _best_latency(android_rows)
    complete = bool(data_summary and train_metrics and export_manifest)

    fallback_notes = _fallback_notes(data_summary, train_metrics)
    lines = [
        *([f"WARNING: fallback used: {'; '.join(fallback_notes)}", ""] if fallback_notes else []),
        "# har-to-tflite summary",
        "",
        "## Results",
        *_results_table(export_manifest, host_rows),
        "",
        "## Machine",
        *_machine_lines(_read_json_if_exists(results_dir / "machine.json")),
        "",
        "## Run status",
        f"- complete_artifacts_present: {complete}",
        f"- best_host_ms: {best_host if best_host is not None else 'n/a'}",
        f"- best_android_ms: {best_android if best_android is not None else 'n/a'}",
        "",
        "## Artifacts",
        f"- data_summary.json: {_exists(artifacts_dir / 'data_summary.json')}",
        f"- train_metrics.json: {_exists(artifacts_dir / 'train_metrics.json')}",
        f"- export_manifest.json: {_exists(artifacts_dir / 'export_manifest.json')}",
        f"- bench_host.csv: {_exists(results_dir / 'bench_host.csv')}",
        f"- bench_android.csv: {_exists(results_dir / 'bench_android.csv')}",
        "",
        "## Dataset",
        f"- source: {data_summary.get('source', 'unknown')}",
        f"- train shape: {data_summary.get('x_train_shape', [])}",
        f"- test shape: {data_summary.get('x_test_shape', [])}",
        "",
        "## Training",
        f"- backend: {train_metrics.get('backend', 'unknown')}",
        f"- test_accuracy: {train_metrics.get('eval_accuracy', 0.0)}",
        f"- test_macro_f1: {train_metrics.get('eval_macro_f1', 0.0)}",
        f"- epochs_run: {train_metrics.get('epochs_run', 'n/a')} (best epoch {train_metrics.get('best_epoch', 'n/a')})",
        f"- model: {train_metrics.get('student_model_path', '')}",
        "",
        "## Export",
    ]
    variants = export_manifest.get("variants", {})
    if variants:
        for name, info in variants.items():
            lines.append(
                f"- {name}: status={info.get('status', 'missing')} size={info.get('size_bytes', 0)} reason={info.get('reason', '')}"
            )
    else:
        lines.append("- no export manifest found")

    lines.extend(["", "## Host Benchmark"])
    if host_rows:
        for row in host_rows:
            lines.append(
                f"- {row.get('variant')}: status={row.get('status')} median_ms={row.get('p50_ms')} runs={row.get('num_runs')} reason={row.get('reason','')}"
            )
    else:
        lines.append("- no host benchmark output found")

    lines.extend(["", "## Android Benchmark"])
    if android_rows:
        for row in android_rows:
            lines.append(
                f"- {row.get('variant')}: status={row.get('status')} mean_ms={row.get('mean_ms')} reason={row.get('reason','')}"
            )
    else:
        lines.append("- no android benchmark output found")

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    update_leaderboard(leaderboard_path, train_metrics, export_manifest, host_rows, android_rows)
    return summary_path, leaderboard_path


def _results_table(export_manifest: dict[str, Any], host_rows: list[dict[str, Any]]) -> list[str]:
    host_by_variant = {row.get("variant"): row for row in host_rows if row.get("status") == "ok"}
    lines = [
        "| variant | size (KB) | host CPU median latency (ms) | test macro-F1 | test accuracy |",
        "|---|---|---|---|---|",
    ]
    for name, info in export_manifest.get("variants", {}).items():
        if info.get("status") != "ok":
            lines.append(f"| {name} | n/a | n/a | n/a | n/a ({info.get('status', 'missing')}) |")
            continue
        host = host_by_variant.get(name, {})
        size_kb = f"{int(info.get('size_bytes', 0)) / 1024:.1f}"
        lines.append(
            f"| {name} | {size_kb} | {_fixed(host.get('p50_ms'))} | {_fixed(host.get('test_macro_f1'))} | {_fixed(host.get('test_accuracy'))} |"
        )
    if len(lines) == 2:
        lines.append("| no export manifest found | | | | |")
    return lines


def _fixed(value: Any, decimals: int = 4) -> str:
    try:
        return f"{float(value):.{decimals}f}"
    except (TypeError, ValueError):
        return "n/a"


def _machine_lines(machine: dict[str, Any]) -> list[str]:
    if not machine:
        return ["- unknown"]
    return [f"- {key}: {machine[key]}" for key in ("cpu", "os", "python", "tensorflow", "numpy") if key in machine]


def _fallback_notes(data_summary: dict[str, Any], train_metrics: dict[str, Any]) -> list[str]:
    notes: list[str] = []
    if data_summary.get("fallback"):
        notes.append(str(data_summary["fallback"]))
    if train_metrics.get("backend") == "numpy_stub":
        notes.append("centroid stub model trained because TensorFlow is missing (not a real CNN)")
    return notes


def _read_json_if_exists(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return read_json(path)


def _read_csv_if_exists(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _best_latency(rows: list[dict[str, Any]]) -> float | None:
    values: list[float] = []
    for row in rows:
        if row.get("status") != "ok":
            continue
        try:
            values.append(float(row.get("p50_ms", 0.0)))
        except (TypeError, ValueError):
            continue
    if not values:
        return None
    return round(min(values), 4)


def _exists(path: Path) -> bool:
    return path.exists()
