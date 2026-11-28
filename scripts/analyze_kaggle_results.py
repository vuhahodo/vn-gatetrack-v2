#!/usr/bin/env python3
"""Summarize VN GateTrack WREG Kaggle benchmark artifacts."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


VARIANTS = ("v1", "global", "wreg", "wreg_no_row")
METRIC_SOURCES = (
    ("Burst", "0.02", "metrics_burst_r02.json", "eval_burst_r02/metrics.json"),
    ("Burst", "0.05", "metrics_burst_r05.json", "eval_burst_r05/metrics.json"),
    ("Natural", "0.05", "metrics_natural_r05.json", "eval_natural_r05/metrics.json"),
)


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read valid JSON from {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def _load_metrics(root: Path, filename: str, fallback: str) -> dict[str, Any] | None:
    return _read_json(root / filename) or _read_json(root / fallback)


def _load_run(root: Path | None, label: str) -> dict[str, Any]:
    run: dict[str, Any] = {"label": label, "root": root, "metrics": {}, "missing": []}
    if root is None:
        return run
    for track, risk, filename, fallback in METRIC_SOURCES:
        data = _load_metrics(root, filename, fallback)
        if data is None:
            run["missing"].append(filename)
            continue
        run["metrics"][(track, risk)] = data
    return run


def _result_index(run: dict[str, Any]) -> dict[tuple[str, str, int, str], dict[str, Any]]:
    index: dict[tuple[str, str, int, str], dict[str, Any]] = {}
    for (track, risk), data in run["metrics"].items():
        for row in data.get("results", []):
            if not isinstance(row, dict) or "budget_k" not in row or "variant" not in row:
                continue
            index[(track, risk, int(row["budget_k"]), str(row["variant"]))] = row
    return index


def _number(value: Any) -> float | None:
    if value is None or value == "" or (isinstance(value, str) and value.upper() == "NA"):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _percent(value: Any) -> str:
    number = _number(value)
    return "NA" if number is None else f"{number * 100:.1f}%"


def _decimal(value: Any, places: int = 3) -> str:
    number = _number(value)
    return "NA" if number is None else f"{number:.{places}f}"


def _metric_tuple(row: dict[str, Any] | None) -> str:
    if row is None:
        return "N/A"
    if row.get("status") not in (None, "evaluated"):
        return str(row.get("status"))
    return " / ".join(
        (
            _percent(row.get("exact_pass_recall")),
            _percent(row.get("selective_risk")),
            _decimal(row.get("aurc")),
        )
    )


def _delta_pp(new: dict[str, Any] | None, old: dict[str, Any] | None, field: str) -> str:
    if new is None or old is None:
        return "N/A"
    new_value, old_value = _number(new.get(field)), _number(old.get(field))
    if new_value is None or old_value is None:
        return "NA"
    return f"{(new_value - old_value) * 100:+.1f} pp"


def _delta_decimal(new: dict[str, Any] | None, old: dict[str, Any] | None, field: str) -> str:
    if new is None or old is None:
        return "N/A"
    new_value, old_value = _number(new.get(field)), _number(old.get(field))
    if new_value is None or old_value is None:
        return "NA"
    return f"{new_value - old_value:+.3f}"


def _scenario_keys(*indexes: dict[tuple[str, str, int, str], dict[str, Any]]) -> list[tuple[str, str, int, str]]:
    keys = set().union(*(index.keys() for index in indexes))
    return sorted(keys, key=lambda k: (k[0], float(k[1]), k[2], VARIANTS.index(k[3]) if k[3] in VARIANTS else 99))


def _manifest_summary(run: dict[str, Any]) -> str:
    root = run.get("root")
    if root is None:
        return "N/A"
    stats = _read_json(root / "manifest_stats.json") or _read_json(root / "manifests" / "manifest_stats.json")
    if stats is None:
        return "manifest_stats.json unavailable"

    def splits(name: str) -> str:
        values = stats.get(f"{name}_splits", {})
        return ", ".join(f"{key}={values[key]}" for key in ("fit", "calibration", "test") if key in values) or "N/A"

    burst_layouts = stats.get("burst_layouts", {})
    layouts = ", ".join(f"{key}={value}" for key, value in sorted(burst_layouts.items())) or "N/A"
    return (
        f"burst={stats.get('burst_count', 'N/A')} ({splits('burst')}; layouts: {layouts}); "
        f"natural={stats.get('natural_count', 'N/A')} ({splits('natural')})"
    )


def _main_table(old_index: dict[Any, Any], new_index: dict[Any, Any] | None) -> list[str]:
    lines = [
        "| Track | r | K | Variant | V2 recall / risk / AURC | V3 recall / risk / AURC | Delta recall | Delta risk | Delta AURC |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|",
    ]
    indexes = [old_index] + ([new_index] if new_index is not None else [])
    for key in _scenario_keys(*indexes):
        old = old_index.get(key)
        new = new_index.get(key) if new_index is not None else None
        lines.append(
            f"| {key[0]} | {key[1]} | {key[2]} | {key[3]} | {_metric_tuple(old)} | "
            f"{_metric_tuple(new) if new_index is not None else 'not supplied'} | "
            f"{_delta_pp(new, old, 'exact_pass_recall') if new_index is not None else 'N/A'} | "
            f"{_delta_pp(new, old, 'selective_risk') if new_index is not None else 'N/A'} | "
            f"{_delta_decimal(new, old, 'aurc') if new_index is not None else 'N/A'} |"
        )
    return lines


def _subset_summary(row: dict[str, Any] | None) -> str:
    if row is None:
        return "N/A"
    items = row.get("n_items", "?")
    parts = [
        f"n={items}",
        f"recall={_percent(row.get('exact_pass_recall'))}",
        f"risk={_percent(row.get('selective_risk'))}",
        f"AURC={_decimal(row.get('aurc'))}",
    ]
    unreadable_total = int(row.get("unreadable_total", 0) or 0)
    if unreadable_total:
        parts.append(
            "unreadable FE="
            f"{row.get('unreadable_false_emission_count', 0)}/{unreadable_total} "
            f"({_percent(row.get('unreadable_false_emission_rate'))})"
        )
    return "; ".join(parts)


def _layout_summary(row: dict[str, Any] | None) -> str:
    if row is None:
        return "N/A"
    by_layout = row.get("by_layout", {})
    if not by_layout:
        return "N/A"
    return "<br>".join(f"{name}: {_subset_summary(value)}" for name, value in sorted(by_layout.items()))


def _condition_summary(row: dict[str, Any] | None) -> str:
    if row is None:
        return "N/A"
    by_condition = row.get("by_condition", {})
    if not by_condition:
        return "N/A"
    return "<br>".join(f"{name}: {_subset_summary(value)}" for name, value in sorted(by_condition.items()))


def _breakdown_table(
    old_index: dict[Any, Any],
    new_index: dict[Any, Any] | None,
    *,
    field: str,
    title: str,
) -> list[str]:
    lines = [f"### {title}", "", "| Track | r | K | Variant | V2 | V3 |", "|---|---:|---:|---|---|---|"]
    indexes = [old_index] + ([new_index] if new_index is not None else [])
    for key in _scenario_keys(*indexes):
        old = old_index.get(key)
        new = new_index.get(key) if new_index is not None else None
        formatter = _layout_summary if field == "by_layout" else _condition_summary
        lines.append(
            f"| {key[0]} | {key[1]} | {key[2]} | {key[3]} | {formatter(old)} | "
            f"{formatter(new) if new_index is not None else 'not supplied'} |"
        )
    return lines


def _both_glare_table(old_index: dict[Any, Any], new_index: dict[Any, Any] | None) -> list[str]:
    lines = [
        "### both_glare unreadable false emissions",
        "",
        "| r | K | Variant | V2 false / total (rate) | V3 false / total (rate) |",
        "|---:|---:|---|---:|---:|",
    ]
    indexes = [old_index] + ([new_index] if new_index is not None else [])
    for key in _scenario_keys(*indexes):
        if key[0] != "Burst":
            continue
        old = old_index.get(key, {}).get("by_condition", {}).get("both_glare")
        new = new_index.get(key, {}).get("by_condition", {}).get("both_glare") if new_index is not None else None

        def rate(value: dict[str, Any] | None) -> str:
            if value is None:
                return "N/A"
            return (
                f"{value.get('unreadable_false_emission_count', 0)}/"
                f"{value.get('unreadable_total', 0)} "
                f"({_percent(value.get('unreadable_false_emission_rate'))})"
            )

        lines.append(
            f"| {key[1]} | {key[2]} | {key[3]} | {rate(old)} | "
            f"{rate(new) if new_index is not None else 'not supplied'} |"
        )
    return lines


def _latency_table(old_index: dict[Any, Any], new_index: dict[Any, Any] | None) -> list[str]:
    lines = [
        "## Mean OCR latency",
        "",
        "Latency is repeated across variants in a metrics file, so each track/risk/budget is listed once.",
        "",
        "| Track | r | K | V2 mean_ocr_latency_ms | V3 mean_ocr_latency_ms | Delta ms | Delta % |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    keys = sorted({(k[0], k[1], k[2]) for k in old_index} | ({(k[0], k[1], k[2]) for k in new_index} if new_index else set()), key=lambda k: (k[0], float(k[1]), k[2]))
    for track, risk, budget in keys:
        old_candidates = [row for key, row in old_index.items() if key[:3] == (track, risk, budget)]
        new_candidates = [row for key, row in (new_index or {}).items() if key[:3] == (track, risk, budget)]
        old = next((row for row in old_candidates if row.get("variant") == "wreg"), old_candidates[0] if old_candidates else None)
        new = next((row for row in new_candidates if row.get("variant") == "wreg"), new_candidates[0] if new_candidates else None)
        old_ms = _number(old.get("mean_ocr_latency_ms")) if old else None
        new_ms = _number(new.get("mean_ocr_latency_ms")) if new else None
        delta_ms = "N/A" if old_ms is None or new_ms is None else f"{new_ms-old_ms:+.1f}"
        delta_pct = "N/A" if old_ms in (None, 0) or new_ms is None else f"{(new_ms/old_ms-1)*100:+.1f}%"
        lines.append(
            f"| {track} | {risk} | {budget} | {_decimal(old_ms, 1)} | "
            f"{_decimal(new_ms, 1) if new_index is not None else 'not supplied'} | {delta_ms} | {delta_pct} |"
        )
    return lines


def _per_budget_table(v2_root: Path, v3_root: Path | None) -> list[str]:
    filename = "ablation_burst_r05_per_budget.csv"

    def load(root: Path | None) -> dict[tuple[int, str], dict[str, Any]]:
        if root is None or not (root / filename).is_file():
            return {}
        with (root / filename).open(encoding="utf-8", newline="") as handle:
            return {(int(row["budget_k"]), row["variant"]): row for row in csv.DictReader(handle)}

    old_rows, new_rows = load(v2_root), load(v3_root)
    if not old_rows and not new_rows:
        return []
    lines = [
        "## Per-budget r=0.05 ablation (when the CSV artifact is available)",
        "",
        "This CSV may differ from metrics_burst_r05.json because it uses a separately calibrated gate for each K.",
        "",
        "| K | Variant | V2 recall / risk / AURC | V3 recall / risk / AURC |",
        "|---:|---|---:|---:|",
    ]
    keys = sorted(set(old_rows) | set(new_rows), key=lambda k: (k[0], VARIANTS.index(k[1]) if k[1] in VARIANTS else 99))
    for key in keys:
        lines.append(
            f"| {key[0]} | {key[1]} | {_metric_tuple(old_rows.get(key))} | "
            f"{_metric_tuple(new_rows.get(key)) if v3_root is not None else 'not supplied'} |"
        )
    return lines


def _markdown_report(v2_root: Path, v3_root: Path | None) -> str:
    old = _load_run(v2_root, "V2")
    new = _load_run(v3_root, "V3") if v3_root is not None else None
    old_index = _result_index(old)
    new_index = _result_index(new) if new is not None else None
    if not old_index:
        attempted = ", ".join(str(v2_root / name) for _, _, name, _ in METRIC_SOURCES)
        raise FileNotFoundError(f"No supported metrics JSON found under {v2_root}. Checked: {attempted}")

    lines = [
        "# Kaggle WREG results summary",
        "",
        f"- V2 directory: {v2_root}",
        f"- V3 directory: {v3_root if v3_root is not None else 'not supplied'}",
        "- Metric tuple order: exact-pass recall / selective risk / AURC. Recall and risk are percentages; lower AURC is better.",
        "- NA risk means the evaluator accepted no verifiable outputs in that subset.",
        "",
        "## Manifest volume",
        "",
        "| Run | Track counts and split breakdown |",
        "|---|---|",
        f"| V2 | {_manifest_summary(old)} |",
    ]
    if new is not None:
        lines.append(f"| V3 | {_manifest_summary(new)} |")
    lines.extend(["", "## Ablation summary", ""])
    lines.extend(_main_table(old_index, new_index))
    lines.extend(["", "## Layout breakdown", ""])
    lines.extend(_breakdown_table(old_index, new_index, field="by_layout", title="One-line and two-line"))
    lines.extend(["", "## Condition breakdown", ""])
    lines.extend(_breakdown_table(old_index, new_index, field="by_condition", title="All available conditions"))
    lines.extend([""])
    lines.extend(_both_glare_table(old_index, new_index))
    lines.extend([""])
    lines.extend(_latency_table(old_index, new_index))
    lines.extend([""])
    if v3_root is not None:
        lines.extend(_per_budget_table(v2_root, v3_root))
    elif (v2_root / "ablation_burst_r05_per_budget.csv").is_file():
        lines.extend(_per_budget_table(v2_root, None))
    lines.extend(["", "## Input artifact availability", ""])
    for run in (old, new):
        if run is None:
            continue
        missing = ", ".join(run["missing"]) if run["missing"] else "none"
        lines.append(f"- {run['label']} missing metrics files: {missing}.")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v2-dir", required=True, type=Path, help="Directory containing V2 Kaggle outputs")
    parser.add_argument("--v3-dir", type=Path, help="Optional directory containing V3 Kaggle outputs")
    parser.add_argument("--out", required=True, type=Path, help="Markdown report output path")
    args = parser.parse_args()

    report = _markdown_report(args.v2_dir, args.v3_dir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(report, encoding="utf-8")
    print(f"Wrote report: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
