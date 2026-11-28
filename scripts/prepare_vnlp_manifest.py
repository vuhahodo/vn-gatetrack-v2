"""Prepare leak-free JSONL manifests for VN GateTrack V2 real-data evaluation.

Supports:
  - `phmthanhlm/license-plates-vietnamese` (`rec_gt_train.txt` / `rec_gt_test.txt` + crops)
  - `topkek69/vietnamese-license-plate-ocr` (`labels/crop_labels.csv` + `cropped/`)

Produces:
  1. `burst_manifest.jsonl`   : Controlled multi-frame (`K=5`) bursts (`clean`, `top_glare`,
                                `bottom_glare`, `uniform_blur`, `both_glare`), `synthetic_burst=True`
  2. `natural_manifest.jsonl` : Un-altered real plate crops (`crop_paths=[path]`), `synthetic_burst=False`

Both manifests split strictly by normalized `identity_group` hash so zero plates cross
`fit` / `calibration` / `test`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Any

import cv2
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.core.plate_fusion import normalize_plate_text
from app.core.plate_geometry import infer_plate_layout


def assign_split_by_identity(
    identity_group: str,
    *,
    seed: int = 42,
    fit_ratio: float = 0.45,
    cal_ratio: float = 0.25,
) -> str:
    """Deterministically assign split from `identity_group` alone (zero leakage by construction)."""
    digest = hashlib.sha256(f"{seed}:{identity_group}".encode("utf-8")).hexdigest()
    u = int(digest[:12], 16) / float(16**12)
    if u < fit_ratio:
        return "fit"
    if u < (fit_ratio + cal_ratio):
        return "calibration"
    return "test"


def parse_phmthanhlm(root_dir: Path, *, seed: int = 42) -> list[dict[str, Any]]:
    """Load `phmthanhlm/license-plates-vietnamese` cropped plates with GT transcripts."""
    gt_files = sorted(root_dir.rglob("rec_gt_*.txt"))
    if not gt_files:
        return []

    records: list[dict[str, Any]] = []
    seen_paths: set[Path] = set()
    for gt_file in gt_files:
        ds_dir = gt_file.parent
        for idx, line in enumerate(gt_file.read_text(encoding="utf-8", errors="replace").splitlines()):
            if not line.strip() or "\t" not in line:
                continue
            rel_path, raw_label = line.split("\t", 1)
            gt_norm = normalize_plate_text(raw_label)
            if len(gt_norm) < 4:
                continue
            img_path = (ds_dir / rel_path.lstrip("./")).resolve()
            if img_path in seen_paths or not img_path.exists():
                continue
            img = cv2.imread(str(img_path))
            if img is None or img.shape[0] < 8 or img.shape[1] < 12:
                continue
            seen_paths.add(img_path)
            layout = infer_plate_layout(img, aspect_thresh=2.1)
            records.append(
                {
                    "source_id": f"phm_{gt_file.stem}_{idx:05d}",
                    "dataset": "phmthanhlm",
                    "identity_group": gt_norm,
                    "split": assign_split_by_identity(gt_norm, seed=seed),
                    "layout": layout,
                    "gt_text": gt_norm,
                    "readable_by_human": True,
                    "owner_status": "assigned",
                    "image_path": str(img_path),
                    "natural_condition": "natural_phm",
                    "height_px": int(img.shape[0]),
                    "width_px": int(img.shape[1]),
                }
            )
    return records


def parse_topkek69(
    root_dir: Path,
    *,
    seed: int = 42,
    include_types: tuple[int, ...] = (0, 1, 2, 3),
) -> list[dict[str, Any]]:
    """Load `topkek69/vietnamese-license-plate-ocr` real crop annotations (`crop_labels.csv`)."""
    csv_candidates = sorted(root_dir.rglob("crop_labels.csv"))
    if not csv_candidates:
        return []
    csv_path = csv_candidates[0]
    direct_cropped = csv_path.parent.parent / "cropped"
    if direct_cropped.is_dir():
        cropped_dir = direct_cropped
    else:
        cropped_dirs = sorted(root_dir.rglob("cropped"))
        if not cropped_dirs:
            return []
        cropped_dir = cropped_dirs[0]

    df = pd.read_csv(csv_path)
    records: list[dict[str, Any]] = []
    for idx, row in df.iterrows():
        t_val = int(row.get("Type", 0))
        if t_val not in include_types:
            continue
        gt_norm = normalize_plate_text(str(row.get("Label", "")))
        if len(gt_norm) < 4:
            continue
        name = str(row.get("Name", "")).strip()
        if not name:
            continue
        img_path = (cropped_dir / name).resolve()
        if not img_path.exists():
            continue
        img = cv2.imread(str(img_path))
        if img is None or img.shape[0] < 8 or img.shape[1] < 12:
            continue
        layout = infer_plate_layout(img, aspect_thresh=2.1)
        nat_cond = "natural_lowres" if t_val in (1, 3) else "natural_car"
        records.append(
            {
                "source_id": f"tk_{t_val}_{idx:05d}",
                "dataset": "topkek69",
                "identity_group": gt_norm,
                "split": assign_split_by_identity(gt_norm, seed=seed),
                "layout": layout,
                "gt_text": gt_norm,
                "readable_by_human": True,
                "owner_status": "assigned",
                "image_path": str(img_path),
                "natural_condition": nat_cond,
                "topkek_type": t_val,
                "height_px": int(img.shape[0]),
                "width_px": int(img.shape[1]),
            }
        )
    return records


def _assign_burst_condition(idx: int) -> tuple[str, bool]:
    """Deterministic balanced schedule: clean / top_glare / bottom_glare / uniform_blur / both_glare."""
    schedule = [
        ("clean", True),
        ("top_glare", True),
        ("top_glare", True),
        ("uniform_blur", True),
        ("bottom_glare", True),
        ("clean", True),
        ("top_glare", True),
        ("uniform_blur", True),
        ("bottom_glare", True),
        ("both_glare", False),  # 10% heavily saturated/blurred -> human-unreadable negative control
    ]
    return schedule[idx % len(schedule)]


def _stratified_cap(
    records: list[dict[str, Any]],
    max_items: int | None,
    *,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Subsample evenly across `(layout, split)` without breaking identity_group assignment."""
    if max_items is None or max_items <= 0 or len(records) <= max_items:
        return list(records)
    rng = random.Random(seed)
    two_line = [r for r in records if r["layout"] == "two_line"]
    one_line = [r for r in records if r["layout"] != "two_line"]
    rng.shuffle(two_line)
    rng.shuffle(one_line)
    # Keep ~70% two_line (target regime of WREG) and ~30% one_line (or all available one_line)
    n_one = min(len(one_line), max(1, int(round(max_items * 0.30))))
    n_two = min(len(two_line), max_items - n_one)
    kept = two_line[:n_two] + one_line[:n_one]
    if len(kept) < max_items:
        rem = [r for r in (two_line[n_two:] + one_line[n_one:])]
        kept.extend(rem[: max_items - len(kept)])
    kept.sort(key=lambda r: str(r["source_id"]))
    return kept


def build_manifests(
    *,
    phm_dir: Path | None,
    topkek_dir: Path | None,
    out_dir: Path,
    max_burst_items: int = 900,
    max_natural_items: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Build both `burst_manifest.jsonl` and `natural_manifest.jsonl` with summary stats."""
    phm_recs = parse_phmthanhlm(phm_dir, seed=seed) if phm_dir and phm_dir.exists() else []
    tk_recs = parse_topkek69(topkek_dir, seed=seed) if topkek_dir and topkek_dir.exists() else []

    all_recs = phm_recs + tk_recs
    if not all_recs:
        raise ValueError("No valid VN plate records found in provided dataset directories.")

    # For burst track: prefer higher-res crisp plates (phmthanhlm + topkek Type 0/2) so synthetic glare
    # and natural crop quality are cleanly separated.
    burst_pool = phm_recs + [r for r in tk_recs if r.get("topkek_type", 0) in (0, 2)]
    burst_selected = _stratified_cap(burst_pool, max_burst_items, seed=seed)

    # Sort deterministically by identity_group so burst conditions remain balanced across splits
    burst_selected.sort(key=lambda r: (r["split"], r["layout"], r["identity_group"], r["source_id"]))
    burst_rows: list[dict[str, Any]] = []
    for idx, rec in enumerate(burst_selected):
        cond, readable = _assign_burst_condition(idx)
        burst_rows.append(
            {
                "source_id": f"burst_{rec['source_id']}",
                "identity_group": rec["identity_group"],
                "split": rec["split"],
                "layout": rec["layout"],
                "gt_text": rec["gt_text"],
                "readable_by_human": readable,
                "owner_status": "assigned",
                "condition": cond,
                "image_path": rec["image_path"],
                "synthetic_burst": True,
                "dataset": rec["dataset"],
            }
        )

    # For natural track: un-altered real crops including topkek Type 1/3 real low-res plates
    natural_selected = _stratified_cap(all_recs, max_natural_items, seed=seed + 1)
    natural_rows: list[dict[str, Any]] = []
    for rec in natural_selected:
        natural_rows.append(
            {
                "source_id": f"nat_{rec['source_id']}",
                "identity_group": rec["identity_group"],
                "split": rec["split"],
                "layout": rec["layout"],
                "gt_text": rec["gt_text"],
                "readable_by_human": True,
                "owner_status": "assigned",
                "condition": rec["natural_condition"],
                "crop_paths": [rec["image_path"]],
                "synthetic_burst": False,
                "dataset": rec["dataset"],
            }
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    burst_path = out_dir / "burst_manifest.jsonl"
    nat_path = out_dir / "natural_manifest.jsonl"
    burst_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in burst_rows) + "\n", encoding="utf-8")
    nat_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in natural_rows) + "\n", encoding="utf-8")

    stats = {
        "phm_total": len(phm_recs),
        "topkek_total": len(tk_recs),
        "burst_manifest": str(burst_path),
        "burst_count": len(burst_rows),
        "burst_splits": {s: sum(1 for r in burst_rows if r["split"] == s) for s in ("fit", "calibration", "test")},
        "burst_layouts": {lay: sum(1 for r in burst_rows if r["layout"] == lay) for lay in sorted({r["layout"] for r in burst_rows})},
        "natural_manifest": str(nat_path),
        "natural_count": len(natural_rows),
        "natural_splits": {s: sum(1 for r in natural_rows if r["split"] == s) for s in ("fit", "calibration", "test")},
        "natural_conditions": {c: sum(1 for r in natural_rows if r["condition"] == c) for c in sorted({r["condition"] for r in natural_rows})},
    }
    (out_dir / "manifest_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare VNLP / Kaggle VNLP manifests for WREG V2")
    parser.add_argument("--phm-dir", default=None, help="Root directory containing phmthanhlm/license-plates-vietnamese")
    parser.add_argument("--topkek-dir", default=None, help="Root directory containing topkek69/vietnamese-license-plate-ocr")
    parser.add_argument("--out-dir", required=True, help="Output directory for JSONL manifests")
    parser.add_argument("--max-burst-items", type=int, default=900)
    parser.add_argument("--max-natural-items", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    stats = build_manifests(
        phm_dir=Path(args.phm_dir) if args.phm_dir else None,
        topkek_dir=Path(args.topkek_dir) if args.topkek_dir else None,
        out_dir=Path(args.out_dir),
        max_burst_items=args.max_burst_items,
        max_natural_items=args.max_natural_items,
        seed=args.seed,
    )
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
