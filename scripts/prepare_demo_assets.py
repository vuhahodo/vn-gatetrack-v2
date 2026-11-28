"""Prepare verified-correct VN GateTrack V2 demo plate assets from local test crops."""
from __future__ import annotations

import glob
import json
import os
import shutil
import sys
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.core.plate_fusion import VNPlateGrammar, analyze_plate_observations
from app.core.row_evidence_gate import decide, extract_features, load_gate_artifact


def main() -> None:
    df = pd.read_parquet("runs/kaggle_wreg_out_v3/cache_natural.parquet")
    gate_artifact = load_gate_artifact("runs/kaggle_wreg_out_v3/row_gate_natural_r05.json")
    grammar_cfg = yaml.safe_load(Path("configs/traffic/vn_plate_templates.yaml").read_text(encoding="utf-8"))
    grammar = VNPlateGrammar(grammar_cfg)

    phm = df[
        (df["condition"] == "natural_phm")
        & (df["split"] == "test")
        & (df["candidate_before_soft_gate"] == df["gt_text"])
    ]
    imgs = glob.glob(
        r"C:\Users\Admin\.gemini\antigravity\brain\bedcb1af-12f0-48d0-a17e-228ecbc94bcd\scratch\ds_check\dataset\test\*.jpg"
    )
    by_gt: dict[str, list[str]] = {}
    for p in imgs:
        by_gt.setdefault(os.path.basename(p).split("_")[0], []).append(p)

    out_dir = Path("assets/demo_plates")
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict] = []

    for _, row in phm.iterrows():
        gt = str(row["gt_text"])
        if gt not in by_gt:
            continue
        obs = json.loads(row["observations_json"])
        analysis = analyze_plate_observations(
            obs[:1],
            grammar=grammar,
            use_grammar=bool(row.get("use_grammar", True)),
        )
        feats, diags = extract_features(analysis, obs, variant="wreg", max_budget_k=1)
        decision = decide(
            feats,
            gate_artifact,
            variant="wreg",
            candidate=analysis.candidate_before_soft_gate,
            hard_reject_reason=analysis.hard_reject_reason,
            diagnostics=diags,
        )
        print(
            f"{row['source_id']} {gt} ({row['layout']}): "
            f"prob={decision.probability:.4f} tau={decision.threshold:.4f} accept={decision.accepted}"
        )
        if decision.accepted and decision.plate_text == gt:
            src_path = by_gt[gt][0]
            dst = out_dir / os.path.basename(src_path)
            shutil.copy2(src_path, dst)
            manifest.append(
                {
                    "source_id": str(row["source_id"]),
                    "gt_text": gt,
                    "layout": str(row["layout"]),
                    "image_path": dst.as_posix(),
                    "wreg_prob": round(float(decision.probability), 4),
                    "wreg_threshold": round(float(decision.threshold), 4),
                    "fusion_margin": round(float(row["fusion_margin"]), 4),
                    "candidate_text": str(analysis.candidate_before_soft_gate),
                    "v1_plate_text": str(row["v1_plate_text"]),
                    "observations": obs[:1],
                    "diagnostics": diags,
                }
            )

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {len(manifest)} verified PASS plates to {out_dir / 'manifest.json'}")


if __name__ == "__main__":
    main()
