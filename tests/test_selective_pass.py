from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd
import pytest
import yaml

from eval.selective_pass import run_evaluation
from scripts.build_gate_cache import build_cache, check_no_identity_leakage
from scripts.fit_row_gate import fit_gate_from_cache
from scripts.prepare_vnlp_manifest import assign_split_by_identity, build_manifests


def _obs(text: str, conf: float, q_top: float, q_bot: float, n: int = 5, layout: str = "two_line"):
    return [
        {
            "frame_idx": i,
            "bin_idx": i,
            "raw_text": text,
            "ocr_conf": conf,
            "quality_score": (q_top + q_bot) / 2.0,
            "row_quality": [q_top, q_bot] if layout == "two_line" else [q_top],
            "layout": layout,
            "split_reliable": True,
            "ocr_calls": 1,
        }
        for i in range(n)
    ]


def test_identity_leakage_and_budget_guard_in_cache_builder(tmp_path):
    leak_manifest = [
        {"source_id": "a1", "identity_group": "59AB12345", "split": "fit"},
        {"source_id": "a2", "identity_group": "59AB12345", "split": "test"},
    ]
    with pytest.raises(ValueError, match="Identity leakage"):
        check_no_identity_leakage(leak_manifest)

    bad_budget_manifest = tmp_path / "bad_budget.jsonl"
    bad_budget_manifest.write_text(
        json.dumps(
            {
                "source_id": "over1",
                "identity_group": "30A12345",
                "split": "test",
                "layout": "one_line",
                "gt_text": "30A12345",
                "readable_by_human": True,
                "owner_status": "assigned",
                "observations": _obs("30A12345", 0.9, 0.8, 0.8, n=7, layout="one_line"),
            }
        )
        + "\n",
        encoding="utf-8",
    )
    cfg = yaml.safe_load(Path("configs/traffic/row_gate_v2.yaml").read_text(encoding="utf-8"))
    with pytest.raises(ValueError, match="exceeded budget"):
        build_cache(
            source="gate-video",
            manifest_path=bad_budget_manifest,
            config=cfg,
            out_path=tmp_path / "out.parquet",
            ocr_backend="cached",
        )


def test_insufficient_calibration_instead_of_accept_zero(tmp_path):
    # Calibration has too few samples -> must emit status='insufficient_calibration'
    rows = []
    for i in range(6):
        is_ok = i % 2 == 0
        obs = _obs("59AB12345" if is_ok else "59XY12345", 0.9, 0.8, 0.8, n=3)
        rows.append(
            {
                "source_id": f"f{i}",
                "identity_group": f"id_f{i}",
                "split": "fit",
                "source_type": "synthetic-smoke",
                "layout": "two_line",
                "gt_text": "59AB12345",
                "readable_by_human": True,
                "owner_status": "assigned",
                "use_grammar": True,
                "candidate_before_soft_gate": "59AB12345" if is_ok else "59XY12345",
                "fusion_margin": 0.3,
                "grammar_edits": 0,
                "hard_reject_reason": None,
                "observations_json": json.dumps(obs),
            }
        )
    # Only 2 calibration rows with min_calibration_samples=10 -> insufficient_calibration
    for i in range(2):
        rows.append({**rows[0], "source_id": f"c{i}", "identity_group": f"id_c{i}", "split": "calibration"})

    cache_p = tmp_path / "tiny.parquet"
    pd.DataFrame(rows).to_parquet(cache_p, index=False)
    art = fit_gate_from_cache(
        cache_path=cache_p,
        risk_target=0.02,
        min_calibration_samples=10,
        out_path=tmp_path / "gate.json",
    )
    assert art["status"] == "insufficient_calibration"


def test_hand_counted_crop_track_and_gate_pass_denominators(tmp_path):
    # Hand-crafted 5 test items on crop-track (using v1 variant for exact deterministic counting):
    # 1) Clean verifiable plate, accepted & correct -> correct_accepted +1
    # 2) Wrong verifiable plate (valid format 59XY12345 != 59AB12345), accepted -> wrong_accepted +1
    # 3) Weak verifiable plate (low weight -> V1 unknown) -> rejected, hurts recall
    # 4) Unreadable plate (readable_by_human=False), yet high OCR conf -> accepted unreadable emission!
    # 5) Readable but missing GT (gt_text=""), accepted -> unverifiable_outputs +1 (excluded from selective_risk!)
    records = [
        {
            "source_id": "t1",
            "identity_group": "g1",
            "split": "test",
            "layout": "two_line",
            "gt_text": "59AB12345",
            "readable_by_human": True,
            "owner_status": "assigned",
            "observations": _obs("59AB12345", 0.92, 0.85, 0.85, n=5),
            "camera_id": "cam01",
            "crossing_t_s": 10.0,
            "direction": "in",
            "bbox": [100, 100, 200, 250],
        },
        {
            "source_id": "t2",
            "identity_group": "g2",
            "split": "test",
            "layout": "two_line",
            "gt_text": "59AB12345",
            "readable_by_human": True,
            "owner_status": "assigned",
            "observations": _obs("59XY12345", 0.92, 0.85, 0.85, n=5),
            "camera_id": "cam01",
            "crossing_t_s": 20.0,
            "direction": "in",
            "bbox": [100, 100, 200, 250],
        },
        {
            "source_id": "t3",
            "identity_group": "g3",
            "split": "test",
            "layout": "two_line",
            "gt_text": "59AB12345",
            "readable_by_human": True,
            "owner_status": "assigned",
            "observations": _obs("59AB12345", 0.10, 0.10, 0.10, n=1),  # weight=0.01 < 0.45 -> V1 unknown
            "camera_id": "cam01",
            "crossing_t_s": 30.0,
            "direction": "in",
            "bbox": [100, 100, 200, 250],
        },
        {
            "source_id": "t4",
            "identity_group": "g4",
            "split": "test",
            "layout": "two_line",
            "gt_text": "",
            "readable_by_human": False,
            "owner_status": "assigned",
            "observations": _obs("59AB99999", 0.90, 0.85, 0.85, n=5),
            "camera_id": "cam01",
            "crossing_t_s": 40.0,
            "direction": "in",
            "bbox": [100, 100, 200, 250],
        },
        {
            "source_id": "t5",
            "identity_group": "g5",
            "split": "test",
            "layout": "two_line",
            "gt_text": "",
            "readable_by_human": True,
            "owner_status": "assigned",
            "observations": _obs("59AB77777", 0.90, 0.85, 0.85, n=5),
            "camera_id": "cam01",
            "crossing_t_s": 50.0,
            "direction": "in",
            "bbox": [100, 100, 200, 250],
        },
    ]
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    cfg = yaml.safe_load(Path("configs/traffic/row_gate_v2.yaml").read_text(encoding="utf-8"))
    cache_p = tmp_path / "hand.parquet"
    build_cache(source="gate-video", manifest_path=manifest, config=cfg, out_path=cache_p, ocr_backend="cached")

    res_crop = run_evaluation(
        mode="crop-track",
        cache_path=cache_p,
        split="test",
        gate_path=None,
        variants=["v1", "wreg"],
        budgets=[5],
        out_dir=tmp_path / "eval_crop",
    )
    v1_row = next(r for r in res_crop["results"] if r["variant"] == "v1")
    wreg_row = next(r for r in res_crop["results"] if r["variant"] == "wreg")
    assert wreg_row["status"] == "not_evaluated"
    assert v1_row["n_verifiable_gt"] == 3
    assert v1_row["accepted_verifiable"] == 2
    assert v1_row["correct_accepted"] == 1
    assert v1_row["wrong_accepted"] == 1
    assert math.isclose(v1_row["selective_risk"], 0.5, abs_tol=1e-6)
    assert math.isclose(v1_row["exact_pass_recall"], 1.0 / 3.0, abs_tol=1e-6)
    assert v1_row["unreadable_total"] == 1
    assert v1_row["unreadable_false_emission_count"] == 1
    assert v1_row["unverifiable_outputs"] == 1
    assert v1_row["max_n_crops_encoded"] == 5

    # Now test gate-pass mode with separate GT manifest having:
    # - missed GT pass (t=60.0s, never predicted)
    # - ID swap on t1 (pred matches t1 by time/bbox, but owner_id differs -> selective_risk error!)
    # - duplicate accepted pass (t5 at 50.0s vs extra pred or unmatched)
    gt_file = tmp_path / "gt_gate.jsonl"
    gt_rows = [
        {"camera_id": "cam01", "crossing_t_s": 10.0, "direction": "in", "bbox": [100, 100, 200, 250], "gt_text": "59AB12345", "readable_by_human": True, "owner_id": "car_A"},
        {"camera_id": "cam01", "crossing_t_s": 20.0, "direction": "in", "bbox": [100, 100, 200, 250], "gt_text": "59AB12345", "readable_by_human": True, "owner_id": "g2"},
        {"camera_id": "cam01", "crossing_t_s": 30.0, "direction": "in", "bbox": [100, 100, 200, 250], "gt_text": "59AB12345", "readable_by_human": True, "owner_id": "g3"},
        {"camera_id": "cam01", "crossing_t_s": 40.0, "direction": "in", "bbox": [100, 100, 200, 250], "gt_text": "", "readable_by_human": False, "owner_id": "g4"},
        {"camera_id": "cam01", "crossing_t_s": 60.0, "direction": "in", "bbox": [100, 100, 200, 250], "gt_text": "59AB88888", "readable_by_human": True, "owner_id": "g6"},
    ]
    gt_file.write_text("\n".join(json.dumps(g) for g in gt_rows) + "\n", encoding="utf-8")
    res_gate = run_evaluation(
        mode="gate-pass",
        cache_path=cache_p,
        split="test",
        gate_path=None,
        variants=["v1"],
        budgets=[5],
        out_dir=tmp_path / "eval_gate",
        gt_manifest_path=gt_file,
    )
    g_v1 = res_gate["results"][0]
    assert g_v1["missed_gt_passes"] == 1  # t=60.0s missed
    assert g_v1["unmatched_pred_passes"] == 1  # t=50.0s has no GT pass -> unmatched accepted counts as error!
    assert g_v1["correct_accepted"] == 0  # t1 swapped owner (g1 != car_A), t2 wrong text
    assert g_v1["wrong_accepted"] == 3  # t1 owner swap + t2 wrong text + t5 unmatched pred
    assert math.isclose(g_v1["selective_risk"], 1.0, abs_tol=1e-6)
    assert g_v1["unreadable_false_emission_count"] == 1


def test_end_to_end_synthetic_smoke_fit_and_ablation(tmp_path):
    cfg = yaml.safe_load(Path("configs/traffic/row_gate_v2.yaml").read_text(encoding="utf-8"))
    cache_p = tmp_path / "smoke.parquet"
    build_cache(source="synthetic-smoke", manifest_path=None, config=cfg, out_path=cache_p, ocr_backend="synthetic-sim")

    art = fit_gate_from_cache(
        cache_path=cache_p,
        fit_split="fit",
        threshold_split="calibration",
        risk_target=0.05,
        out_path=tmp_path / "row_gate.json",
    )
    assert art["status"] == "ok"

    summary = run_evaluation(
        mode="crop-track",
        cache_path=cache_p,
        split="test",
        gate_path=tmp_path / "row_gate.json",
        variants=["v1", "global", "wreg", "wreg_no_row"],
        budgets=[1, 3, 5],
        out_dir=tmp_path / "smoke_eval",
    )
    assert len(summary["results"]) == 12
    assert all(r["status"] == "evaluated" for r in summary["results"])
    assert all(r["max_n_crops_encoded"] <= r["budget_k"] for r in summary["results"])
    assert (tmp_path / "smoke_eval" / "ablation.csv").exists()
    assert (tmp_path / "smoke_eval" / "metrics.json").exists()
    metrics_json = json.loads((tmp_path / "smoke_eval" / "metrics.json").read_text(encoding="utf-8"))
    assert "by_condition" in metrics_json["results"][0]
    assert "mean_ocr_latency_ms" in metrics_json["results"][0]


def test_prepare_vnlp_manifest_zero_leakage_and_paddle_adapter(tmp_path):
    import cv2
    import numpy as np
    from app.core.paddle_adapter import run_paddle_ocr

    # Create synthetic phmthanhlm + topkek69 directory layouts including overlapping plate text across files
    phm_dir = tmp_path / "phm" / "dataset"
    (phm_dir / "train").mkdir(parents=True)
    (phm_dir / "test").mkdir(parents=True)
    img_two = np.full((80, 110, 3), 230, dtype=np.uint8)
    img_one = np.full((40, 140, 3), 230, dtype=np.uint8)
    cv2.imwrite(str(phm_dir / "train" / "a.jpg"), img_two)
    cv2.imwrite(str(phm_dir / "test" / "b.jpg"), img_two)
    cv2.imwrite(str(phm_dir / "train" / "c.jpg"), img_one)
    (phm_dir / "rec_gt_train.txt").write_text("./train/a.jpg\t59AB12345\n./train/c.jpg\t30A12345\n", encoding="utf-8")
    (phm_dir / "rec_gt_test.txt").write_text("./test/b.jpg\t59AB12345\n", encoding="utf-8")

    tk_dir = tmp_path / "topkek"
    (tk_dir / "labels").mkdir(parents=True)
    (tk_dir / "cropped").mkdir(parents=True)
    cv2.imwrite(str(tk_dir / "cropped" / "type4_0.jpg"), np.full((24, 36, 3), 210, dtype=np.uint8))
    (tk_dir / "labels" / "crop_labels.csv").write_text("Name,Label,Type\ntype4_0.jpg,60A 00576,1\n", encoding="utf-8")

    stats = build_manifests(
        phm_dir=tmp_path / "phm",
        topkek_dir=tk_dir,
        out_dir=tmp_path / "manifests",
        max_burst_items=50,
        max_natural_items=50,
    )
    assert stats["phm_total"] == 3
    assert stats["topkek_total"] == 1

    # Verify zero identity leakage despite identical plate '59AB12345' in phm train and test
    nat_rows = [json.loads(ln) for ln in Path(stats["natural_manifest"]).read_text(encoding="utf-8").splitlines() if ln.strip()]
    check_no_identity_leakage(nat_rows)
    assert all(assign_split_by_identity(r["identity_group"]) == r["split"] for r in nat_rows)

    # Verify PaddleOCR v2 (unsorted boxes!) and v3 dict responses join left-to-right deterministically
    class _FakePaddleV2:
        def ocr(self, _img, cls=False):
            return [[
                [[[80, 5], [140, 5], [140, 30], [80, 30]], ("12345", 0.99)],
                [[[5, 5], [60, 5], [60, 30], [5, 30]], ("59AB", 0.85)],
            ]]

    class _FakePaddleV3:
        def predict(self, _img):
            return [{
                "rec_texts": ["12345", "59AB"],
                "rec_scores": [0.98, 0.82],
                "rec_polys": [
                    [[80, 5], [140, 5], [140, 30], [80, 30]],
                    [[5, 5], [60, 5], [60, 30], [5, 30]],
                ],
            }]

    txt2, conf2 = run_paddle_ocr(_FakePaddleV2(), img_two)
    txt3, conf3 = run_paddle_ocr(_FakePaddleV3(), img_two)
    assert txt2 == "59AB12345" and math.isclose(conf2, 0.92, abs_tol=1e-6)
    assert txt3 == "59AB12345" and math.isclose(conf3, 0.90, abs_tol=1e-6)

    # Verify bundle packager refuses unsafe overlapping directories
    from scripts.package_kaggle_bundle import stage_kaggle_code_dataset
    repo_root = Path(__file__).resolve().parent.parent
    with pytest.raises(ValueError, match="Unsafe Kaggle bundle"):
        stage_kaggle_code_dataset(repo_root=repo_root, out_dir=repo_root / "app")
