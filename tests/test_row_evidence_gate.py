from __future__ import annotations

import json
import random

import cv2
import numpy as np
import pytest

from app.core.anpr import PlateReader, PlateRecognizer
from app.core.config_loader import load_config
from app.core.plate_fusion import analyze_plate_observations
from app.core.plate_geometry import prepare_ocr_payload
from app.core.row_evidence_gate import (
    VARIANT_FEATURE_NAMES,
    align_raw_to_candidate_rows,
    decide,
    extract_features,
)
from app.core.traffic_types import FramePacket, TrackObservation
from scripts.build_gate_cache import _render_synthetic_vn_plate, apply_burst_degradation


def test_top_row_glare_lowers_top_row_quality_without_extra_ocr_calls():
    plate = _render_synthetic_vn_plate("59AB12345", "two_line")
    clean_payload = prepare_ocr_payload(plate, layout="two_line")
    glared = apply_burst_degradation(plate, "top_glare", random.Random(0))
    glare_payload = prepare_ocr_payload(glared, layout="two_line")

    assert len(clean_payload["row_quality"]) == 2
    assert len(glare_payload["row_quality"]) == 2
    assert glare_payload["row_quality"][0] < clean_payload["row_quality"][0]
    assert glare_payload["row_quality"][0] < glare_payload["row_quality"][1]

    # Verify PlateReader still invokes recognizer at most 1 time per crop even with top-row glare
    ocr_calls_seen = 0

    def _ocr_fn(_img):
        nonlocal ocr_calls_seen
        ocr_calls_seen += 1
        return ("59AB12345", 0.90)

    class _FakeDetector:
        def detect(self, vehicle_crop):
            h, w = vehicle_crop.shape[:2]
            return [{"bbox": [10.0, 10.0, w - 10.0, h - 10.0], "confidence": 0.95}]

    cfg = load_config("configs/traffic/gate.example.yaml")
    reader = PlateReader(cfg, detector=_FakeDetector(), recognizer=PlateRecognizer(cfg, ocr_callable=_ocr_fn))

    # Build a synthetic frame containing the glared 2-line plate inside a vehicle box
    frame = np.zeros((300, 400, 3), dtype=np.uint8)
    frame[100 : 100 + glared.shape[0], 100 : 100 + glared.shape[1]] = glared
    obs = TrackObservation.from_detection(
        track_id=1, track_generation="1:1", class_id=0, class_name="motorbike", confidence=0.95, bbox_xyxy_px=[80, 80, 260, 220]
    )
    pkt = FramePacket(camera_id="cam01", session_id="s1", frame_idx=0, t_source_s=0.0, time_quality="replay_pts", image=frame)
    reader.observe_frame(pkt, [obs])
    dec = reader.finalize_pass("1:1", crossing_t_s=0.1)
    assert ocr_calls_seen == 1
    assert dec.ocr_calls == 1


def test_one_line_two_line_grammar_conflict_missing_split_and_boundary_alignment():
    # 1. Alignment deterministic tie-break and boundary ambiguity flag
    agrs, ambig = align_raw_to_candidate_rows("59ABX12345", "59AB12345", layout="two_line")
    assert agrs[0] < 1.0 and agrs[1] == 1.0
    assert ambig is True  # extra char right at top/bottom boundary index=4

    # 2. Raw OCR contradicts grammar (O/0 on top row in 3/5 frames): raw_top="3OA12345",
    # grammar corrects candidate to "30A12345" -> grammar_edits=1, top-row agreement penalized
    obs_two = [
        {
            "frame_idx": i,
            "bin_idx": i,
            "raw_text": "3OA12345" if i < 3 else "30A12345",
            "ocr_conf": 0.90,
            "quality_score": 0.80,
            "row_quality": [0.22, 0.92],
            "layout": "two_line",
            "split_reliable": True,
            "ocr_calls": 1,
        }
        for i in range(5)
    ]
    analysis = analyze_plate_observations(obs_two)
    assert analysis.candidate_before_soft_gate == "30A12345"
    assert analysis.grammar_edits == 1
    feats_wreg, diag = extract_features(analysis, obs_two, variant="wreg", max_budget_k=5)
    feats_glob, _ = extract_features(analysis, obs_two, variant="global", max_budget_k=5)
    assert len(feats_wreg) == len(VARIANT_FEATURE_NAMES["wreg"])
    assert len(feats_glob) == len(VARIANT_FEATURE_NAMES["global"])
    assert diag["min_S"] < diag["S_global"]
    assert diag["E_rows"][0] < diag["E_rows"][1]

    # 3. One-line plate features
    obs_one = [
        {
            "frame_idx": 0,
            "bin_idx": 0,
            "raw_text": "30A12345",
            "ocr_conf": 0.92,
            "quality_score": 0.85,
            "row_quality": [0.85],
            "layout": "one_line",
            "split_reliable": True,
            "ocr_calls": 1,
        }
    ]
    an_one = analyze_plate_observations(obs_one)
    f_one, d_one = extract_features(an_one, obs_one, variant="wreg", max_budget_k=5)
    assert f_one[2] == 0.0  # row_support_gap == 0 for 1-line
    assert f_one[-1] == 0.0  # layout_two_line_flag == 0
    assert d_one["row_split_missing"] is False

    # 4. Split unreliable / tiny flat plate triggers row_split_missing_flag
    tiny_flat = np.full((12, 24, 3), 180, dtype=np.uint8)
    tiny_payload = prepare_ocr_payload(tiny_flat, layout="two_line")
    assert tiny_payload["split_reliable"] is False
    obs_miss = [{**obs_two[0], "split_reliable": tiny_payload["split_reliable"]}]
    f_miss, _ = extract_features(analysis, obs_miss, variant="wreg")
    assert f_miss[5] == 1.0


def test_hard_reject_overrides_wreg_and_missing_artifact_errors():
    artifact = {
        "variants": {
            "wreg": {
                "feature_names": VARIANT_FEATURE_NAMES["wreg"],
                "scaler_mean": [0.0] * 8,
                "scaler_scale": [1.0] * 8,
                "coef": [2.0, 2.0, -1.0, 1.0, -0.5, -1.0, -0.5, 0.0],
                "intercept": 3.0,
                "threshold": 0.1,
            }
        }
    }
    # Even with overwhelmingly positive features, hard reject MUST block release
    for reason in ("ambiguous_owner", "unsupported_format"):
        gdec = decide(
            [1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            artifact,
            variant="wreg",
            candidate="59AB12345",
            hard_reject_reason=reason,
        )
        assert gdec.accepted is False
        assert gdec.plate_text is None
        assert gdec.plate_status == reason

    # Missing artifact raises explicit error
    with pytest.raises(ValueError, match="requires a calibrated artifact"):
        decide([0.0] * 8, None, variant="wreg", candidate="59AB12345")

    # Missing artifact file configured on PlateReader raises FileNotFoundError
    cfg = load_config("configs/traffic/gate.example.yaml")
    cfg.setdefault("anpr", {})
    cfg["anpr"]["gate_variant"] = "wreg"
    cfg["anpr"]["gate_artifact_path"] = "runs/does_not_exist_gate.json"
    with pytest.raises(FileNotFoundError):
        PlateReader(cfg, detector=object(), recognizer=PlateRecognizer(cfg, ocr_callable=lambda _: ("59AB12345", 0.9)))
