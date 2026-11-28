from __future__ import annotations

import numpy as np

from app.core.anpr import PlateReader, PlateRecognizer
from app.core.config_loader import load_config
from app.core.plate_fusion import (
    PassPlateBuffer,
    VNPlateGrammar,
    baseline_best_frame,
    baseline_majority_vote,
    fuse_plate_observations,
)
from app.core.plate_geometry import (
    PlateCandidate,
    assign_plates_to_tracks,
    build_two_line_strip,
    is_likely_two_line,
    rectify_plate_crop,
)
from app.core.traffic_pipeline import TrafficPipeline
from app.core.traffic_types import FramePacket, TrackObservation


def test_ambiguous_owner_rejection_when_two_vehicles_overlap():
    t1 = TrackObservation.from_detection(
        track_id=1, track_generation="1:1", class_id=0, class_name="car", confidence=0.9, bbox_xyxy_px=[100, 100, 300, 300]
    )
    t2 = TrackObservation.from_detection(
        track_id=2, track_generation="2:1", class_id=0, class_name="car", confidence=0.9, bbox_xyxy_px=[105, 100, 305, 300]
    )
    # Plate lies equally inside both heavily overlapping boxes -> ambiguous_owner
    plate_dets = [{"bbox_xyxy_px": [180.0, 220.0, 230.0, 250.0], "confidence": 0.92}]
    assigned = assign_plates_to_tracks(plate_dets, [t1, t2], ambiguity_margin=0.15)
    assert len(assigned) == 1
    assert assigned[0]["owner_track_generation"] is None
    assert assigned[0]["owner_reason"] == "ambiguous_owner"

    # Separated vehicles assign cleanly 1-to-1
    t2_sep = TrackObservation.from_detection(
        track_id=2, track_generation="2:1", class_id=0, class_name="car", confidence=0.9, bbox_xyxy_px=[400, 100, 600, 300]
    )
    assigned_sep = assign_plates_to_tracks(plate_dets, [t1, t2_sep], ambiguity_margin=0.15)
    assert assigned_sep[0]["owner_track_generation"] == "1:1"
    assert assigned_sep[0]["owner_reason"] == "assigned"


def test_five_bin_budget_limit_and_generation_isolation():
    buf = PassPlateBuffer(pre_window_s=1.0, post_window_s=0.5, max_buffer_size=30, max_ocr_calls=5)
    for idx in range(20):
        t_s = 9.0 + idx * 0.075
        buf.add_candidate(
            "7:1",
            PlateCandidate(
                frame_idx=idx,
                t_source_s=t_s,
                bbox_xyxy_px=[10, 10, 80, 40],
                detector_conf=0.8,
                owner_track_generation="7:1",
                owner_reason="assigned",
                quality_score=0.4 + 0.02 * idx,
            ),
        )
    selected = buf.select_for_pass("7:1", crossing_t_s=10.0)
    assert 1 <= len(selected) <= 5
    # Recycled numeric ID "7:2" must NOT inherit "7:1" evidence
    assert buf.select_for_pass("7:2", crossing_t_s=10.0) == []


def test_fusion_grammar_confusion_insertion_deletion_tie_and_unsupported():
    grammar = VNPlateGrammar.from_yaml()

    # Case 1: Confusion characters (O/0, S/5, Z/2) + insertion/deletion; fusion recovers 30A12345
    obs = [
        {"frame_idx": 1, "raw_text": "3OA12345", "ocr_conf": 0.90, "quality_score": 0.85, "ocr_calls": 1},
        {"frame_idx": 2, "raw_text": "30A1Z345", "ocr_conf": 0.88, "quality_score": 0.80, "ocr_calls": 1},
        {"frame_idx": 3, "raw_text": "30A1234S", "ocr_conf": 0.86, "quality_score": 0.82, "ocr_calls": 1},
        {"frame_idx": 4, "raw_text": "30A1234", "ocr_conf": 0.70, "quality_score": 0.55, "ocr_calls": 1},  # deletion
        {"frame_idx": 5, "raw_text": "30A123455", "ocr_conf": 0.50, "quality_score": 0.40, "ocr_calls": 1},  # insertion
    ]
    dec = fuse_plate_observations(obs, grammar=grammar)
    assert dec.plate_status == "confirmed"
    assert dec.plate_text == "30A12345"
    assert dec.ocr_calls == 5

    # Case 2: Exact tie between two valid plates -> unknown (must refuse to guess)
    tie_obs = [
        {"frame_idx": 1, "raw_text": "30A12345", "ocr_conf": 0.85, "quality_score": 0.80, "ocr_calls": 1},
        {"frame_idx": 2, "raw_text": "30A67890", "ocr_conf": 0.85, "quality_score": 0.80, "ocr_calls": 1},
    ]
    tie_dec = fuse_plate_observations(tie_obs, grammar=grammar)
    assert tie_dec.plate_text is None
    assert tie_dec.plate_status == "unknown"

    # Case 3: Empty OCR -> unknown
    empty_dec = fuse_plate_observations([{"frame_idx": 1, "raw_text": "", "ocr_conf": 0.0, "quality_score": 0.7}], grammar=grammar)
    assert empty_dec.plate_text is None
    assert empty_dec.plate_status == "unknown"

    # Case 4: Legacy 4-digit / out-of-scope plate -> unsupported_format with raw_consensus
    leg_obs = [
        {"frame_idx": 1, "raw_text": "29A1234", "ocr_conf": 0.95, "quality_score": 0.9, "ocr_calls": 1},
        {"frame_idx": 2, "raw_text": "29A1234", "ocr_conf": 0.94, "quality_score": 0.9, "ocr_calls": 1},
    ]
    leg_dec = fuse_plate_observations(leg_obs, grammar=grammar)
    assert leg_dec.plate_text is None
    assert leg_dec.plate_status == "unsupported_format"
    assert leg_dec.raw_consensus == "29A1234"

    # Baselines work cleanly for ablation A1
    assert baseline_best_frame(obs).plate_text == "3OA12345"
    assert baseline_majority_vote(tie_obs).plate_status == "unknown"


def test_rectification_and_two_line_strip():
    # Plain uniform crop -> contour quad fails -> returns fallback without crashing
    plain = np.full((30, 80, 3), 200, dtype=np.uint8)
    out, quad, status = rectify_plate_crop(plain)
    assert status == "fallback" and quad is None and out.shape == plain.shape

    # Synthetic white rectangular card on dark background -> contour quad succeeds
    card = np.zeros((100, 180, 3), dtype=np.uint8)
    pts = np.array([[20, 20], [155, 15], [160, 80], [15, 85]], dtype=np.int32)
    cv_available = True
    if cv_available:
        import cv2

        cv2.fillPoly(card, [pts], (255, 255, 255))
        warped, quad2, status2 = rectify_plate_crop(card)
        assert status2 == "rectified"
        assert quad2 is not None and len(quad2) == 4
        assert warped.shape[0] > 0 and warped.shape[1] > 0

    # Two-line plate strip aspect check
    assert is_likely_two_line([0.0, 0.0, 80.0, 60.0]) is True
    assert is_likely_two_line([0.0, 0.0, 160.0, 40.0]) is False
    two_line_img = np.full((60, 80, 3), 240, dtype=np.uint8)
    strip = build_two_line_strip(two_line_img)
    assert strip.shape[1] > two_line_img.shape[1]


def test_pipeline_anpr_crossing_window_budget_and_eof_flush():
    class _FakePlateDetector:
        def detect(self, vehicle_crop):
            h, w = vehicle_crop.shape[:2]
            return [{"bbox": [w * 0.25, h * 0.5, w * 0.75, h * 0.85], "confidence": 0.91}]

    ocr_texts = iter([("59AB12345", 0.91), ("59AB1234S", 0.84), ("59AB12345", 0.93), ("59AB12345", 0.89), ("59AB12345", 0.92)])
    config = load_config("configs/traffic/gate.example.yaml")
    rec = PlateRecognizer(config, ocr_callable=lambda _img: next(ocr_texts, ("59AB12345", 0.9)))
    reader = PlateReader(config, detector=_FakePlateDetector(), recognizer=rec)
    pipeline = TrafficPipeline(config, camera_id="cam01", use_tracker=False, plate_reader=reader)

    dummy_img = np.full((720, 1280, 3), 180, dtype=np.uint8)
    emitted = []
    # Car crosses gate y=360 between idx=2 (t=0.4s, y=350) and idx=3 (t=0.6s, y=375) -> t_cross=0.48s.
    # Ending stream at idx=4 (t=0.8s < 0.48+0.5=0.98s) must wait for flush().
    for idx in range(5):
        y2 = 300.0 + idx * 25.0  # 300, 325, 350, 375, 400
        pkt = FramePacket(
            camera_id="cam01",
            session_id="s1",
            frame_idx=idx,
            t_source_s=idx * 0.2,
            time_quality="replay_pts",
            image=dummy_img,
            frame_shape=(720, 1280),
        )
        _, _, passes = pipeline.process_packet(
            pkt,
            replay_tracks=[{"track_id": 10, "class_name": "motorbike", "confidence": 0.9, "bbox": [450, y2 - 80, 530, y2]}],
        )
        emitted.extend(passes)

    assert emitted == []  # waiting for post_window_s=0.5s or EOF flush
    flushed = pipeline.flush()
    assert len(flushed) == 1
    gp = flushed[0]
    assert gp.plate_status == "confirmed"
    assert gp.plate_text == "59AB12345"
    assert 1 <= gp.ocr_calls <= 5

    # Continuing past deadline on a fresh track auto-emits without requiring flush()
    pipeline.reset(session_id="s2")
    emitted2 = []
    for idx in range(6):
        y2 = 300.0 + idx * 25.0
        pkt = FramePacket(
            camera_id="cam01",
            session_id="s2",
            frame_idx=idx,
            t_source_s=idx * 0.2,
            time_quality="replay_pts",
            image=dummy_img,
            frame_shape=(720, 1280),
        )
        _, _, passes = pipeline.process_packet(
            pkt,
            replay_tracks=[{"track_id": 11, "class_name": "motorbike", "confidence": 0.9, "bbox": [450, y2 - 80, 530, y2]}],
        )
        emitted2.extend(passes)
    assert len(emitted2) == 1
    assert emitted2[0].plate_status == "confirmed"
    assert 1 <= emitted2[0].ocr_calls <= 5
