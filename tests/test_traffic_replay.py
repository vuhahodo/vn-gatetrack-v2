from __future__ import annotations

import json
import math
from pathlib import Path

from app.core.config_loader import load_config
from app.core.frame_source import ReplayFrameSource
from app.core.traffic_pipeline import TrafficPipeline
from scripts.run_traffic_demo import run_pipeline_cli


FIXTURE_REPLAY = Path("tests/fixtures/traffic/gate_replay.jsonl")
FIXTURE_CONFIG = Path("configs/traffic/gate.example.yaml")


def _run_replay(delay_s: float):
    config = load_config(FIXTURE_CONFIG)
    pipeline = TrafficPipeline(config, camera_id="cam01", use_tracker=False)
    source = ReplayFrameSource.from_jsonl(FIXTURE_REPLAY, default_camera_id="cam01", per_frame_delay_s=delay_s)
    emitted = []
    world_trace = []
    for pkt, tracks in source:
        obs, world_states, passes = pipeline.process_packet(pkt, replay_tracks=tracks)
        emitted.extend(passes)
        world_trace.append((pkt.frame_idx, pkt.session_id, pkt.discontinuity, world_states))
    return emitted, world_trace


def test_replay_sleep_invariance():
    """Inserting wall-clock sleep between frames must produce identical crossings and speeds."""
    passes_fast, trace_fast = _run_replay(0.0)
    passes_slow, trace_slow = _run_replay(0.025)

    assert len(passes_fast) == len(passes_slow) == 2
    for p1, p2 in zip(passes_fast, passes_slow):
        assert p1.track_id == p2.track_id
        assert p1.track_generation == p2.track_generation
        assert p1.direction == p2.direction
        assert p1.speed_status == p2.speed_status
        assert math.isclose(p1.crossing_t_s, p2.crossing_t_s, abs_tol=1e-6)
        if p1.speed_kmh is not None or p2.speed_kmh is not None:
            assert p1.speed_kmh is not None and p2.speed_kmh is not None
            assert math.isclose(p1.speed_kmh, p2.speed_kmh, abs_tol=1e-6)

    assert len(trace_fast) == len(trace_slow)


def test_replay_fixture_behaviors_and_discontinuity():
    passes, trace = _run_replay(0.0)

    # Track 1 (10 m/s = 36 km/h) emits exactly one crossing at t=0.500s
    t1_passes = [p for p in passes if p.track_id == 1]
    assert len(t1_passes) == 1
    assert t1_passes[0].direction == "in"
    assert math.isclose(t1_passes[0].crossing_t_s, 0.5, abs_tol=1e-3)
    assert t1_passes[0].speed_status == "ok"
    assert t1_passes[0].speed_kmh is not None
    assert 35.0 <= t1_passes[0].speed_kmh <= 37.0

    # Track 2 (jittering around y=360 within rearm) produces at most one pass (no duplicate passes)
    t2_passes = [p for p in passes if p.track_id == 2]
    assert len(t2_passes) == 1

    # Track 3 (crossing outside finite segment x=1150) produces zero passes
    assert [p for p in passes if p.track_id == 3] == []

    # Track 4 (outside calibrated ROI) gets speed=None and speed_status=outside_calibrated_roi
    frame0_ws = trace[0][3]
    ws4 = next(v for k, v in frame0_ws.items() if k.startswith("4:"))
    assert ws4.speed_kmh is None
    assert ws4.speed_status == "outside_calibrated_roi"

    # Frame 11 has gap 1.0s -> 3.0s (dt=2.0s > max_gap_s=1.0s) -> discontinuity resets generation and speed
    f11_idx, f11_sess, f11_disc, f11_ws = trace[11]
    assert f11_idx == 11
    assert f11_disc is True
    assert f11_sess != trace[0][1]
    ws1_post = next(iter(f11_ws.values()))
    assert ws1_post.speed_kmh is None
    assert ws1_post.track_generation != "1:1"


def test_cli_replay_outputs_jsonl(tmp_path):
    out_jsonl = tmp_path / "events.jsonl"
    config = load_config(FIXTURE_CONFIG)
    passes = run_pipeline_cli(
        config=config,
        camera_id="cam01",
        camera_name="Fixture Cam",
        replay=str(FIXTURE_REPLAY),
        events_out=str(out_jsonl),
    )
    assert len(passes) == 2
    lines = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 2
    assert lines[0]["model_id"] == "replay-cached-tracks"
    assert lines[0]["calibration_id"] == "fixture-cam01-v1"


def test_real_yolo11n_vehicle_adapter_on_street_image():
    import cv2
    import pytest
    from app.core.traffic_types import FramePacket

    model_path = Path("models/yolo11n.pt")
    sample_img = Path(
        "kaggle_cv_output/run5_error/vehicle_train_work/merged_vehicle_dataset/test/images/ds0_BDD100k_5Class_yolov5_018e59c919.jpg"
    )
    if not model_path.exists() or not sample_img.exists():
        pytest.skip("yolo11n.pt or BDD sample image not available")

    img = cv2.imread(str(sample_img))
    assert img is not None
    config = load_config(FIXTURE_CONFIG)
    pipeline = TrafficPipeline(config, camera_id="cam01", vehicle_model_path=model_path, use_tracker=True)
    pkt = FramePacket(
        camera_id="cam01",
        session_id="street01",
        frame_idx=0,
        t_source_s=0.0,
        time_quality="pts",
        image=img,
        frame_shape=(img.shape[0], img.shape[1]),
    )
    obs, world_states, passes = pipeline.process_packet(pkt)
    assert len(obs) >= 1
    assert all(o.class_name in {"motorbike", "car", "truck", "bus"} for o in obs)
    assert all(o.track_generation.endswith(":1") for o in obs)
    assert set(world_states.keys()) == {o.track_generation for o in obs}
    assert passes == []  # single frame cannot cross gate line

