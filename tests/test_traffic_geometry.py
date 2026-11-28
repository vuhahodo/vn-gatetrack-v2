from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from app.core.homography import HomographyCalibration, SpeedEstimator
from app.core.lane_manager import LaneManager
from app.core.traffic_types import TrackObservation
from app.core.traffic_violation_engine import GateLine, TrafficViolationEngine


def _make_metric_calibration(**kwargs) -> HomographyCalibration:
    # 20 px = 1 meter, origin (200, 100) -> (0, 0) m
    return HomographyCalibration(
        src_points=[[200, 100], [1000, 100], [1000, 600], [200, 600], [600, 200], [600, 500]],
        dst_points_meters=[[0.0, 0.0], [40.0, 0.0], [40.0, 25.0], [0.0, 25.0], [20.0, 5.0], [20.0, 20.0]],
        calibration_id="test-cal",
        image_size=[1280, 720],
        valid_polygon_px=[[150, 80], [1100, 80], [1100, 680], [150, 680]],
        **kwargs,
    )


def test_footpoint_used_instead_of_bbox_center():
    cal = _make_metric_calibration()
    estimator = SpeedEstimator(cal)
    engine = TrafficViolationEngine(
        {
            "traffic_violation": {
                "gate_line": {"points": [[200, 360], [1000, 360]], "hysteresis": 12.0, "rearm_distance": 30.0}
            }
        },
        speed_estimator=estimator,
    )
    # Tall bus: bbox center y is well above 360, while bottom footpoint y2 crosses from 340 to 380
    obs1 = TrackObservation.from_detection(
        track_id=1,
        track_generation="1:1",
        class_id=3,
        class_name="bus",
        confidence=0.95,
        bbox_xyxy_px=[450, 100, 550, 340],  # center y=220, footpoint y=340
        frame_shape=(720, 1280),
    )
    obs2 = TrackObservation.from_detection(
        track_id=1,
        track_generation="1:1",
        class_id=3,
        class_name="bus",
        confidence=0.95,
        bbox_xyxy_px=[450, 140, 550, 380],  # center y=260 (<360!), footpoint y=380 (>360!)
        frame_shape=(720, 1280),
    )
    ev1, _ = engine.analyze_frame([obs1], t_source_s=0.0, frame_idx=0)
    ev2, _ = engine.analyze_frame([obs2], t_source_s=0.2, frame_idx=1)
    assert ev1 == []
    assert len(ev2) == 1
    assert math.isclose(ev2[0]["crossing_t_s"], 0.1, abs_tol=1e-6)


def test_kalman_speed_10mps_and_warmup_and_outlier_gate():
    cal = _make_metric_calibration()
    est = SpeedEstimator(cal, min_valid_obs=5, min_duration_s=0.5, max_gap_s=1.0)
    # Constant 10 m/s = 200 px/s -> 36 km/h
    last_ws = None
    for i in range(10):
        t = i * 0.1
        y_px = 160.0 + 200.0 * t
        last_ws = est.update_state("1:1", (500.0, y_px), t)
        if i < 5:
            assert last_ws.speed_kmh is None
            assert last_ws.speed_status == "warming_up"
    assert last_ws is not None
    assert last_ws.speed_status == "ok"
    assert last_ws.speed_kmh is not None
    assert 35.0 <= last_ws.speed_kmh <= 37.0

    # Sudden 13 m jump inside ROI in 0.1 s must be rejected by Mahalanobis gate
    bad_ws = est.update_state("1:1", (500.0, 620.0), 1.0)
    assert bad_ws.speed_kmh is None
    assert bad_ws.speed_status == "outlier_rejected"
    assert bad_ws.reject_reason == "mahalanobis_outlier"


def test_edge_clipped_footpoint_and_unreliable_time_and_gap_reset():
    cal = _make_metric_calibration()
    est = SpeedEstimator(cal, min_valid_obs=5, min_duration_s=0.5, max_gap_s=1.0)
    for i in range(6):
        est.update_state("2:1", (500.0, 160.0 + 20.0 * i), i * 0.1)

    clipped = est.update_state("2:1", (500.0, 718.0), 0.6, geometry_reliable=False)
    assert clipped.speed_kmh is None
    assert clipped.speed_status in ("unreliable_footpoint", "outside_calibrated_roi")

    unrel = est.update_state("2:1", (500.0, 280.0), 0.7, time_quality="unreliable_vfr")
    assert unrel.speed_kmh is None
    assert unrel.speed_status == "unreliable_time"

    # Gap > 1.0 s must reset filter, never connect pre/post gap points
    gap_ws = est.update_state("2:1", (500.0, 500.0), 3.0)
    assert gap_ws.speed_kmh is None
    assert gap_ws.speed_status == "reset_gap"


def test_homography_roi_undistort_jacobian_and_degenerate():
    # Perspective homography where top of image is farther (larger m/px Jacobian) than bottom
    src = [[300, 200], [900, 200], [1100, 650], [100, 650]]
    dst = [[0.0, 40.0], [10.0, 40.0], [10.0, 0.0], [0.0, 0.0]]
    cal = HomographyCalibration(src, dst, image_size=[1280, 720])
    _, R_far, reason_far = cal.project_with_covariance(600, 210)
    _, R_near, reason_near = cal.project_with_covariance(600, 640)
    assert reason_far is None and reason_near is None
    assert R_far is not None and R_near is not None
    assert np.trace(R_far) > np.trace(R_near)

    # Undistortion consistency: distort points with radial k1, calibrate & project back
    K = np.array([[800.0, 0.0, 640.0], [0.0, 800.0, 360.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = np.array([-0.25, 0.05, 0.0, 0.0, 0.0], dtype=np.float64)
    undist_pts = np.array([[440.0, 260.0], [840.0, 260.0], [840.0, 460.0], [440.0, 460.0]], dtype=np.float64)
    world_pts = [[0.0, 0.0], [10.0, 0.0], [10.0, 5.0], [0.0, 5.0]]

    # Project undistorted -> distorted pixel coords manually
    norm = np.column_stack([(undist_pts[:, 0] - 640.0) / 800.0, (undist_pts[:, 1] - 360.0) / 800.0, np.ones(4)])
    dist_px, _ = cv2.projectPoints(norm, np.zeros(3), np.zeros(3), K, dist)
    dist_px = dist_px.reshape(-1, 2)

    cal_u = HomographyCalibration(
        src_points=dist_px.tolist(),
        dst_points_meters=world_pts,
        undistort={"enabled": True, "camera_matrix": K.tolist(), "dist_coeffs": dist.tolist()},
    )
    mid_norm = np.array([[(640.0 - 640.0) / 800.0, (360.0 - 360.0) / 800.0, 1.0]])
    mid_dist, _ = cv2.projectPoints(mid_norm, np.zeros(3), np.zeros(3), K, dist)
    wx, wy = cal_u.pixel_to_world(float(mid_dist[0, 0, 0]), float(mid_dist[0, 0, 1]))
    assert abs(wx - 5.0) < 0.05 and abs(wy - 2.5) < 0.05

    # Degenerate horizon guard: craft matrix with row2=[0, 0, 0]
    cal.H[2, :] = 0.0
    pt, _R, reason = cal.project_with_covariance(600, 400)
    assert pt is None and reason == "homography_degenerate"


def test_finite_gateline_hysteresis_and_signal_unknown():
    line = GateLine((200, 360), (1000, 360), hysteresis=12.0, rearm_distance=30.0)
    # Outside finite segment (x=1150 -> u > 1)
    assert line.interpolate_crossing((1150, 340), 0.0, (1150, 380), 0.2) is None

    engine = TrafficViolationEngine(
        {
            "traffic_violation": {
                "signal_known": False,
                "red_light_active": None,
                "gate_line": {"points": [[200, 360], [1000, 360]], "hysteresis": 12.0, "rearm_distance": 30.0},
            }
        }
    )
    obs = TrackObservation.from_detection(
        track_id=5, track_generation="5:1", class_id=0, class_name="car", confidence=0.9, bbox_xyxy_px=[400, 300, 480, 340]
    )
    engine.analyze_frame([obs], t_source_s=0.0, frame_idx=0)
    obs_cross = TrackObservation.from_detection(
        track_id=5, track_generation="5:1", class_id=0, class_name="car", confidence=0.9, bbox_xyxy_px=[400, 340, 480, 380]
    )
    events, _ = engine.analyze_frame([obs_cross], t_source_s=0.2, frame_idx=1, signal_state=None)
    assert len(events) == 1
    assert events[0]["violation_type"] == "gate_pass"  # never red_light when signal unknown!
    assert events[0]["signal_status"] == "unknown"

    # Stationary jitter inside hysteresis band [-12, +12] around y=360 must produce 0 crossings
    jitter_engine = TrafficViolationEngine(
        {"traffic_violation": {"gate_line": {"points": [[200, 360], [1000, 360]], "hysteresis": 12.0, "rearm_distance": 30.0}}}
    )
    for idx, y2 in enumerate((340, 355, 365, 353, 367, 356, 364)):
        o = TrackObservation.from_detection(
            track_id=9, track_generation="9:1", class_id=0, class_name="car", confidence=0.9, bbox_xyxy_px=[400, 260, 480, y2]
        )
        evs, _ = jitter_engine.analyze_frame([o], t_source_s=idx * 0.1, frame_idx=idx)
        assert evs == []


def test_world_space_lane_polygon_float_coordinates():
    lm = LaneManager(
        [
            {
                "name": "moto_world_lane",
                "coord_space": "world_m",
                "polygon": [[0.2, 0.2], [3.6, 0.2], [3.6, 20.5], [0.2, 20.5]],
                "allowed_classes": ["motorbike"],
            }
        ]
    )
    # Float meter coords inside [0.2, 3.6] would fail int32 truncation if broken
    viols = lm.find_violations(class_name="car", world_xy_m=(0.5, 5.5))
    assert len(viols) == 1 and viols[0]["wrong_class"] is True
    assert lm.find_violations(class_name="motorbike", world_xy_m=(0.5, 5.5)) == []
