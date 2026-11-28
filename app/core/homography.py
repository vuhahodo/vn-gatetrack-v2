from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from app.core.traffic_types import WorldState


def point_in_polygon(x: float, y: float, polygon: list[list[float]] | None) -> bool:
    """Exact ray-casting point-in-polygon check supporting float pixel or meter coordinates."""
    if not polygon or len(polygon) < 3:
        return True
    inside = False
    n = len(polygon)
    j = n - 1
    for i in range(n):
        xi, yi = float(polygon[i][0]), float(polygon[i][1])
        xj, yj = float(polygon[j][0]), float(polygon[j][1])
        # Count boundary inclusion cleanly within small tolerance
        if _point_on_segment(x, y, xi, yi, xj, yj):
            return True
        intersects = ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-12) + xi)
        if intersects:
            inside = not inside
        j = i
    return inside


def _point_on_segment(px: float, py: float, x1: float, y1: float, x2: float, y2: float, tol: float = 1e-6) -> bool:
    cross = (px - x1) * (y2 - y1) - (py - y1) * (x2 - x1)
    if abs(cross) > tol * max(1.0, math.hypot(x2 - x1, y2 - y1)):
        return False
    dot = (px - x1) * (px - x2) + (py - y1) * (py - y2)
    return dot <= tol


class HomographyCalibration:
    """Pixel-to-ground-plane homography with optional undistortion, ROI bounds, and Jacobian covariance."""

    def __init__(
        self,
        src_points: list[list[float]],
        dst_points_meters: list[list[float]],
        *,
        calibration_id: str = "default",
        image_size: list[int] | tuple[int, int] | None = None,
        undistort: dict[str, Any] | None = None,
        valid_polygon_px: list[list[float]] | None = None,
        valid_polygon_m: list[list[float]] | None = None,
        check_src_points: list[list[float]] | None = None,
        check_dst_points_meters: list[list[float]] | None = None,
        pixel_sigma_px: float = 2.5,
        cal_noise_m2: float = 0.04,
        eps_w: float = 1e-6,
    ):
        if len(src_points) < 4 or len(dst_points_meters) < 4:
            raise ValueError("Homography calibration needs at least 4 point correspondences.")
        if len(src_points) != len(dst_points_meters):
            raise ValueError("src_points and dst_points_meters must have equal length.")

        self.calibration_id = str(calibration_id)
        self.image_size = tuple(int(v) for v in image_size) if image_size else None
        self.undistort_cfg = dict(undistort or {})
        self.undistort_enabled = bool(self.undistort_cfg.get("enabled", False))
        self.camera_matrix = (
            np.array(self.undistort_cfg["camera_matrix"], dtype=np.float64)
            if self.undistort_enabled and "camera_matrix" in self.undistort_cfg
            else None
        )
        self.dist_coeffs = (
            np.array(self.undistort_cfg["dist_coeffs"], dtype=np.float64)
            if self.undistort_enabled and "dist_coeffs" in self.undistort_cfg
            else None
        )
        if self.undistort_enabled and (self.camera_matrix is None or self.dist_coeffs is None):
            raise ValueError("Undistortion enabled but camera_matrix/dist_coeffs missing.")

        self.src_points = [[float(p[0]), float(p[1])] for p in src_points]
        self.dst_points_meters = [[float(p[0]), float(p[1])] for p in dst_points_meters]
        self.valid_polygon_px = [[float(p[0]), float(p[1])] for p in valid_polygon_px] if valid_polygon_px else None
        self.valid_polygon_m = [[float(p[0]), float(p[1])] for p in valid_polygon_m] if valid_polygon_m else None
        self.check_src_points = [[float(p[0]), float(p[1])] for p in check_src_points] if check_src_points else []
        self.check_dst_points_meters = (
            [[float(p[0]), float(p[1])] for p in check_dst_points_meters] if check_dst_points_meters else []
        )
        self.pixel_sigma_px = float(pixel_sigma_px)
        self.cal_noise_m2 = float(cal_noise_m2)
        self.eps_w = float(eps_w)

        raw_src = np.array(self.src_points, dtype=np.float64)
        fit_src = self._maybe_undistort_array(raw_src)
        dst = np.array(self.dst_points_meters, dtype=np.float64)
        H, _ = cv2.findHomography(fit_src.astype(np.float32), dst.astype(np.float32), method=0)
        if H is None or not np.all(np.isfinite(H)):
            raise ValueError("cv2.findHomography failed — check that src/dst points are not collinear.")
        self.H = H.astype(np.float64)
        self.H_inv: np.ndarray | None = None
        try:
            self.H_inv = np.linalg.inv(self.H)
        except np.linalg.LinAlgError:
            self.H_inv = None

    def _maybe_undistort_array(self, pts: np.ndarray) -> np.ndarray:
        if not self.undistort_enabled:
            return pts
        assert self.camera_matrix is not None and self.dist_coeffs is not None
        reshaped = pts.reshape(-1, 1, 2).astype(np.float64)
        undistorted = cv2.undistortPoints(reshaped, self.camera_matrix, self.dist_coeffs, P=self.camera_matrix)
        return undistorted.reshape(-1, 2)

    def _maybe_undistort_point(self, x: float, y: float) -> tuple[float, float]:
        if not self.undistort_enabled:
            return float(x), float(y)
        res = self._maybe_undistort_array(np.array([[x, y]], dtype=np.float64))
        return float(res[0, 0]), float(res[0, 1])

    def _raw_project(self, ux: float, uy: float) -> tuple[float, float, float] | None:
        vec = np.array([ux, uy, 1.0], dtype=np.float64)
        q = self.H @ vec
        qw = float(q[2])
        if abs(qw) < self.eps_w or not math.isfinite(qw):
            return None
        wx = float(q[0] / qw)
        wy = float(q[1] / qw)
        if not (math.isfinite(wx) and math.isfinite(wy)):
            return None
        return wx, wy, qw

    def project_with_covariance(
        self, x_px: float, y_px: float
    ) -> tuple[tuple[float, float] | None, np.ndarray | None, str | None]:
        """Project pixel point -> (world_xy_m, 2x2 covariance_m2, reject_reason)."""
        if self.image_size is not None:
            w, h = self.image_size
            if x_px < 0 or x_px > w or y_px < 0 or y_px > h:
                return None, None, "outside_image_bounds"
        if self.valid_polygon_px is not None and not point_in_polygon(x_px, y_px, self.valid_polygon_px):
            return None, None, "outside_calibrated_roi"

        ux, uy = self._maybe_undistort_point(x_px, y_px)
        proj = self._raw_project(ux, uy)
        if proj is None:
            return None, None, "homography_degenerate"
        wx, wy, qw = proj

        if self.valid_polygon_m is not None and not point_in_polygon(wx, wy, self.valid_polygon_m):
            return None, None, "outside_calibrated_roi"

        # Analytical Jacobian J_H of (qx/qw, qy/qw) wrt (ux, uy)
        J = np.array(
            [
                [(self.H[0, 0] - wx * self.H[2, 0]) / qw, (self.H[0, 1] - wx * self.H[2, 1]) / qw],
                [(self.H[1, 0] - wy * self.H[2, 0]) / qw, (self.H[1, 1] - wy * self.H[2, 1]) / qw],
            ],
            dtype=np.float64,
        )
        sigma_px = (self.pixel_sigma_px ** 2) * np.eye(2, dtype=np.float64)
        R_cal = self.cal_noise_m2 * np.eye(2, dtype=np.float64)
        R = J @ sigma_px @ J.T + R_cal
        return (wx, wy), R, None

    def project_point(self, x_px: float, y_px: float) -> tuple[tuple[float, float] | None, str | None]:
        world_xy, _R, reason = self.project_with_covariance(x_px, y_px)
        return world_xy, reason

    def pixel_to_world(self, x: float, y: float) -> tuple[float, float]:
        """Legacy helper returning (X, Y) in meters; raises ValueError if outside/degenerate."""
        ux, uy = self._maybe_undistort_point(x, y)
        proj = self._raw_project(ux, uy)
        if proj is None:
            raise ValueError("Homography projection degenerate (|q_w| < eps).")
        return proj[0], proj[1]

    def evaluate_check_points(self) -> dict[str, Any]:
        """Compute independent check-point residuals in meters."""
        if not self.check_src_points or len(self.check_src_points) != len(self.check_dst_points_meters):
            return {"count": 0, "rmse_m": None, "max_error_m": None, "errors_m": []}
        errors: list[float] = []
        for src, dst in zip(self.check_src_points, self.check_dst_points_meters):
            wx, wy = self.pixel_to_world(src[0], src[1])
            err = float(math.hypot(wx - dst[0], wy - dst[1]))
            errors.append(err)
        rmse = float(math.sqrt(sum(e * e for e in errors) / len(errors)))
        return {
            "count": len(errors),
            "rmse_m": rmse,
            "max_error_m": float(max(errors)),
            "errors_m": errors,
        }

    @classmethod
    def from_config(cls, camera_homography_cfg: dict[str, Any]) -> "HomographyCalibration":
        return cls(
            src_points=camera_homography_cfg["src_points"],
            dst_points_meters=camera_homography_cfg["dst_points_meters"],
            calibration_id=camera_homography_cfg.get("calibration_id", "default"),
            image_size=camera_homography_cfg.get("image_size"),
            undistort=camera_homography_cfg.get("undistort"),
            valid_polygon_px=camera_homography_cfg.get("valid_polygon_px"),
            valid_polygon_m=camera_homography_cfg.get("valid_polygon_m"),
            check_src_points=camera_homography_cfg.get("check_src_points"),
            check_dst_points_meters=camera_homography_cfg.get("check_dst_points_meters"),
            pixel_sigma_px=float(camera_homography_cfg.get("pixel_sigma_px", 2.5)),
            cal_noise_m2=float(camera_homography_cfg.get("cal_noise_m2", 0.04)),
            eps_w=float(camera_homography_cfg.get("eps_w", 1e-6)),
        )


@dataclass
class _KalmanTrackFilter:
    state: np.ndarray  # [X, Y, Vx, Vy]
    cov: np.ndarray  # 4x4
    t_first_s: float
    t_last_s: float
    valid_obs_count: int = 1
    consecutive_rejects: int = 0


class SpeedEstimator:
    """Causal constant-velocity Kalman estimator in ground-plane meters using source timestamps."""

    def __init__(
        self,
        calibration: HomographyCalibration | None,
        *,
        sigma_accel_mps2: float = 3.0,
        init_vel_std_mps: float = 20.0,
        min_valid_obs: int = 5,
        min_duration_s: float = 0.5,
        max_gap_s: float = 1.0,
        mahalanobis_gate: float = 13.8155,
        max_consecutive_rejects: int = 5,
    ):
        self.calibration = calibration
        self.sigma_accel_mps2 = float(sigma_accel_mps2)
        self.init_vel_std_mps = float(init_vel_std_mps)
        self.min_valid_obs = int(min_valid_obs)
        self.min_duration_s = float(min_duration_s)
        self.max_gap_s = float(max_gap_s)
        self.mahalanobis_gate = float(mahalanobis_gate)
        self.max_consecutive_rejects = int(max_consecutive_rejects)
        self._filters: dict[str | int, _KalmanTrackFilter] = {}

    def _init_filter(self, key: str | int, world_xy: tuple[float, float], R: np.ndarray, t_s: float) -> _KalmanTrackFilter:
        state = np.array([world_xy[0], world_xy[1], 0.0, 0.0], dtype=np.float64)
        v_var = self.init_vel_std_mps ** 2
        cov = np.diag([max(R[0, 0], 1e-4), max(R[1, 1], 1e-4), v_var, v_var]).astype(np.float64)
        filt = _KalmanTrackFilter(state=state, cov=cov, t_first_s=t_s, t_last_s=t_s, valid_obs_count=1)
        self._filters[key] = filt
        return filt

    def update_state(
        self,
        track_key: str | int,
        footpoint_px: tuple[float, float],
        t_source_s: float,
        *,
        time_quality: str = "pts",
        geometry_reliable: bool = True,
        discontinuity: bool = False,
    ) -> WorldState:
        if discontinuity:
            self._filters.pop(track_key, None)

        if self.calibration is None:
            return WorldState(
                track_generation=str(track_key),
                t_source_s=t_source_s,
                footpoint_px=footpoint_px,
                speed_status="uncalibrated",
            )

        if time_quality == "unreliable_vfr":
            return WorldState(
                track_generation=str(track_key),
                t_source_s=t_source_s,
                footpoint_px=footpoint_px,
                speed_status="unreliable_time",
                reject_reason="unreliable_vfr",
            )

        world_xy, R, proj_reason = self.calibration.project_with_covariance(footpoint_px[0], footpoint_px[1])
        if world_xy is None or R is None:
            return WorldState(
                track_generation=str(track_key),
                t_source_s=t_source_s,
                footpoint_px=footpoint_px,
                speed_status=proj_reason or "outside_calibrated_roi",
                reject_reason=proj_reason,
            )

        if not geometry_reliable:
            filt = self._filters.get(track_key)
            return WorldState(
                track_generation=str(track_key),
                t_source_s=t_source_s,
                footpoint_px=footpoint_px,
                world_xy_m=world_xy,
                speed_status="unreliable_footpoint",
                reject_reason="unreliable_footpoint",
                valid_obs_count=filt.valid_obs_count if filt else 0,
                span_s=(t_source_s - filt.t_first_s) if filt else 0.0,
            )

        filt = self._filters.get(track_key)
        if filt is None:
            filt = self._init_filter(track_key, world_xy, R, t_source_s)
            return WorldState(
                track_generation=str(track_key),
                t_source_s=t_source_s,
                footpoint_px=footpoint_px,
                world_xy_m=(float(filt.state[0]), float(filt.state[1])),
                velocity_xy_mps=(0.0, 0.0),
                speed_kmh=None,
                speed_status="warming_up",
                valid_obs_count=1,
                span_s=0.0,
            )

        dt = float(t_source_s) - filt.t_last_s
        if dt <= 0.0 or dt > self.max_gap_s:
            filt = self._init_filter(track_key, world_xy, R, t_source_s)
            return WorldState(
                track_generation=str(track_key),
                t_source_s=t_source_s,
                footpoint_px=footpoint_px,
                world_xy_m=(float(filt.state[0]), float(filt.state[1])),
                velocity_xy_mps=(0.0, 0.0),
                speed_kmh=None,
                speed_status="reset_gap" if dt > self.max_gap_s else "warming_up",
                reject_reason="reset_gap" if dt > self.max_gap_s else "non_positive_dt",
                valid_obs_count=1,
                span_s=0.0,
            )

        # Constant-velocity prediction
        F = np.array(
            [
                [1.0, 0.0, dt, 0.0],
                [0.0, 1.0, 0.0, dt],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        G = np.array(
            [
                [0.5 * dt * dt, 0.0],
                [0.0, 0.5 * dt * dt],
                [dt, 0.0],
                [0.0, dt],
            ],
            dtype=np.float64,
        )
        Q = (self.sigma_accel_mps2 ** 2) * (G @ G.T)
        C = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)

        s_pred = F @ filt.state
        P_pred = F @ filt.cov @ F.T + Q

        z = np.array([world_xy[0], world_xy[1]], dtype=np.float64)
        y_innov = z - (C @ s_pred)
        S = C @ P_pred @ C.T + R
        try:
            S_inv = np.linalg.inv(S)
            d2 = float(y_innov.T @ S_inv @ y_innov)
        except np.linalg.LinAlgError:
            d2 = float("inf")

        if d2 > self.mahalanobis_gate or not math.isfinite(d2):
            filt.consecutive_rejects += 1
            if filt.consecutive_rejects >= self.max_consecutive_rejects:
                self._init_filter(track_key, world_xy, R, t_source_s)
            return WorldState(
                track_generation=str(track_key),
                t_source_s=t_source_s,
                footpoint_px=footpoint_px,
                world_xy_m=world_xy,
                speed_kmh=None,
                speed_status="outlier_rejected",
                reject_reason="mahalanobis_outlier",
                mahalanobis_d2=d2,
                valid_obs_count=filt.valid_obs_count,
                span_s=filt.t_last_s - filt.t_first_s,
            )

        filt.consecutive_rejects = 0
        K = P_pred @ C.T @ S_inv
        filt.state = s_pred + K @ y_innov
        I4 = np.eye(4, dtype=np.float64)
        filt.cov = (I4 - K @ C) @ P_pred
        filt.t_last_s = float(t_source_s)
        filt.valid_obs_count += 1

        span_s = filt.t_last_s - filt.t_first_s
        vx, vy = float(filt.state[2]), float(filt.state[3])
        if filt.valid_obs_count < self.min_valid_obs or span_s < self.min_duration_s:
            return WorldState(
                track_generation=str(track_key),
                t_source_s=t_source_s,
                footpoint_px=footpoint_px,
                world_xy_m=(float(filt.state[0]), float(filt.state[1])),
                velocity_xy_mps=(vx, vy),
                speed_kmh=None,
                speed_status="warming_up",
                mahalanobis_d2=d2,
                valid_obs_count=filt.valid_obs_count,
                span_s=span_s,
            )

        speed_kmh = float(3.6 * math.hypot(vx, vy))
        return WorldState(
            track_generation=str(track_key),
            t_source_s=t_source_s,
            footpoint_px=footpoint_px,
            world_xy_m=(float(filt.state[0]), float(filt.state[1])),
            velocity_xy_mps=(vx, vy),
            speed_kmh=speed_kmh,
            speed_status="ok",
            mahalanobis_d2=d2,
            valid_obs_count=filt.valid_obs_count,
            span_s=span_s,
        )

    def update(self, track_id: str | int, pixel_x: float, pixel_y: float, now: float) -> float | None:
        """Explicit-timestamp convenience wrapper returning speed_kmh or None."""
        ws = self.update_state(track_id, (float(pixel_x), float(pixel_y)), float(now))
        return ws.speed_kmh

    def drop_track(self, track_key: str | int) -> None:
        self._filters.pop(track_key, None)

    def clear(self) -> None:
        self._filters.clear()
