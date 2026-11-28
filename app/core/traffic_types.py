from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np


@dataclass
class FramePacket:
    """Single decoded or replayed video frame with monotonic/source timing."""

    camera_id: str
    session_id: str
    frame_idx: int
    t_source_s: float
    time_quality: str  # "pts" | "cfr_fallback" | "arrival_clock" | "replay_pts" | "unreliable_vfr"
    image: np.ndarray | None = None
    frame_shape: tuple[int, int] | None = None  # (height, width)
    discontinuity: bool = False
    discontinuity_reason: str | None = None
    signal_state: str | None = None  # "red" | "green" | "amber" | None (unknown)

    def resolved_shape(self) -> tuple[int, int] | None:
        if self.image is not None:
            return (int(self.image.shape[0]), int(self.image.shape[1]))
        return self.frame_shape


def compute_footpoint_px(bbox_xyxy_px: list[float]) -> tuple[float, float]:
    """Return bottom-center ground contact point ((x1 + x2) / 2, y2) in image pixels."""
    x1, _y1, x2, y2 = bbox_xyxy_px
    return ((float(x1) + float(x2)) / 2.0, float(y2))


def check_footpoint_reliability(
    bbox_xyxy_px: list[float],
    frame_shape: tuple[int, int] | None,
    edge_margin_px: float = 4.0,
) -> tuple[bool, list[str]]:
    """Flag geometric edge conditions where bbox bottom edge is likely clipped."""
    flags: list[str] = []
    if frame_shape is None:
        return True, flags
    img_h, img_w = frame_shape[:2]
    x1, _y1, x2, y2 = bbox_xyxy_px
    if y2 >= img_h - edge_margin_px:
        flags.append("bottom_edge_clipped")
    if x1 <= edge_margin_px or x2 >= img_w - edge_margin_px:
        flags.append("side_edge_clipped")
    return len(flags) == 0, flags


@dataclass
class TrackObservation:
    """Single vehicle detection/track observation in original image pixel coordinates."""

    track_id: int
    track_generation: str
    class_id: int
    class_name: str
    confidence: float
    bbox_xyxy_px: list[float]
    footpoint_px: tuple[float, float]
    geometry_reliable: bool = True
    geometry_flags: list[str] = field(default_factory=list)

    @classmethod
    def from_detection(
        cls,
        *,
        track_id: int,
        track_generation: str,
        class_id: int,
        class_name: str,
        confidence: float,
        bbox_xyxy_px: list[float],
        frame_shape: tuple[int, int] | None = None,
        edge_margin_px: float = 4.0,
        extra_flags: list[str] | None = None,
    ) -> "TrackObservation":
        footpoint = compute_footpoint_px(bbox_xyxy_px)
        reliable, flags = check_footpoint_reliability(
            bbox_xyxy_px, frame_shape, edge_margin_px=edge_margin_px
        )
        if extra_flags:
            flags.extend(extra_flags)
            reliable = False
        return cls(
            track_id=int(track_id),
            track_generation=track_generation,
            class_id=int(class_id),
            class_name=class_name,
            confidence=float(confidence),
            bbox_xyxy_px=[float(v) for v in bbox_xyxy_px],
            footpoint_px=footpoint,
            geometry_reliable=reliable,
            geometry_flags=flags,
        )


@dataclass
class WorldState:
    """Ground-plane projected and Kalman-filtered kinematic state (meters, m/s)."""

    track_generation: str
    t_source_s: float
    footpoint_px: tuple[float, float]
    world_xy_m: tuple[float, float] | None = None
    velocity_xy_mps: tuple[float, float] | None = None
    speed_kmh: float | None = None
    speed_status: str = "uncalibrated"
    reject_reason: str | None = None
    mahalanobis_d2: float | None = None
    valid_obs_count: int = 0
    span_s: float = 0.0


@dataclass
class PlateDecision:
    """Aggregated ANPR result for a single gate pass (or not-run placeholder)."""

    plate_text: str | None = None
    raw_consensus: str | None = None
    plate_status: str = "not_run"
    plate_confidence: float | None = None
    decision_margin: float | None = None
    ocr_calls: int = 0
    evidence_frame_ids: list[int] = field(default_factory=list)
    raw_observations: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class GatePass:
    """Canonical per-pass record emitted by TrafficPipeline for CLI, eval, and UI."""

    pass_id: str
    camera_id: str
    session_id: str
    track_id: int
    track_generation: str
    class_name: str
    crossing_t_s: float
    crossing_frame_idx: int
    direction: str
    violation_type: str
    speed_kmh: float | None
    speed_status: str
    plate_text: str | None
    plate_status: str
    plate_confidence: float | None
    ocr_calls: int
    evidence_frame_ids: list[int]
    model_id: str
    calibration_id: str | None
    bbox_xyxy_px: list[float]
    confidence: float
    signal_status: str = "unknown"
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
