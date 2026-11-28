from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any

from app.core.traffic_types import TrackObservation, WorldState, compute_footpoint_px


@dataclass
class GateLine:
    """Directed finite line segment for gate crossing / stop-line detection."""

    p1: tuple[float, float]
    p2: tuple[float, float]
    coord_space: str = "pixel"  # "pixel" | "world_m"
    hysteresis: float = 12.0  # px if pixel, m if world_m
    rearm_distance: float = 30.0
    positive_direction: str = "in"
    negative_direction: str = "out"

    def __post_init__(self) -> None:
        self._dx = float(self.p2[0] - self.p1[0])
        self._dy = float(self.p2[1] - self.p1[1])
        self._length = math.hypot(self._dx, self._dy)
        if self._length <= 1e-9:
            raise ValueError("GateLine endpoints must be distinct.")
        self._ux = self._dx / self._length
        self._uy = self._dy / self._length
        # Unit normal vector: positive when (P - p1) is on left side of p1->p2
        self._nx = -self._uy
        self._ny = self._ux

    def signed_distance(self, pt: tuple[float, float]) -> float:
        vx = float(pt[0]) - float(self.p1[0])
        vy = float(pt[1]) - float(self.p1[1])
        return vx * self._nx + vy * self._ny

    def segment_param(self, pt: tuple[float, float]) -> float:
        vx = float(pt[0]) - float(self.p1[0])
        vy = float(pt[1]) - float(self.p1[1])
        return (vx * self._ux + vy * self._uy) / self._length

    def interpolate_crossing(
        self,
        pt_prev: tuple[float, float],
        t_prev: float,
        pt_curr: tuple[float, float],
        t_curr: float,
    ) -> tuple[float, float, tuple[float, float]] | None:
        d_prev = self.signed_distance(pt_prev)
        d_curr = self.signed_distance(pt_curr)
        denom = abs(d_prev) + abs(d_curr)
        if denom <= 1e-12:
            return None
        alpha = abs(d_prev) / denom
        cx = float(pt_prev[0]) + alpha * (float(pt_curr[0]) - float(pt_prev[0]))
        cy = float(pt_prev[1]) + alpha * (float(pt_curr[1]) - float(pt_prev[1]))
        u = self.segment_param((cx, cy))
        if not (0.0 <= u <= 1.0):
            return None
        t_cross = float(t_prev) + alpha * (float(t_curr) - float(t_prev))
        return t_cross, u, (cx, cy)


@dataclass
class TrackState:
    history_len: int = 30
    px_history: deque[tuple[float, float, float]] = field(init=False)  # (t_s, x, y)
    world_history: deque[tuple[float, float, float]] = field(init=False)  # (t_s, x, y)
    committed_side: int | None = None  # -1 or +1 once outside hysteresis band
    rearmed: bool = True
    last_gate_sample: tuple[tuple[float, float], float, float] | None = None  # (pt, t_s, signed_d)
    last_zero_bracket: tuple[tuple[float, float], float, tuple[float, float], float] | None = None
    lane_dwell_start_s: dict[str, float] = field(default_factory=dict)
    already_alerted: set[str] = field(default_factory=set)

    def __post_init__(self) -> None:
        self.px_history = deque(maxlen=self.history_len)
        self.world_history = deque(maxlen=self.history_len)

    def update_points(
        self,
        t_source_s: float,
        footpoint_px: tuple[float, float],
        world_xy_m: tuple[float, float] | None,
    ) -> None:
        self.px_history.append((t_source_s, footpoint_px[0], footpoint_px[1]))
        if world_xy_m is not None:
            self.world_history.append((t_source_s, world_xy_m[0], world_xy_m[1]))

    def recent_px(self, n: int) -> list[tuple[float, float]]:
        return [(x, y) for _t, x, y in list(self.px_history)[-n:]]

    def recent_world(self, n: int) -> list[tuple[float, float]]:
        return [(x, y) for _t, x, y in list(self.world_history)[-n:]]


class TrafficViolationEngine:
    """Per-track_generation gate crossing & traffic violation logic on footpoint + source timestamps."""

    def __init__(self, config: dict[str, Any], lane_manager=None, speed_estimator=None):
        self.config = config
        self.lane_manager = lane_manager
        self.speed_estimator = speed_estimator
        self.track_states: dict[str | int, TrackState] = {}

        traffic_cfg = config.get("traffic_violation", {})
        self.speed_limit_kmh = float(traffic_cfg.get("speed_limit_kmh", 60.0))
        self.history_len = int(traffic_cfg.get("track_history_len", 30))
        self.heading_window = int(traffic_cfg.get("heading_window", 8))
        self.lane_dwell_s = float(traffic_cfg.get("lane_dwell_s", 0.3))
        self.gate_line = self._parse_gate_line(traffic_cfg)

        # Synchronized signal state: None/"unknown" unless explicitly provided per-frame or configured
        self.red_light_active: bool | None = traffic_cfg.get("red_light_active")
        if "signal_known" in traffic_cfg and not traffic_cfg["signal_known"]:
            self.red_light_active = None

    @staticmethod
    def _parse_gate_line(traffic_cfg: dict[str, Any]) -> GateLine | None:
        gate_cfg = traffic_cfg.get("gate_line")
        if isinstance(gate_cfg, dict) and gate_cfg.get("points") and len(gate_cfg["points"]) >= 2:
            pts = gate_cfg["points"]
            coord_space = gate_cfg.get("coord_space", "pixel")
            default_hyst = 0.5 if coord_space == "world_m" else 12.0
            default_rearm = 1.5 if coord_space == "world_m" else 30.0
            return GateLine(
                p1=(float(pts[0][0]), float(pts[0][1])),
                p2=(float(pts[1][0]), float(pts[1][1])),
                coord_space=coord_space,
                hysteresis=float(gate_cfg.get("hysteresis", default_hyst)),
                rearm_distance=float(gate_cfg.get("rearm_distance", default_rearm)),
                positive_direction=str(gate_cfg.get("positive_direction", "in")),
                negative_direction=str(gate_cfg.get("negative_direction", "out")),
            )
        stop_line = traffic_cfg.get("stop_line")
        if stop_line and len(stop_line) >= 2:
            coord_space = traffic_cfg.get("stop_line_coord_space", "pixel")
            default_hyst = 0.5 if coord_space == "world_m" else 12.0
            default_rearm = 1.5 if coord_space == "world_m" else 30.0
            return GateLine(
                p1=(float(stop_line[0][0]), float(stop_line[0][1])),
                p2=(float(stop_line[1][0]), float(stop_line[1][1])),
                coord_space=coord_space,
                hysteresis=float(traffic_cfg.get("line_hysteresis", default_hyst)),
                rearm_distance=float(traffic_cfg.get("line_rearm_distance", default_rearm)),
                positive_direction=str(traffic_cfg.get("positive_direction", "in")),
                negative_direction=str(traffic_cfg.get("negative_direction", "out")),
            )
        return None

    def set_red_light_active(self, active: bool | None) -> None:
        self.red_light_active = active

    def _state_for(self, track_key: str | int) -> TrackState:
        state = self.track_states.get(track_key)
        if state is None:
            state = TrackState(history_len=self.history_len)
            self.track_states[track_key] = state
        return state

    def analyze_frame(
        self,
        observations: list[TrackObservation],
        *,
        t_source_s: float,
        frame_idx: int = 0,
        time_quality: str = "pts",
        discontinuity: bool = False,
        signal_state: str | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, WorldState]]:
        """Analyze one frame of TrackObservations using footpoints and source timestamps."""
        if discontinuity:
            self.reset()

        events: list[dict[str, Any]] = []
        world_states: dict[str, WorldState] = {}

        if signal_state in ("red", "green", "amber"):
            red_known: bool | None = signal_state == "red"
            signal_status = signal_state
        elif self.red_light_active is not None:
            red_known = bool(self.red_light_active)
            signal_status = "red" if red_known else "green"
        else:
            red_known = None
            signal_status = "unknown"

        for obs in observations:
            key = obs.track_generation
            ws = (
                self.speed_estimator.update_state(
                    key,
                    obs.footpoint_px,
                    t_source_s,
                    time_quality=time_quality,
                    geometry_reliable=obs.geometry_reliable,
                    discontinuity=False,
                )
                if self.speed_estimator is not None
                else WorldState(
                    track_generation=key,
                    t_source_s=t_source_s,
                    footpoint_px=obs.footpoint_px,
                    speed_status="uncalibrated",
                )
            )
            world_states[key] = ws

            state = self._state_for(key)
            state.update_points(t_source_s, obs.footpoint_px, ws.world_xy_m)

            crossing_info = self._check_gate_crossing(state, obs.footpoint_px, ws.world_xy_m, t_source_s)
            if crossing_info is not None:
                vtype = "red_light" if red_known is True else "gate_pass"
                if ws.speed_kmh is not None and ws.speed_kmh > self.speed_limit_kmh and vtype == "gate_pass":
                    vtype = "speeding"
                events.append(
                    {
                        "track_id": obs.track_id,
                        "track_generation": key,
                        "class_name": obs.class_name,
                        "bbox": obs.bbox_xyxy_px,
                        "footpoint_px": obs.footpoint_px,
                        "confidence": obs.confidence,
                        "violation_type": vtype,
                        "crossing_t_s": crossing_info["crossing_t_s"],
                        "crossing_frame_idx": frame_idx,
                        "direction": crossing_info["direction"],
                        "segment_u": crossing_info["segment_u"],
                        "speed_kmh": ws.speed_kmh,
                        "speed_status": ws.speed_status,
                        "signal_status": signal_status,
                        "world_xy_m": ws.world_xy_m,
                    }
                )

            if self.lane_manager is not None:
                events.extend(self._check_lane(state, obs, ws, t_source_s, frame_idx, signal_status))

            if ws.speed_kmh is not None and ws.speed_kmh > self.speed_limit_kmh and crossing_info is None:
                if "speeding" not in state.already_alerted:
                    state.already_alerted.add("speeding")
                    events.append(
                        {
                            "track_id": obs.track_id,
                            "track_generation": key,
                            "class_name": obs.class_name,
                            "bbox": obs.bbox_xyxy_px,
                            "footpoint_px": obs.footpoint_px,
                            "confidence": obs.confidence,
                            "violation_type": "speeding",
                            "crossing_t_s": t_source_s,
                            "crossing_frame_idx": frame_idx,
                            "direction": "unknown",
                            "speed_kmh": ws.speed_kmh,
                            "speed_limit_kmh": self.speed_limit_kmh,
                            "speed_status": ws.speed_status,
                            "signal_status": signal_status,
                            "world_xy_m": ws.world_xy_m,
                        }
                    )

        return events, world_states

    def _check_gate_crossing(
        self,
        state: TrackState,
        footpoint_px: tuple[float, float],
        world_xy_m: tuple[float, float] | None,
        t_source_s: float,
    ) -> dict[str, Any] | None:
        if self.gate_line is None:
            return None
        if self.gate_line.coord_space == "world_m":
            if world_xy_m is None:
                return None
            pt = world_xy_m
        else:
            pt = footpoint_px

        d = self.gate_line.signed_distance(pt)
        hyst = self.gate_line.hysteresis
        rearm_d = max(self.gate_line.rearm_distance, hyst)

        # Record exact sign-flip bracket around d=0 for timestamp interpolation
        if state.last_gate_sample is not None:
            prev_pt, prev_t, prev_d = state.last_gate_sample
            if (prev_d <= 0.0 < d) or (prev_d >= 0.0 > d):
                state.last_zero_bracket = (prev_pt, prev_t, pt, t_source_s)
        state.last_gate_sample = (pt, t_source_s, d)

        if abs(d) < hyst:
            return None

        new_side = 1 if d >= hyst else -1
        if state.committed_side is None:
            state.committed_side = new_side
            state.rearmed = True
            return None

        if new_side == state.committed_side:
            if abs(d) >= rearm_d:
                state.rearmed = True
            return None

        # Side flipped past hysteresis band!
        prev_side = state.committed_side
        state.committed_side = new_side
        if not state.rearmed:
            state.rearmed = abs(d) >= rearm_d
            return None

        bracket = state.last_zero_bracket
        if bracket is None:
            return None
        interp = self.gate_line.interpolate_crossing(*bracket)
        if interp is None:
            return None
        crossing_t_s, seg_u, cross_pt = interp
        state.rearmed = abs(d) >= rearm_d
        direction = self.gate_line.positive_direction if prev_side < new_side else self.gate_line.negative_direction
        return {
            "crossing_t_s": crossing_t_s,
            "direction": direction,
            "segment_u": seg_u,
            "crossing_pt": cross_pt,
        }

    def _check_lane(
        self,
        state: TrackState,
        obs: TrackObservation,
        ws: WorldState,
        t_source_s: float,
        frame_idx: int,
        signal_status: str,
    ) -> list[dict[str, Any]]:
        heading_px = self.lane_manager.heading_from_track(state.recent_px(self.heading_window))
        heading_world = self.lane_manager.heading_from_track(state.recent_world(self.heading_window))
        lane_violations = self.lane_manager.find_violations(
            obs.bbox_xyxy_px,
            obs.class_name,
            footpoint_px=obs.footpoint_px,
            world_xy_m=ws.world_xy_m,
            heading_px_deg=heading_px,
            heading_world_deg=heading_world,
        )
        active_lanes = {lv["lane_name"] for lv in lane_violations}
        for stale_lane in list(state.lane_dwell_start_s.keys()):
            if stale_lane not in active_lanes:
                state.lane_dwell_start_s.pop(stale_lane, None)

        events: list[dict[str, Any]] = []
        for lv in lane_violations:
            lname = lv["lane_name"]
            start_t = state.lane_dwell_start_s.setdefault(lname, t_source_s)
            if (t_source_s - start_t) < self.lane_dwell_s:
                continue
            alert_key = f"wrong_lane:{lname}"
            if alert_key in state.already_alerted:
                continue
            state.already_alerted.add(alert_key)
            events.append(
                {
                    "track_id": obs.track_id,
                    "track_generation": obs.track_generation,
                    "class_name": obs.class_name,
                    "bbox": obs.bbox_xyxy_px,
                    "footpoint_px": obs.footpoint_px,
                    "confidence": obs.confidence,
                    "violation_type": "wrong_lane",
                    "lane_name": lname,
                    "wrong_class": lv["wrong_class"],
                    "wrong_direction": lv["wrong_direction"],
                    "crossing_t_s": t_source_s,
                    "crossing_frame_idx": frame_idx,
                    "direction": "unknown",
                    "speed_kmh": ws.speed_kmh,
                    "speed_status": ws.speed_status,
                    "signal_status": signal_status,
                    "world_xy_m": ws.world_xy_m,
                }
            )
        return events

    def analyze(self, tracked_detections: list[dict[str, Any]], *, t_source_s: float = 0.0) -> list[dict[str, Any]]:
        """Legacy dict-list compatibility adapter using footpoint and explicit t_source_s."""
        observations = [
            TrackObservation.from_detection(
                track_id=det["track_id"],
                track_generation=str(det.get("track_generation", f"{det['track_id']}:1")),
                class_id=int(det.get("class_id", 0)),
                class_name=det["class_name"],
                confidence=float(det["confidence"]),
                bbox_xyxy_px=det["bbox"],
            )
            for det in tracked_detections
        ]
        events, _ = self.analyze_frame(observations, t_source_s=t_source_s)
        return events

    def forget_track(self, track_key: str | int) -> None:
        self.track_states.pop(track_key, None)
        if self.speed_estimator is not None:
            self.speed_estimator.drop_track(track_key)

    def reset(self) -> None:
        self.track_states.clear()
        if self.speed_estimator is not None:
            self.speed_estimator.clear()
