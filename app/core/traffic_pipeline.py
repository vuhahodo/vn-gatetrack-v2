from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.core.anpr import PlateReader
from app.core.homography import HomographyCalibration, SpeedEstimator
from app.core.lane_manager import LaneManager
from app.core.tracker import TrackGenerationRegistry, Tracker, normalize_vehicle_class
from app.core.traffic_types import FramePacket, GatePass, PlateDecision, TrackObservation, WorldState
from app.core.traffic_violation_engine import TrafficViolationEngine


@dataclass
class _PendingPass:
    base_pass: GatePass
    deadline_t_s: float
    had_ambiguous_owner: bool = False


class TrafficPipeline:
    """Single shared traffic + ANPR pipeline used by CLI, evaluation, and GUI."""

    def __init__(
        self,
        config: dict[str, Any],
        *,
        camera_id: str | None = None,
        vehicle_model_path: str | Path | None = None,
        use_tracker: bool = True,
        replay_model_id: str = "replay-cached-tracks",
        plate_reader: PlateReader | None = None,
    ):
        self.config = config
        self.camera_id = camera_id or config.get("camera", {}).get("default_id", "cam01")
        self.use_tracker = use_tracker

        self.calibration = self._load_calibration(config, self.camera_id)
        self.calibration_id = self.calibration.calibration_id if self.calibration is not None else None

        speed_cfg = config.get("speed_estimator", {})
        self.speed_estimator = SpeedEstimator(
            self.calibration,
            sigma_accel_mps2=float(speed_cfg.get("sigma_accel_mps2", 3.0)),
            init_vel_std_mps=float(speed_cfg.get("init_vel_std_mps", 20.0)),
            min_valid_obs=int(speed_cfg.get("min_valid_obs", 5)),
            min_duration_s=float(speed_cfg.get("min_duration_s", 0.5)),
            max_gap_s=float(speed_cfg.get("max_gap_s", 1.0)),
            mahalanobis_gate=float(speed_cfg.get("mahalanobis_gate", 13.8155)),
        )

        lane_defs = config.get("lanes") or []
        self.lane_manager = LaneManager(lane_defs) if lane_defs else None
        self.violation_engine = TrafficViolationEngine(
            config, lane_manager=self.lane_manager, speed_estimator=self.speed_estimator
        )

        tracking_cfg = config.get("tracking", {})
        self.edge_margin_px = float(tracking_cfg.get("edge_margin_px", 4.0))
        self.reacquire_gap_s = float(tracking_cfg.get("reacquire_gap_s", 1.5))

        if use_tracker:
            self.tracker: Tracker | None = Tracker(config, model_path=vehicle_model_path)
            self.model_id = self.tracker.model_id
            self.replay_registry: TrackGenerationRegistry | None = None
        else:
            self.tracker = None
            self.model_id = str(config.get("replay", {}).get("model_id", replay_model_id))
            self.replay_registry = TrackGenerationRegistry(reacquire_gap_s=self.reacquire_gap_s)

        anpr_cfg = config.get("anpr", {})
        self.anpr_enabled = bool(anpr_cfg.get("enabled", False)) or (plate_reader is not None)
        self.post_window_s = float(anpr_cfg.get("post_window_s", 0.5))
        if plate_reader is not None:
            self.plate_reader: PlateReader | None = plate_reader
        elif self.anpr_enabled:
            self.plate_reader = PlateReader(config)
        else:
            self.plate_reader = None

        self._last_seen_gen_t: dict[str, float] = {}
        self._pass_counters: dict[tuple[str, str], int] = {}
        self._pending_passes: list[_PendingPass] = []
        self._ambiguous_tracks_recent: set[str] = set()

    @staticmethod
    def _load_calibration(config: dict[str, Any], camera_id: str) -> HomographyCalibration | None:
        cam_cfg = (config.get("homography") or {}).get("cameras", {}).get(camera_id)
        if not cam_cfg and isinstance(config.get("calibration"), dict):
            cam_cfg = config["calibration"]
        if not cam_cfg or not cam_cfg.get("src_points") or not cam_cfg.get("dst_points_meters"):
            return None
        return HomographyCalibration.from_config(cam_cfg)

    def flush(self) -> list[GatePass]:
        """Finalize and emit all pending ANPR passes (e.g., at EOF or discontinuity)."""
        if not self._pending_passes:
            return []
        finalized: list[GatePass] = []
        for pending in self._pending_passes:
            finalized.append(self._finalize_pending(pending))
        self._pending_passes.clear()
        return finalized

    def reset(self, session_id: str | None = None) -> list[GatePass]:
        flushed = self.flush()
        if self.tracker is not None:
            self.tracker.reset(session_id=session_id)
        if self.replay_registry is not None:
            self.replay_registry.reset_session(session_id=session_id)
        if self.plate_reader is not None:
            self.plate_reader.reset()
        self.violation_engine.reset()
        self._last_seen_gen_t.clear()
        self._ambiguous_tracks_recent.clear()
        return flushed

    def _build_replay_observations(
        self, packet: FramePacket, replay_tracks: list[dict[str, Any]]
    ) -> list[TrackObservation]:
        assert self.replay_registry is not None
        frame_shape = packet.resolved_shape()
        observations: list[TrackObservation] = []
        for idx, tr in enumerate(replay_tracks):
            tid = int(tr["track_id"])
            gen = tr.get("track_generation") or self.replay_registry.resolve(
                tid,
                t_source_s=packet.t_source_s,
                session_id=packet.session_id,
                discontinuity=False,
            )
            raw_cls = str(tr.get("class_name", "car"))
            observations.append(
                TrackObservation.from_detection(
                    track_id=tid,
                    track_generation=str(gen),
                    class_id=int(tr.get("class_id", idx)),
                    class_name=normalize_vehicle_class(raw_cls),
                    confidence=float(tr.get("confidence", 1.0)),
                    bbox_xyxy_px=[float(v) for v in tr["bbox"]],
                    frame_shape=frame_shape,
                    edge_margin_px=self.edge_margin_px,
                    extra_flags=list(tr.get("geometry_flags", [])) if tr.get("geometry_reliable") is False else None,
                )
            )
        return observations

    def _prune_stale_tracks(self, t_source_s: float) -> None:
        pending_gens = {p.base_pass.track_generation for p in self._pending_passes}
        stale = [
            gen
            for gen, last_t in self._last_seen_gen_t.items()
            if (t_source_s - last_t) > self.reacquire_gap_s and gen not in pending_gens
        ]
        for gen in stale:
            self._last_seen_gen_t.pop(gen, None)
            self.violation_engine.forget_track(gen)
            if self.plate_reader is not None:
                self.plate_reader.forget_track(gen)

    def _next_pass_id(self, camera_id: str, session_id: str) -> str:
        key = (camera_id, session_id)
        seq = self._pass_counters.get(key, 0) + 1
        self._pass_counters[key] = seq
        return f"{camera_id}-{session_id}-pass{seq:04d}"

    def _finalize_pending(self, pending: _PendingPass) -> GatePass:
        gp = pending.base_pass
        if self.plate_reader is None:
            return gp
        decision: PlateDecision = self.plate_reader.finalize_pass(
            gp.track_generation,
            gp.crossing_t_s,
            had_ambiguous_owner=pending.had_ambiguous_owner,
        )
        gp.plate_text = decision.plate_text
        gp.plate_status = decision.plate_status
        gp.plate_confidence = decision.plate_confidence
        gp.ocr_calls = decision.ocr_calls
        if decision.evidence_frame_ids:
            gp.evidence_frame_ids = decision.evidence_frame_ids
        gp.extra = {
            **gp.extra,
            "raw_consensus": decision.raw_consensus,
            "decision_margin": decision.decision_margin,
            "raw_observations": decision.raw_observations,
        }
        return gp

    def process_packet(
        self, packet: FramePacket, replay_tracks: list[dict[str, Any]] | None = None
    ) -> tuple[list[TrackObservation], dict[str, WorldState], list[GatePass]]:
        """Process one FramePacket and return (observations, world_states, emitted GatePasses)."""
        emitted_passes: list[GatePass] = []
        if packet.discontinuity:
            emitted_passes.extend(self.reset(session_id=packet.session_id))

        if self.use_tracker:
            assert self.tracker is not None
            observations = self.tracker.track_packet(packet)
        else:
            observations = self._build_replay_observations(packet, replay_tracks or [])

        for obs in observations:
            self._last_seen_gen_t[obs.track_generation] = packet.t_source_s

        if self.plate_reader is not None and packet.image is not None and observations:
            by_track = self.plate_reader.observe_frame(packet, observations)
            if "__ambiguous__" in by_track:
                for obs in observations:
                    self._ambiguous_tracks_recent.add(obs.track_generation)

        raw_events, world_states = self.violation_engine.analyze_frame(
            observations,
            t_source_s=packet.t_source_s,
            frame_idx=packet.frame_idx,
            time_quality=packet.time_quality,
            discontinuity=False,
            signal_state=packet.signal_state,
        )

        for ev in raw_events:
            pass_id = self._next_pass_id(packet.camera_id, packet.session_id)
            extra = {
                k: ev[k]
                for k in ("lane_name", "wrong_class", "wrong_direction", "segment_u", "speed_limit_kmh", "world_xy_m")
                if k in ev
            }
            gp = GatePass(
                pass_id=pass_id,
                camera_id=packet.camera_id,
                session_id=packet.session_id,
                track_id=int(ev["track_id"]),
                track_generation=str(ev["track_generation"]),
                class_name=str(ev["class_name"]),
                crossing_t_s=round(float(ev["crossing_t_s"]), 6),
                crossing_frame_idx=int(ev["crossing_frame_idx"]),
                direction=str(ev.get("direction", "unknown")),
                violation_type=str(ev["violation_type"]),
                speed_kmh=round(float(ev["speed_kmh"]), 3) if ev.get("speed_kmh") is not None else None,
                speed_status=str(ev.get("speed_status", "uncalibrated")),
                plate_text=None,
                plate_status="not_run",
                plate_confidence=None,
                ocr_calls=0,
                evidence_frame_ids=[packet.frame_idx],
                model_id=self.model_id,
                calibration_id=self.calibration_id,
                bbox_xyxy_px=[float(v) for v in ev["bbox"]],
                confidence=float(ev["confidence"]),
                signal_status=str(ev.get("signal_status", "unknown")),
                extra=extra,
            )
            if self.plate_reader is not None:
                self._pending_passes.append(
                    _PendingPass(
                        base_pass=gp,
                        deadline_t_s=float(ev["crossing_t_s"]) + self.post_window_s,
                        had_ambiguous_owner=gp.track_generation in self._ambiguous_tracks_recent,
                    )
                )
            else:
                emitted_passes.append(gp)

        if self._pending_passes:
            still_waiting: list[_PendingPass] = []
            for pending in self._pending_passes:
                if packet.t_source_s >= pending.deadline_t_s:
                    emitted_passes.append(self._finalize_pending(pending))
                else:
                    still_waiting.append(pending)
            self._pending_passes = still_waiting

        self._prune_stale_tracks(packet.t_source_s)
        return observations, world_states, emitted_passes

    def draw_overlay(
        self,
        frame: np.ndarray,
        observations: list[TrackObservation],
        world_states: dict[str, WorldState],
    ) -> np.ndarray:
        """Render gate line, lanes, vehicle bboxes, footpoints, and filtered speed."""
        canvas = frame.copy()
        gate_line = self.violation_engine.gate_line
        if gate_line is not None and gate_line.coord_space == "pixel":
            p1 = (int(round(gate_line.p1[0])), int(round(gate_line.p1[1])))
            p2 = (int(round(gate_line.p2[0])), int(round(gate_line.p2[1])))
            cv2.line(canvas, p1, p2, (0, 255, 255), 2)

        if self.lane_manager is not None:
            for lane in self.lane_manager.lanes:
                if lane.coord_space != "pixel":
                    continue
                pts = [(int(round(p[0])), int(round(p[1]))) for p in lane.polygon]
                for i in range(len(pts)):
                    cv2.line(canvas, pts[i], pts[(i + 1) % len(pts)], (255, 220, 0), 1)

        for obs in observations:
            x1, y1, x2, y2 = [int(round(v)) for v in obs.bbox_xyxy_px]
            fx, fy = int(round(obs.footpoint_px[0])), int(round(obs.footpoint_px[1]))
            color = (0, 220, 80) if obs.geometry_reliable else (0, 165, 255)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
            cv2.circle(canvas, (fx, fy), 4, (0, 0, 255), -1)
            ws = world_states.get(obs.track_generation)
            spd_txt = f" {ws.speed_kmh:.1f}km/h" if (ws and ws.speed_kmh is not None) else ""
            cv2.putText(
                canvas,
                f"{obs.track_generation} {obs.class_name}{spd_txt}",
                (x1, max(16, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1,
            )
        return canvas
