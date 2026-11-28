from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from app.core.traffic_types import FramePacket, TrackObservation


CLASS_TAXONOMY_MAP: dict[str, str] = {
    "motorbike": "motorbike",
    "motorcycle": "motorbike",
    "motor": "motorbike",
    "moto": "motorbike",
    "motor_bike": "motorbike",
    "motor-bike": "motorbike",
    "xe_may": "motorbike",
    "car": "car",
    "sedan": "car",
    "suv": "car",
    "van": "car",
    "automobile": "car",
    "truck": "truck",
    "pickup": "truck",
    "pickup_truck": "truck",
    "lorry": "truck",
    "bus": "bus",
    "coach": "bus",
    "minibus": "bus",
}

DEFAULT_TARGET_CLASSES = frozenset({"motorbike", "car", "truck", "bus"})


def normalize_vehicle_class(raw_name: str) -> str:
    norm = str(raw_name).strip().lower().replace(" ", "_")
    return CLASS_TAXONOMY_MAP.get(norm, norm)


def compute_model_id(model_path: str | Path) -> str:
    p = Path(model_path)
    if p.exists() and p.is_file():
        h = hashlib.sha256()
        with p.open("rb") as f:
            while True:
                chunk = f.read(1024 * 1024)
                if not chunk:
                    break
                h.update(chunk)
        return f"{p.stem}-{h.hexdigest()[:8]}"
    return p.stem


class TrackGenerationRegistry:
    """Assigns monotonic `track_id:generation` keys across session resets and ID reuse."""

    def __init__(self, reacquire_gap_s: float = 1.5):
        self.reacquire_gap_s = float(reacquire_gap_s)
        self._current_session: str | None = None
        self._generations: dict[int, int] = {}
        self._last_seen_t: dict[int, float] = {}
        self._active_tracks: set[int] = set()

    def reset_session(self, session_id: str | None = None) -> None:
        self._current_session = session_id
        for tid in list(self._generations.keys()):
            self._generations[tid] += 1
        self._last_seen_t.clear()
        self._active_tracks.clear()

    def resolve(self, track_id: int, t_source_s: float, session_id: str, discontinuity: bool = False) -> str:
        if discontinuity or (self._current_session is not None and session_id != self._current_session):
            self.reset_session(session_id)
        self._current_session = session_id

        prev_t = self._last_seen_t.get(track_id)
        if track_id not in self._generations:
            self._generations[track_id] = 1
        elif prev_t is not None and (t_source_s - prev_t) > self.reacquire_gap_s:
            self._generations[track_id] += 1

        self._last_seen_t[track_id] = t_source_s
        self._active_tracks.add(track_id)
        return f"{track_id}:{self._generations[track_id]}"

    def current_generation(self, track_id: int) -> str | None:
        gen = self._generations.get(track_id)
        return f"{track_id}:{gen}" if gen is not None else None


class Tracker:
    """Vehicle detector + ByteTrack wrapper with taxonomy normalization and track generations."""

    def __init__(self, config: dict[str, Any], model_path: str | Path | None = None):
        self.config = config
        tracking_cfg = config.get("tracking", {})
        resolved_path = model_path if model_path is not None else tracking_cfg.get("model_path", "models/vehicle_best.pt")
        self.model_path = Path(resolved_path)
        self.tracker_yaml = tracking_cfg.get("tracker", "bytetrack.yaml")
        self.input_size = int(tracking_cfg.get("input_size", 640))
        self.conf = float(tracking_cfg.get("conf", 0.35))
        self.iou = float(tracking_cfg.get("iou", 0.45))
        self.device = tracking_cfg.get("device", "auto")
        self.filter_target_classes = bool(tracking_cfg.get("filter_target_classes", True))
        target_cfg = tracking_cfg.get("target_classes")
        self.target_classes = frozenset(target_cfg) if target_cfg else DEFAULT_TARGET_CLASSES
        self.edge_margin_px = float(tracking_cfg.get("edge_margin_px", 4.0))
        self.reacquire_gap_s = float(tracking_cfg.get("reacquire_gap_s", 1.5))

        self.model = None
        self.names: dict[int, str] = {}
        self.model_id = compute_model_id(self.model_path)
        self.registry = TrackGenerationRegistry(reacquire_gap_s=self.reacquire_gap_s)
        self._legacy_frame_idx = 0
        self._load_model()

    def _load_model(self) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError("Missing dependency: install ultralytics with `pip install -r requirements.txt`.") from exc
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Vehicle model not found: {self.model_path}. Pass --vehicle-model or use --replay mode."
            )
        self.model = YOLO(str(self.model_path))
        self.model_id = compute_model_id(self.model_path)
        raw_names = self.model.names
        self.names = (
            {int(k): str(v) for k, v in raw_names.items()}
            if isinstance(raw_names, dict)
            else {i: str(v) for i, v in enumerate(raw_names)}
        )

    def _predict_raw(self, image) -> list[dict[str, Any]]:
        device = None if self.device == "auto" else self.device
        result = self.model.track(
            source=image,
            imgsz=self.input_size,
            conf=self.conf,
            iou=self.iou,
            tracker=self.tracker_yaml,
            persist=True,
            verbose=False,
            device=device,
        )[0]
        raw_dets: list[dict[str, Any]] = []
        if result.boxes is None or result.boxes.id is None:
            return raw_dets
        for box in result.boxes:
            if box.id is None:
                continue
            class_id = int(box.cls[0])
            raw_name = self.names.get(class_id, str(class_id))
            norm_name = normalize_vehicle_class(raw_name)
            if self.filter_target_classes and norm_name not in self.target_classes:
                continue
            raw_dets.append(
                {
                    "track_id": int(box.id[0]),
                    "class_id": class_id,
                    "class_name": norm_name,
                    "raw_class_name": raw_name,
                    "confidence": float(box.conf[0]),
                    "bbox": [float(v) for v in box.xyxy[0].tolist()],
                }
            )
        return raw_dets

    def track_packet(self, packet: FramePacket) -> list[TrackObservation]:
        """Run detection + ByteTrack on a FramePacket, returning typed TrackObservations."""
        if packet.image is None:
            return []
        if packet.discontinuity:
            self.reset(session_id=packet.session_id)

        raw_dets = self._predict_raw(packet.image)
        frame_shape = packet.resolved_shape()
        observations: list[TrackObservation] = []
        for det in raw_dets:
            gen = self.registry.resolve(
                det["track_id"],
                t_source_s=packet.t_source_s,
                session_id=packet.session_id,
                discontinuity=False,
            )
            observations.append(
                TrackObservation.from_detection(
                    track_id=det["track_id"],
                    track_generation=gen,
                    class_id=det["class_id"],
                    class_name=det["class_name"],
                    confidence=det["confidence"],
                    bbox_xyxy_px=det["bbox"],
                    frame_shape=frame_shape,
                    edge_margin_px=self.edge_margin_px,
                )
            )
        return observations

    def track(self, frame, t_source_s: float | None = None, session_id: str = "default") -> list[dict[str, Any]]:
        """Legacy dict-returning interface backed by track_packet."""
        idx = self._legacy_frame_idx
        self._legacy_frame_idx += 1
        t_s = float(idx) * 0.04 if t_source_s is None else float(t_source_s)
        pkt = FramePacket(
            camera_id="legacy",
            session_id=session_id,
            frame_idx=idx,
            t_source_s=t_s,
            time_quality="cfr_fallback" if t_source_s is None else "pts",
            image=frame,
            frame_shape=(frame.shape[0], frame.shape[1]) if frame is not None else None,
        )
        obs_list = self.track_packet(pkt)
        return [
            {
                "track_id": obs.track_id,
                "track_generation": obs.track_generation,
                "class_id": obs.class_id,
                "class_name": obs.class_name,
                "confidence": obs.confidence,
                "bbox": obs.bbox_xyxy_px,
                "footpoint_px": obs.footpoint_px,
                "geometry_reliable": obs.geometry_reliable,
                "geometry_flags": obs.geometry_flags,
            }
            for obs in obs_list
        ]

    def reset(self, session_id: str | None = None) -> None:
        """Drop internal ByteTrack predictor state and bump track generations."""
        if self.model is not None and hasattr(self.model, "predictor") and self.model.predictor is not None:
            self.model.predictor.trackers = None
        self.registry.reset_session(session_id)
