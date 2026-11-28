from __future__ import annotations

import json
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import cv2

from app.core.traffic_types import FramePacket


class SessionClockGuard:
    """Tracks monotonic source timestamps and flags discontinuities cleanly."""

    def __init__(self, base_session_id: str = "session01", max_gap_s: float = 1.0):
        self.base_session_id = base_session_id
        self.max_gap_s = float(max_gap_s)
        self.segment_idx = 0
        self.prev_t_s: float | None = None
        self._pending_reset_reason: str | None = None

    @property
    def session_id(self) -> str:
        return self.base_session_id if self.segment_idx == 0 else f"{self.base_session_id}-seg{self.segment_idx}"

    def force_reset(self, reason: str = "seek_or_reconnect") -> None:
        self._pending_reset_reason = reason

    def step(
        self,
        t_source_s: float,
        explicit_discontinuity: bool = False,
        explicit_reason: str | None = None,
    ) -> tuple[str, bool, str | None]:
        discontinuity = False
        reason: str | None = None

        if self._pending_reset_reason is not None:
            discontinuity = True
            reason = self._pending_reset_reason
            self._pending_reset_reason = None
        elif explicit_discontinuity:
            discontinuity = True
            reason = explicit_reason or "explicit_discontinuity"
        elif self.prev_t_s is not None:
            dt = t_source_s - self.prev_t_s
            if dt <= 0.0:
                discontinuity = True
                reason = "pts_non_monotonic"
            elif dt > self.max_gap_s:
                discontinuity = True
                reason = f"gap_exceeded:{dt:.3f}s"

        if discontinuity:
            self.segment_idx += 1

        self.prev_t_s = t_source_s
        return self.session_id, discontinuity, reason


class VideoFrameSource:
    """Decode video file frames into FramePackets using PTS (PyAV or OpenCV) with CFR fallback."""

    def __init__(
        self,
        video_path: str | Path,
        camera_id: str = "cam01",
        session_id: str = "session01",
        max_gap_s: float = 1.0,
        prefer_pyav: bool = True,
    ):
        self.video_path = Path(video_path)
        if not self.video_path.exists():
            raise FileNotFoundError(f"Video not found: {self.video_path}")
        self.camera_id = camera_id
        self.clock = SessionClockGuard(base_session_id=session_id, max_gap_s=max_gap_s)
        self.prefer_pyav = prefer_pyav

    def __iter__(self) -> Iterator[FramePacket]:
        if self.prefer_pyav:
            try:
                import av  # type: ignore

                yield from self._iter_pyav(av)
                return
            except ImportError:
                pass
        yield from self._iter_opencv()

    def _iter_pyav(self, av_mod) -> Iterator[FramePacket]:
        container = av_mod.open(str(self.video_path))
        try:
            stream = container.streams.video[0]
            fps = float(stream.average_rate) if stream.average_rate else 0.0
            cfr_valid = 1.0 <= fps <= 240.0
            time_base = float(stream.time_base) if stream.time_base else None
            for frame_idx, frame in enumerate(container.decode(video=0)):
                if frame.pts is not None and time_base is not None:
                    t_s = float(frame.pts) * time_base
                    quality = "pts"
                elif cfr_valid:
                    t_s = frame_idx / fps
                    quality = "cfr_fallback"
                else:
                    t_s = float(frame_idx) * 0.04
                    quality = "unreliable_vfr"
                img = frame.to_ndarray(format="bgr24")
                sess_id, disc, reason = self.clock.step(t_s)
                yield FramePacket(
                    camera_id=self.camera_id,
                    session_id=sess_id,
                    frame_idx=frame_idx,
                    t_source_s=t_s,
                    time_quality=quality,
                    image=img,
                    frame_shape=(img.shape[0], img.shape[1]),
                    discontinuity=disc,
                    discontinuity_reason=reason,
                )
        finally:
            container.close()

    def _iter_opencv(self) -> Iterator[FramePacket]:
        cap = cv2.VideoCapture(str(self.video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {self.video_path}")
        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            cfr_valid = 1.0 <= fps <= 240.0
            prev_pos_ms: float | None = None
            pts_mode: bool | None = None
            frame_idx = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                pos_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC))
                if frame_idx == 0:
                    t_s = max(0.0, pos_ms / 1000.0) if pos_ms >= 0.0 else 0.0
                    quality = "pts" if pos_ms >= 0.0 else ("cfr_fallback" if cfr_valid else "unreliable_vfr")
                    prev_pos_ms = pos_ms
                else:
                    if pts_mode is None:
                        pts_mode = pos_ms > (prev_pos_ms or 0.0)
                    if pts_mode and pos_ms > (prev_pos_ms or 0.0):
                        t_s = pos_ms / 1000.0
                        quality = "pts"
                    elif cfr_valid:
                        t_s = frame_idx / fps
                        quality = "cfr_fallback"
                    else:
                        t_s = float(frame_idx) * 0.04
                        quality = "unreliable_vfr"
                    prev_pos_ms = pos_ms

                sess_id, disc, reason = self.clock.step(t_s)
                yield FramePacket(
                    camera_id=self.camera_id,
                    session_id=sess_id,
                    frame_idx=frame_idx,
                    t_source_s=t_s,
                    time_quality=quality,
                    image=frame,
                    frame_shape=(frame.shape[0], frame.shape[1]),
                    discontinuity=disc,
                    discontinuity_reason=reason,
                )
                frame_idx += 1
        finally:
            cap.release()


class LiveCameraFrameSource:
    """Capture live camera frames with monotonic arrival timestamps taken immediately on read."""

    def __init__(
        self,
        source: int | str = 0,
        camera_id: str = "cam01",
        session_id: str = "live01",
        max_gap_s: float = 2.0,
        max_frames: int | None = None,
    ):
        self.source = source
        self.camera_id = camera_id
        self.clock = SessionClockGuard(base_session_id=session_id, max_gap_s=max_gap_s)
        self.max_frames = max_frames
        self._cap: cv2.VideoCapture | None = None

    def open(self) -> None:
        self._cap = cv2.VideoCapture(self.source)
        if not self._cap.isOpened():
            raise RuntimeError(f"Could not open live source: {self.source}")

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def read_packet(self, frame_idx: int) -> FramePacket | None:
        if self._cap is None:
            self.open()
        assert self._cap is not None
        ok, frame = self._cap.read()
        t_arrival_s = time.monotonic_ns() / 1e9
        if not ok:
            return None
        sess_id, disc, reason = self.clock.step(t_arrival_s)
        return FramePacket(
            camera_id=self.camera_id,
            session_id=sess_id,
            frame_idx=frame_idx,
            t_source_s=t_arrival_s,
            time_quality="arrival_clock",
            image=frame,
            frame_shape=(frame.shape[0], frame.shape[1]),
            discontinuity=disc,
            discontinuity_reason=reason,
        )

    def __iter__(self) -> Iterator[FramePacket]:
        self.open()
        try:
            idx = 0
            while self.max_frames is None or idx < self.max_frames:
                pkt = self.read_packet(idx)
                if pkt is None:
                    break
                yield pkt
                idx += 1
        finally:
            self.close()


class ReplayFrameSource:
    """Offline deterministic replay yielding (FramePacket, raw_tracks) from JSONL or memory."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        default_camera_id: str = "cam01",
        default_session_id: str = "replay01",
        max_gap_s: float = 1.0,
        per_frame_delay_s: float = 0.0,
    ):
        self.records = records
        self.default_camera_id = default_camera_id
        self.clock = SessionClockGuard(base_session_id=default_session_id, max_gap_s=max_gap_s)
        self.per_frame_delay_s = float(per_frame_delay_s)

    @classmethod
    def from_jsonl(
        cls,
        path: str | Path,
        default_camera_id: str = "cam01",
        default_session_id: str = "replay01",
        max_gap_s: float = 1.0,
        per_frame_delay_s: float = 0.0,
    ) -> "ReplayFrameSource":
        records: list[dict[str, Any]] = []
        with Path(path).open("r", encoding="utf-8") as f:
            for line in f:
                text = line.strip()
                if text:
                    records.append(json.loads(text))
        return cls(
            records=records,
            default_camera_id=default_camera_id,
            default_session_id=default_session_id,
            max_gap_s=max_gap_s,
            per_frame_delay_s=per_frame_delay_s,
        )

    def __iter__(self) -> Iterator[tuple[FramePacket, list[dict[str, Any]]]]:
        for idx, rec in enumerate(self.records):
            if self.per_frame_delay_s > 0.0:
                time.sleep(self.per_frame_delay_s)
            t_s = float(rec["t_source_s"] if "t_source_s" in rec else rec["pts_s"])
            explicit_disc = bool(rec.get("discontinuity", False))
            explicit_reason = rec.get("discontinuity_reason")
            sess_id, disc, reason = self.clock.step(
                t_s, explicit_discontinuity=explicit_disc, explicit_reason=explicit_reason
            )
            shape = rec.get("frame_shape")
            frame_shape = (int(shape[0]), int(shape[1])) if shape else None
            pkt = FramePacket(
                camera_id=str(rec.get("camera_id", self.default_camera_id)),
                session_id=str(rec.get("session_id") or sess_id),
                frame_idx=int(rec.get("frame_idx", idx)),
                t_source_s=t_s,
                time_quality=str(rec.get("time_quality", "replay_pts")),
                image=None,
                frame_shape=frame_shape,
                discontinuity=disc,
                discontinuity_reason=reason,
                signal_state=rec.get("signal_state"),
            )
            tracks = list(rec.get("tracks", rec.get("detections", [])))
            yield pkt, tracks
