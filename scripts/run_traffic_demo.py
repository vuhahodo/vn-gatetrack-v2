"""Phase 1 CLI runner for VN GateTrack sharing the exact TrafficPipeline used by GUI.

Supports three mutually exclusive input modes:
  --video   <path>   : Decode video file with PTS (PyAV/OpenCV) or CFR fallback
  --camera  <src>    : Live webcam/RTSP with monotonic arrival timestamps
  --replay  <jsonl>  : Deterministic offline replay of cached tracks + PTS (no GPU/weights needed)

Examples:
    python scripts/run_traffic_demo.py --replay tests/fixtures/traffic/gate_replay.jsonl \
        --config configs/traffic/gate.example.yaml --events runs/p1/events.jsonl
    python scripts/run_traffic_demo.py --video test_inputs/videos/car_detection_sample.mp4 \
        --vehicle-model models/yolo11n.pt --config configs/traffic/gate.example.yaml --events runs/p1/sample_events.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.core.config_loader import load_config
from app.core.frame_source import LiveCameraFrameSource, ReplayFrameSource, VideoFrameSource
from app.core.traffic_pipeline import TrafficPipeline
from app.core.traffic_types import GatePass


def run_pipeline_cli(
    *,
    config: dict,
    camera_id: str,
    camera_name: str,
    video: str | None = None,
    camera: str | None = None,
    replay: str | None = None,
    vehicle_model: str | None = None,
    events_out: str | None = None,
    video_out: str | None = None,
    save_db: bool = False,
    max_frames: int | None = None,
) -> list[GatePass]:
    is_replay = replay is not None
    pipeline = TrafficPipeline(
        config,
        camera_id=camera_id,
        vehicle_model_path=vehicle_model,
        use_tracker=not is_replay,
    )

    event_manager = None
    if save_db:
        from app.core.database import Database
        from app.core.event_manager import EventManager

        db = Database(config["database"]["path"])
        db.upsert_camera(camera_id, camera_name, str(video or camera or replay or "replay"))
        event_manager = EventManager(config, db)

    writer = None
    emitted_passes: list[GatePass] = []
    frame_count = 0
    t_bench_start = time.monotonic()

    if is_replay:
        source_iter = ReplayFrameSource.from_jsonl(replay, default_camera_id=camera_id)
    elif video is not None:
        source_iter = ((pkt, None) for pkt in VideoFrameSource(video, camera_id=camera_id))
    else:
        cam_src: int | str = int(camera) if (camera is not None and camera.isdigit()) else (camera or 0)
        source_iter = ((pkt, None) for pkt in LiveCameraFrameSource(cam_src, camera_id=camera_id, max_frames=max_frames))

    try:
        for packet, replay_tracks in source_iter:
            if max_frames is not None and frame_count >= max_frames:
                break
            frame_count += 1
            observations, world_states, passes = pipeline.process_packet(packet, replay_tracks=replay_tracks)
            emitted_passes.extend(passes)

            for gp in passes:
                print(
                    f"[pass] {gp.pass_id} track={gp.track_generation} cls={gp.class_name} "
                    f"dir={gp.direction} t={gp.crossing_t_s:.3f}s speed={gp.speed_kmh} "
                    f"status={gp.speed_status} plate={gp.plate_status}"
                )

            if packet.image is not None and (video_out is not None or (save_db and passes)):
                annotated = pipeline.draw_overlay(packet.image, observations, world_states)
                if video_out is not None:
                    if writer is None:
                        h, w = annotated.shape[:2]
                        Path(video_out).parent.mkdir(parents=True, exist_ok=True)
                        writer = cv2.VideoWriter(video_out, cv2.VideoWriter_fourcc(*"mp4v"), 12.5, (w, h))
                    writer.write(annotated)
                if event_manager is not None:
                    for gp in passes:
                        event_manager.create_traffic_event(
                            camera_id=camera_id,
                            camera_name=camera_name,
                            violation={
                                "violation_type": gp.violation_type,
                                "track_id": gp.track_id,
                                "confidence": gp.confidence,
                                "speed_kmh": gp.speed_kmh,
                                "speed_limit_kmh": gp.extra.get("speed_limit_kmh"),
                                "lane_name": gp.extra.get("lane_name"),
                            },
                            raw_frame=packet.image,
                            annotated_frame=annotated,
                            plate_result=(
                                {"plate_text": gp.plate_text, "plate_confidence": gp.plate_confidence or 0.0}
                                if gp.plate_text
                                else None
                            ),
                            source_type="video" if video else "camera",
                        )
        for gp in pipeline.flush():
            emitted_passes.append(gp)
            print(
                f"[pass-flush] {gp.pass_id} track={gp.track_generation} cls={gp.class_name} "
                f"dir={gp.direction} t={gp.crossing_t_s:.3f}s speed={gp.speed_kmh} "
                f"status={gp.speed_status} plate={gp.plate_text or gp.plate_status}"
            )
    finally:
        if writer is not None:
            writer.release()

    if events_out is not None:
        out_path = Path(events_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            for gp in emitted_passes:
                f.write(json.dumps(gp.to_dict(), ensure_ascii=False) + "\n")

    bench_elapsed_s = time.monotonic() - t_bench_start
    fps_str = f"{frame_count / bench_elapsed_s:.1f}" if bench_elapsed_s >= 1e-3 else "n/a(<1ms)"
    print(
        f"Done. frames={frame_count} passes={len(emitted_passes)} "
        f"bench_elapsed={bench_elapsed_s:.3f}s throughput_fps={fps_str}"
    )
    return emitted_passes


def main() -> None:
    parser = argparse.ArgumentParser(description="VN GateTrack Phase 1 CLI")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--video", help="Path to video file")
    group.add_argument("--camera", help="Live camera index or RTSP URL")
    group.add_argument("--replay", help="Path to cached tracks+PTS JSONL replay file")

    parser.add_argument("--vehicle-model", default=None, help="Override tracking.model_path (e.g. models/yolo11n.pt)")
    parser.add_argument("--config", default="configs/config.yaml", help="Path to YAML config")
    parser.add_argument("--camera-id", default=None, help="Camera ID override")
    parser.add_argument("--camera-name", default="Gate Cam 01")
    parser.add_argument("--events", default=None, help="Output JSONL path for emitted GatePass records")
    parser.add_argument("--output", default=None, help="Optional annotated MP4 path")
    parser.add_argument("--save-db", action="store_true", help="Also insert events into SQLite / Telegram")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional frame limit")
    args = parser.parse_args()

    config = load_config(args.config)
    camera_id = args.camera_id or config.get("camera", {}).get("default_id", "cam01")
    run_pipeline_cli(
        config=config,
        camera_id=camera_id,
        camera_name=args.camera_name,
        video=args.video,
        camera=args.camera,
        replay=args.replay,
        vehicle_model=args.vehicle_model,
        events_out=args.events,
        video_out=args.output,
        save_db=args.save_db,
        max_frames=args.max_frames,
    )


if __name__ == "__main__":
    main()
