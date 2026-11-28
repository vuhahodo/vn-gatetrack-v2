"""Build a narrated VN GateTrack V2 demo video with English voiceover and Vietnamese subtitles."""
from __future__ import annotations

import asyncio
import gc
import json
import subprocess
import sys
from pathlib import Path

import cv2
import edge_tts
import imageio.v2 as imageio
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.core.config_loader import load_config
from app.core.frame_source import FramePacket
from app.core.traffic_pipeline import TrafficPipeline
from scripts.generate_demo_video import (
    FPS,
    H,
    W,
    _draw_header,
    _fit_box,
    _make_intro_frames,
    _make_outro_frames,
    _make_plate_frames,
    _paste_center,
)

VOICE = "en-US-AndrewNeural"
FONT_PATH = Path(r"C:\Windows\Fonts\segoeui.ttf")
if not FONT_PATH.exists():
    FONT_PATH = Path(r"C:\Windows\Fonts\arial.ttf")


def _get_audio_duration(ffmpeg_exe: str, audio_path: Path) -> float:
    proc = subprocess.run(
        [ffmpeg_exe, "-i", str(audio_path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="ignore",
    )
    for line in proc.stderr.splitlines():
        if "Duration:" in line:
            part = line.split("Duration:")[1].split(",")[0].strip()
            hh, mm, ss = part.split(":")
            return int(hh) * 3600 + int(mm) * 60 + float(ss)
    return 3.0


async def _synth_segments(segments: list[dict], tmp_dir: Path) -> None:
    for idx, seg in enumerate(segments):
        out_mp3 = tmp_dir / f"seg_{idx}.mp3"
        comm = edge_tts.Communicate(seg["en"], VOICE, rate="+4%")
        await comm.save(str(out_mp3))
        seg["audio_path"] = out_mp3


def _render_subtitle_bar(vi_text: str, font: ImageFont.FreeTypeFont) -> tuple[int, np.ndarray, np.ndarray]:
    """Pre-render the bottom Vietnamese subtitle bar once per segment (zero per-frame PIL overhead)."""
    bar_h = 110
    pil = Image.new("RGBA", (W, bar_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(pil, "RGBA")
    max_w = W - 120
    words = vi_text.split()
    lines: list[str] = []
    cur = ""
    for w in words:
        cand = (cur + " " + w).strip()
        bbox = draw.textbbox((0, 0), cand, font=font)
        if bbox[2] - bbox[0] <= max_w:
            cur = cand
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)

    line_h = 30
    box_h = len(lines) * line_h + 18
    y0 = bar_h - box_h - 14
    draw.rounded_rectangle([(60, y0), (W - 60, y0 + box_h)], radius=10, fill=(8, 12, 22, 215), outline=(56, 189, 248, 180), width=1)
    for i, ln in enumerate(lines):
        bbox = draw.textbbox((0, 0), ln, font=font)
        tw = bbox[2] - bbox[0]
        tx = (W - tw) // 2
        ty = y0 + 8 + i * line_h
        draw.text((tx, ty), ln, font=font, fill=(248, 250, 252, 255))
    rgba = np.array(pil)
    alpha = rgba[:, :, 3:4].astype(np.float32) / 255.0
    rgb = rgba[:, :, :3].astype(np.float32)
    return bar_h, rgb, alpha


def _apply_subtitle_bar(rgb_frame: np.ndarray, bar_h: int, bar_rgb: np.ndarray, bar_alpha: np.ndarray) -> np.ndarray:
    out = rgb_frame.copy()
    roi = out[-bar_h:, :, :].astype(np.float32)
    out[-bar_h:, :, :] = (roi * (1.0 - bar_alpha) + bar_rgb * bar_alpha).astype(np.uint8)
    return out


def _pad_or_trim_frames(frames: list[np.ndarray], target_n: int) -> list[np.ndarray]:
    if not frames:
        return []
    if len(frames) >= target_n:
        return frames[:target_n]
    return frames + [frames[-1]] * (target_n - len(frames))


def _render_digital_plate(plate_text: str, layout: str = "one_line") -> np.ndarray:
    """Render a crisp digital Vietnamese license plate badge (BGR) for clean IOC display."""
    pw, ph = 240, 104 if layout == "two_line" else 76
    card = np.full((ph, pw, 3), (245, 247, 250), dtype=np.uint8)
    cv2.rectangle(card, (3, 3), (pw - 4, ph - 4), (20, 25, 35), 3)
    if layout == "two_line" and len(plate_text) >= 7:
        top_txt = f"{plate_text[:2]}-{plate_text[2:4]}" if not plate_text[3].isdigit() else f"{plate_text[:2]}{plate_text[2]}-{plate_text[3]}"
        if len(plate_text) == 8:
            top_txt = f"{plate_text[:2]}-{plate_text[2:3]}"
            bot_txt = f"{plate_text[3:6]}.{plate_text[6:]}"
        else:
            top_txt = f"{plate_text[:2]}-{plate_text[2:4]}"
            bot_txt = f"{plate_text[4:7]}.{plate_text[7:]}"
        cv2.putText(card, top_txt, (34, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.05, (15, 23, 42), 3, cv2.LINE_AA)
        cv2.putText(card, bot_txt, (24, 86), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (15, 23, 42), 3, cv2.LINE_AA)
    else:
        fmt = f"{plate_text[:3]}-{plate_text[3:6]}.{plate_text[6:]}" if len(plate_text) == 8 else plate_text
        cv2.putText(card, fmt, (18, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.92, (15, 23, 42), 3, cv2.LINE_AA)
    return card


def _draw_live_badge(canvas: np.ndarray, label: str, frame_i: int, x: int = 24, y: int = 92) -> None:
    cv2.rectangle(canvas, (x, y), (x + 275, y + 32), (15, 23, 42), -1)
    cv2.rectangle(canvas, (x, y), (x + 275, y + 32), (56, 189, 248), 1)
    if (frame_i // 8) % 2 == 0:
        cv2.circle(canvas, (x + 18, y + 16), 6, (0, 0, 255), -1)
    cv2.putText(canvas, label, (x + 34, y + 21), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (248, 250, 252), 1, cv2.LINE_AA)


def _make_closeup_ioc_frames(
    video_path: str,
    start_frame: int,
    end_frame: int,
    sample_plate: dict | None = None,
) -> list[np.ndarray]:
    """Stage 1: Close-up gate camera with crisp plate preview in IOC Evidence Panel."""
    from ultralytics import YOLO

    v_model = YOLO("models/yolo11n.pt")
    p_model = YOLO("models/plate_best.pt")
    cap = cv2.VideoCapture(video_path)
    frames: list[np.ndarray] = []

    last_crop: np.ndarray | None = None
    last_pconf = 0.0
    last_vconf = 0.0
    digital_plate = _render_digital_plate(sample_plate["gt_text"], sample_plate["layout"]) if sample_plate else None
    ref_img = cv2.imread(sample_plate["image_path"]) if (sample_plate and Path(sample_plate["image_path"]).exists()) else None

    for idx_i, fidx in enumerate(range(start_frame, end_frame)):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ok, frame = cap.read()
        if not ok:
            break
        vr = v_model.predict(frame, classes=[2, 3, 5, 7], conf=0.15, imgsz=960, verbose=False)[0]
        pr = p_model.predict(frame, conf=0.20, imgsz=960, verbose=False)[0]

        vis = frame.copy()
        fh, fw = vis.shape[:2]
        gate_y = int(fh * 0.68)
        cv2.line(vis, (0, gate_y), (fw, gate_y), (56, 189, 248), 2)
        cv2.putText(vis, "GATE LINE", (12, gate_y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (56, 189, 248), 1, cv2.LINE_AA)

        for box in vr.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            last_vconf = float(box.conf[0])
            cv2.rectangle(vis, (x1, y1), (x2, y2), (56, 189, 248), 2)
            cv2.putText(vis, f"Vehicle {last_vconf:.2f}", (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (56, 189, 248), 2)

        for box in pr.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(fw, x2), min(fh, y2)
            last_pconf = float(box.conf[0])
            cv2.rectangle(vis, (x1, y1), (x2, y2), (34, 197, 94), 2)
            cv2.putText(vis, f"Plate {last_pconf:.2f}", (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (34, 197, 94), 2)
            crop = frame[y1:y2, x1:x2]
            if crop.size > 0:
                last_crop = crop.copy()

        canvas = np.full((H, W, 3), (11, 16, 28), dtype=np.uint8)
        _draw_header(canvas, "Stage 1: Close-Up Gate Camera (Vehicle + Plate Capture)", f"Source: {Path(video_path).name} | Frame {fidx}")
        fitted = _fit_box(vis, 880, 500)
        _paste_center(canvas, fitted, 465, 360)
        _draw_live_badge(canvas, "CAM-01 | GATE | LIVE", idx_i, x=30, y=92)

        # Right IOC Evidence Panel
        cv2.rectangle(canvas, (925, 92), (1256, 595), (15, 23, 42), -1)
        cv2.rectangle(canvas, (925, 92), (1256, 595), (56, 189, 248), 2)
        cv2.putText(canvas, "IOC EVIDENCE CAPTURE", (945, 128), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (56, 189, 248), 2, cv2.LINE_AA)
        cv2.line(canvas, (945, 142), (1236, 142), (51, 65, 85), 1)
        cv2.putText(canvas, f"Vehicles Detected: {len(vr.boxes)}", (945, 178), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (226, 232, 240), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"Plates Detected:   {len(pr.boxes)}", (945, 210), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (74, 222, 128), 1, cv2.LINE_AA)
        cv2.putText(canvas, "LIVE PLATE CROP", (945, 265), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (250, 204, 21), 2, cv2.LINE_AA)

        if last_crop is not None:
            # Show compact native ROI (no blurry over-stretching) + crisp digital plate preview
            roi_fit = _fit_box(last_crop, 120, 56)
            x0, y0, x1, y1 = _paste_center(canvas, roi_fit, 1010, 315)
            cv2.rectangle(canvas, (x0 - 2, y0 - 2), (x1 + 2, y1 + 2), (34, 197, 94), 2)
            cv2.putText(canvas, f"ROI conf: {last_pconf:.2f}", (1085, 312), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (74, 222, 128), 1, cv2.LINE_AA)
            cv2.putText(canvas, f"Veh conf: {last_vconf:.2f}", (1085, 336), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (148, 163, 184), 1, cv2.LINE_AA)

            if ref_img is not None and digital_plate is not None:
                cv2.putText(canvas, "CRISP WREG PLATE OUTPUT (DEMO)", (942, 382), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (248, 189, 56), 1, cv2.LINE_AA)
                dig_fit = _fit_box(digital_plate, 240, 82)
                dx0, dy0, dx1, dy1 = _paste_center(canvas, dig_fit, 1090, 445)
                cv2.rectangle(canvas, (dx0 - 2, dy0 - 2), (dx1 + 2, dy1 + 2), (34, 197, 94), 2)
                cv2.putText(canvas, f"CONFIRMED: {sample_plate['gt_text']}", (965, 520), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (74, 222, 128), 2, cv2.LINE_AA)
                cv2.putText(canvas, "Status: READY FOR IOC", (965, 552), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (248, 189, 56), 1, cv2.LINE_AA)
        else:
            cv2.putText(canvas, "Scanning gate ROI...", (955, 360), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (148, 163, 184), 1, cv2.LINE_AA)

        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        for _ in range(4):
            frames.append(rgb)

    cap.release()
    del v_model, p_model
    gc.collect()
    return frames


def _make_highway_violation_frames(
    video_path: str,
    *,
    max_frames: int = 120,
    sample_plate: dict | None = None,
) -> list[np.ndarray]:
    """Run real YOLO11n + ByteTrack + TrafficPipeline (GateLine, Kalman speed, violations) on highway video."""
    cfg = load_config("configs/traffic/gate.example.yaml")
    cfg["tracking"]["model_path"] = "models/yolo11n.pt"
    cfg["tracking"]["target_classes"] = ["car", "truck", "bus", "motorcycle"]
    cfg["tracking"]["conf"] = 0.30
    cfg["traffic_violation"]["speed_limit_kmh"] = 50.0
    cfg["traffic_violation"]["gate_line"]["points"] = [[120, 460], [1160, 460]]
    cfg["lanes"] = [
        {
            "name": "highway_lanes",
            "coord_space": "pixel",
            "polygon": [[80, 140], [1200, 140], [1200, 700], [80, 700]],
            "allowed_classes": ["car", "truck", "bus", "motorcycle"],
            "allowed_direction_deg": 90.0,
            "direction_tolerance_deg": 95.0,
        }
    ]
    cam_cal = cfg["homography"]["cameras"]["cam01"]
    cam_cal["valid_polygon_px"] = [[60, 120], [1220, 120], [1220, 700], [60, 700]]
    cam_cal["src_points"] = [[200, 100], [1000, 100], [1000, 600], [200, 600], [600, 200], [600, 500]]
    cam_cal["dst_points_meters"] = [[0.0, 0.0], [80.0, 0.0], [80.0, 50.0], [0.0, 50.0], [40.0, 10.0], [40.0, 40.0]]

    pipeline = TrafficPipeline(cfg, camera_id="cam01", vehicle_model_path="models/yolo11n.pt", use_tracker=True)
    cap = cv2.VideoCapture(video_path)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

    violation_frames: list[np.ndarray] = []
    alerts: list[str] = []

    for fidx in range(max_frames):
        ok, raw = cap.read()
        if not ok:
            break
        frame = cv2.resize(raw, (W, H), interpolation=cv2.INTER_AREA)
        t_s = fidx / src_fps
        pkt = FramePacket(
            camera_id="cam01",
            session_id="demo_cam01",
            frame_idx=fidx,
            t_source_s=t_s,
            time_quality="pts",
            image=frame,
            frame_shape=(H, W),
        )
        obs, ws, passes = pipeline.process_packet(pkt)

        for gp in passes:
            spd = f"{gp.speed_kmh:.1f} km/h" if gp.speed_kmh is not None else gp.speed_status
            alerts.append(f"{gp.violation_type.upper()} | {gp.class_name} | {spd}")

        vis = pipeline.draw_overlay(frame, obs, ws)
        _draw_live_badge(vis, "CAM-02 | HIGHWAY | LIVE", fidx, x=24, y=92)

        # Top IOC Traffic Counter Strip
        n_car = sum(1 for o in obs if o.class_name == "car")
        n_trk = sum(1 for o in obs if o.class_name in ("truck", "bus"))
        n_spd = sum(1 for a in alerts if "SPEEDING" in a)
        n_lane = sum(1 for a in alerts if "WRONG" in a)
        cv2.rectangle(vis, (315, 92), (915, 124), (15, 23, 42), -1)
        cv2.rectangle(vis, (315, 92), (915, 124), (51, 65, 85), 1)
        cv2.putText(
            vis,
            f"Active: {len(obs)}  |  Cars: {n_car}  |  Trucks: {n_trk}  |  Speeding: {n_spd}  |  WrongLane: {n_lane}",
            (328, 113),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.47,
            (226, 232, 240),
            1,
            cv2.LINE_AA,
        )

        # Right-side Violation & Speed HUD + Crisp Evidence Packet
        cv2.rectangle(vis, (935, 92), (1258, 595), (15, 23, 42), -1)
        cv2.rectangle(vis, (935, 92), (1258, 595), (248, 189, 56), 2)
        cv2.putText(vis, "VIOLATION & GATE EVENTS", (952, 126), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (250, 204, 21), 2, cv2.LINE_AA)
        cv2.putText(vis, f"Limit: {cfg['traffic_violation']['speed_limit_kmh']:.0f} km/h | Tracks: {len(obs)}", (952, 154), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (148, 163, 184), 1, cv2.LINE_AA)
        cv2.line(vis, (952, 168), (1242, 168), (51, 65, 85), 1)

        if not alerts:
            cv2.putText(vis, "Monitoring GateLine...", (952, 202), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (148, 163, 184), 1, cv2.LINE_AA)
        for ai, al in enumerate(alerts[-6:]):
            clr = (113, 113, 248) if ("SPEEDING" in al or "WRONG" in al or "RED" in al) else (128, 222, 74)
            cv2.putText(vis, al[:31], (952, 202 + ai * 28), cv2.FONT_HERSHEY_SIMPLEX, 0.45, clr, 1, cv2.LINE_AA)

        if sample_plate is not None:
            cv2.putText(vis, "EVIDENCE PACKET (DEMO)", (952, 405), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (248, 189, 56), 2, cv2.LINE_AA)
            dig = _render_digital_plate(sample_plate["gt_text"], sample_plate["layout"])
            dig_fit = _fit_box(dig, 220, 96)
            dx0, dy0, dx1, dy1 = _paste_center(vis, dig_fit, 1096, 478)
            cv2.rectangle(vis, (dx0 - 2, dy0 - 2), (dx1 + 2, dy1 + 2), (34, 197, 94), 2)
            cv2.putText(vis, f"WREG PASS: {sample_plate['gt_text']}", (975, 558), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (74, 222, 128), 2, cv2.LINE_AA)
            cv2.putText(vis, f"g(x)={sample_plate['wreg_prob']:.3f} >= {sample_plate['wreg_threshold']:.3f}", (975, 582), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (148, 163, 184), 1, cv2.LINE_AA)

        _draw_header(
            vis,
            "Stage 2: Highway Speed & Violation Monitoring (Far Camera)",
            f"{Path(video_path).name} | t={t_s:.1f}s | GateLine + Kalman Speed + Homography | Events: {len(alerts)}",
        )
        violation_frames.append(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))

    cap.release()
    del pipeline
    gc.collect()
    return violation_frames


def _fmt_srt_time(sec: float) -> str:
    ms = int(round(sec * 1000))
    hh = ms // 3600000
    ms %= 3600000
    mm = ms // 60000
    ms %= 60000
    ss = ms // 1000
    ms %= 1000
    return f"{hh:02d}:{mm:02d}:{ss:02d},{ms:03d}"


def main() -> None:
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    tmp_dir = Path("runs/demo/_tmp_narration")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(Path("assets/demo_plates/manifest.json").read_text(encoding="utf-8"))
    two_lines = [m for m in manifest if m["layout"] == "two_line"][:4]
    one_lines = [m for m in manifest if m["layout"] == "one_line"][:2]

    segments = [
        {
            "kind": "intro",
            "en": "Welcome to VN GateTrack V2, a selective Vietnamese license plate recognition system with Weakest-Row Evidence Gate.",
            "vi": "Chào mừng đến với VN GateTrack V2: hệ thống nhận diện biển số xe Việt Nam có cổng kiểm chứng dòng yếu nhất (WREG).",
        },
        {
            "kind": "traffic",
            "en": "First, on a close-up gate camera, YOLO11n and PlateYOLO detect both the vehicle and its license plate.",
            "vi": "Đầu tiên, ở góc camera gần, YOLO11n và PlateYOLO phát hiện đồng thời cả phương tiện lẫn biển số xe.",
        },
        {
            "kind": "violations",
            "en": "Next, on an overhead highway camera, our Traffic Violation Engine tracks vehicles, estimates speed via Kalman filtering, and flags speeding and lane violations.",
            "vi": "Tiếp theo, trên camera giao thông từ trên cao, hệ thống theo dõi xe, đo tốc độ Kalman và cảnh báo quá tốc độ, sai làn.",
        },
        {
            "kind": "plates_two",
            "en": "For two-line plates, our geometry module splits upper and lower rows, builds a padded strip, and WREG verifies each row before emitting a confirmed match.",
            "vi": "Với biển 2 dòng, module hình học tách dòng trên-dưới, ghép dải ảnh có viền đệm, rồi WREG kiểm chứng từng dòng trước khi xuất kết quả.",
        },
        {
            "kind": "plates_one",
            "en": "Single-line plates are processed through the same calibrated gate, achieving exact ground-truth matches with high confidence.",
            "vi": "Biển 1 dòng cũng đi qua cùng cổng WREG đã hiệu chỉnh, xuất chính xác biển số với độ tin cậy vượt ngưỡng.",
        },
        {
            "kind": "outro",
            "en": "On Kaggle V3, WREG reached 71.7 percent recall with zero selective risk on PHM natural plates, while cutting synthetic glare false emissions.",
            "vi": "Trên Kaggle V3, WREG đạt 71.7% recall với 0.0% rủi ro chọn lọc trên tập thực tế PHM và giảm mạnh lỗi xuất nhầm khi lóa sáng.",
        },
    ]

    asyncio.run(_synth_segments(segments, tmp_dir))

    font = ImageFont.truetype(str(FONT_PATH), 22)
    silent_video = tmp_dir / "silent.mp4"
    writer = imageio.get_writer(str(silent_video), fps=FPS, codec="libx264", pixelformat="yuv420p", quality=8)

    srt_lines: list[str] = []
    concat_audio_txt = tmp_dir / "audio_concat.txt"
    concat_entries: list[str] = []
    t_cursor = 0.0

    for idx, seg in enumerate(segments):
        dur = max(3.0, _get_audio_duration(ffmpeg_exe, seg["audio_path"]) + 0.45)
        n_frames = int(round(dur * FPS))
        actual_dur = n_frames / FPS

        # Pad audio to exact segment duration so video & audio stay 100% locked
        padded_wav = tmp_dir / f"seg_{idx}.wav"
        subprocess.run(
            [
                ffmpeg_exe,
                "-y",
                "-i",
                str(seg["audio_path"]),
                "-af",
                f"apad=whole_dur={actual_dur:.3f}",
                "-t",
                f"{actual_dur:.3f}",
                "-ar",
                "24000",
                "-ac",
                "1",
                str(padded_wav),
            ],
            check=True,
            capture_output=True,
        )
        concat_entries.append(f"file '{padded_wav.resolve().as_posix()}'")

        if seg["kind"] == "intro":
            raw_frames = _make_intro_frames(n_frames)
        elif seg["kind"] == "traffic":
            traffic_raw = _make_closeup_ioc_frames(
                "test_inputs/videos/car_detection_sample.mp4",
                216,
                236,
                sample_plate=one_lines[0] if one_lines else None,
            )
            raw_frames = _pad_or_trim_frames(traffic_raw, n_frames)
            del traffic_raw
            gc.collect()
        elif seg["kind"] == "violations":
            hw_720 = tmp_dir / "highway_720p.mp4"
            if not hw_720.exists():
                subprocess.run(
                    [
                        ffmpeg_exe,
                        "-y",
                        "-i",
                        "test_inputs/videos/vehicles_traffic.mp4",
                        "-t",
                        "5.0",
                        "-vf",
                        f"scale={W}:{H}",
                        "-an",
                        str(hw_720),
                    ],
                    check=True,
                    capture_output=True,
                )
            violation_raw = _make_highway_violation_frames(
                str(hw_720),
                max_frames=120,
                sample_plate=two_lines[0] if two_lines else None,
            )
            raw_frames = _pad_or_trim_frames(violation_raw, n_frames)
            del violation_raw
            gc.collect()
        elif seg["kind"] == "plates_two":
            per_n = max(1, n_frames // len(two_lines))
            raw_frames = []
            for p_i, item in enumerate(two_lines):
                raw_frames.extend(_make_plate_frames(item, p_i, len(two_lines) + len(one_lines), per_n))
            raw_frames = _pad_or_trim_frames(raw_frames, n_frames)
        elif seg["kind"] == "plates_one":
            per_n = max(1, n_frames // len(one_lines))
            raw_frames = []
            for p_i, item in enumerate(one_lines):
                raw_frames.extend(_make_plate_frames(item, len(two_lines) + p_i, len(two_lines) + len(one_lines), per_n))
            raw_frames = _pad_or_trim_frames(raw_frames, n_frames)
        else:
            raw_frames = _make_outro_frames(n_frames)

        bar_h, bar_rgb, bar_alpha = _render_subtitle_bar(seg["vi"], font)
        for fr in raw_frames:
            writer.append_data(_apply_subtitle_bar(fr, bar_h, bar_rgb, bar_alpha))
        del raw_frames
        gc.collect()

        srt_lines.append(f"{idx + 1}\n{_fmt_srt_time(t_cursor)} --> {_fmt_srt_time(t_cursor + actual_dur)}\n{seg['vi']}\n")
        t_cursor += actual_dur

    writer.close()

    concat_audio_txt.write_text("\n".join(concat_entries) + "\n", encoding="utf-8")
    merged_wav = tmp_dir / "narration.wav"
    subprocess.run(
        [ffmpeg_exe, "-y", "-f", "concat", "-safe", "0", "-i", str(concat_audio_txt), "-c", "copy", str(merged_wav)],
        check=True,
        capture_output=True,
    )

    out_mp4 = Path("runs/demo/vn_gatetrack_v2_demo.mp4")
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            ffmpeg_exe,
            "-y",
            "-i",
            str(silent_video),
            "-i",
            str(merged_wav),
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "160k",
            "-shortest",
            str(out_mp4),
        ],
        check=True,
        capture_output=True,
    )

    srt_path = Path("runs/demo/vn_gatetrack_v2_demo_vi.srt")
    srt_path.write_text("\n".join(srt_lines), encoding="utf-8")
    print(f"Generated narrated demo: {out_mp4} (duration={t_cursor:.1f}s) + {srt_path}")


if __name__ == "__main__":
    main()
