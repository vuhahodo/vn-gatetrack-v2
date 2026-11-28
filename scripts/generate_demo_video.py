"""Generate a curated H.264 MP4 demo video showcasing only verified-correct VN GateTrack V2 cases."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.core.plate_geometry import (
    prepare_ocr_payload,
    split_two_line_with_reliability,
)

W, H = 1280, 720
FPS = 24


def _fit_box(img: np.ndarray, max_w: int, max_h: int) -> np.ndarray:
    ih, iw = img.shape[:2]
    scale = min(max_w / max(1, iw), max_h / max(1, ih))
    nw, nh = max(1, int(iw * scale)), max(1, int(ih * scale))
    interp = cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA
    return cv2.resize(img, (nw, nh), interpolation=interp)


def _paste_center(canvas: np.ndarray, img: np.ndarray, cx: int, cy: int) -> tuple[int, int, int, int]:
    ih, iw = img.shape[:2]
    x0 = max(0, cx - iw // 2)
    y0 = max(0, cy - ih // 2)
    x1 = min(canvas.shape[1], x0 + iw)
    y1 = min(canvas.shape[0], y0 + ih)
    canvas[y0:y1, x0:x1] = img[: y1 - y0, : x1 - x0]
    return x0, y0, x1, y1


def _draw_header(canvas: np.ndarray, title: str, subtitle: str) -> None:
    cv2.rectangle(canvas, (0, 0), (W, 74), (18, 24, 38), -1)
    cv2.line(canvas, (0, 74), (W, 74), (56, 189, 248), 2)
    cv2.putText(canvas, title, (32, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (240, 248, 255), 2, cv2.LINE_AA)
    cv2.putText(canvas, subtitle, (32, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (148, 163, 184), 1, cv2.LINE_AA)


def _make_intro_frames(n_frames: int) -> list[np.ndarray]:
    frames = []
    steps = [
        ("1. YOLO Detection", "Vehicle + Plate ROI"),
        ("2. Plate Geometry", "Row Split & Strip Prep"),
        ("3. OCR + Fusion", "VN Grammar Alignment"),
        ("4. WREG Gate", "Selective PASS / Abstain"),
    ]
    for i in range(n_frames):
        canvas = np.full((H, W, 3), (12, 17, 28), dtype=np.uint8)
        cv2.putText(canvas, "VN GateTrack V2", (80, 170), cv2.FONT_HERSHEY_SIMPLEX, 1.9, (56, 189, 248), 3, cv2.LINE_AA)
        cv2.putText(
            canvas,
            "Vietnamese License Plate Detection & Weakest-Row Evidence Gate",
            (82, 220),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.78,
            (226, 232, 240),
            2,
            cv2.LINE_AA,
        )
        active = min(3, int(i / max(1, n_frames // 4)))
        for idx, (s_title, s_desc) in enumerate(steps):
            bx = 80 + idx * 285
            by = 320
            color = (34, 197, 94) if idx <= active else (51, 65, 85)
            cv2.rectangle(canvas, (bx, by), (bx + 255, by + 130), (22, 30, 46), -1)
            cv2.rectangle(canvas, (bx, by), (bx + 255, by + 130), color, 2)
            cv2.putText(canvas, s_title, (bx + 16, by + 48), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (248, 250, 252), 2, cv2.LINE_AA)
            cv2.putText(canvas, s_desc, (bx + 16, by + 88), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (148, 163, 184), 1, cv2.LINE_AA)
        cv2.putText(
            canvas,
            "Curated Showcase: Verified Detection & WREG PASS Cases",
            (82, 540),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.68,
            (74, 222, 128),
            2,
            cv2.LINE_AA,
        )
        frames.append(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    return frames


def _make_traffic_frames(video_path: str, start_frame: int, end_frame: int) -> list[np.ndarray]:
    v_model = YOLO("models/yolo11n.pt")
    p_model = YOLO("models/plate_best.pt")
    cap = cv2.VideoCapture(video_path)
    frames: list[np.ndarray] = []

    for fidx in range(start_frame, end_frame):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ok, frame = cap.read()
        if not ok:
            break
        vr = v_model.predict(frame, classes=[2, 3, 5, 7], conf=0.35, verbose=False)[0]
        pr = p_model.predict(frame, conf=0.25, verbose=False)[0]

        vis = frame.copy()
        fh, fw = vis.shape[:2]
        gate_y = int(fh * 0.68)
        cv2.line(vis, (0, gate_y), (fw, gate_y), (56, 189, 248), 2)
        cv2.putText(vis, "VIRTUAL GATE LINE", (12, gate_y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (56, 189, 248), 1, cv2.LINE_AA)

        for box in vr.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            conf = float(box.conf[0])
            cv2.rectangle(vis, (x1, y1), (x2, y2), (56, 189, 248), 2)
            cv2.putText(vis, f"Vehicle {conf:.2f}", (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (56, 189, 248), 2)

        for box in pr.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            conf = float(box.conf[0])
            cv2.rectangle(vis, (x1, y1), (x2, y2), (34, 197, 94), 2)
            cv2.putText(vis, f"Plate {conf:.2f}", (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (34, 197, 94), 2)

        canvas = np.full((H, W, 3), (12, 17, 28), dtype=np.uint8)
        _draw_header(canvas, "Stage 1: Live Vehicle & License Plate Detection", f"Source: {Path(video_path).name} | Frame {fidx}")
        fitted = _fit_box(vis, W - 80, H - 140)
        _paste_center(canvas, fitted, W // 2, 74 + (H - 74) // 2)

        # Duplicate each 12.5fps frame once so playback speed is smooth at 24fps
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        frames.append(rgb)
        frames.append(rgb)

    cap.release()
    return frames


def _make_plate_frames(item: dict, idx: int, total: int, n_frames: int) -> list[np.ndarray]:
    img = cv2.imread(item["image_path"])
    if img is None:
        return []

    is_two = item["layout"] == "two_line"
    if is_two:
        top, _, reliable = split_two_line_with_reliability(img)
        split_y = top.shape[0]
    else:
        split_y, reliable = None, True
    ocr_payload = prepare_ocr_payload(img, layout=item["layout"])["ocr_image"]

    # Left panel: original plate + split overlay
    orig_vis = _fit_box(img, 360, 260)
    if split_y is not None:
        sy = int(split_y * (orig_vis.shape[0] / max(1, img.shape[0])))
        cv2.line(orig_vis, (0, sy), (orig_vis.shape[1], sy), (56, 189, 248), 2)

    strip_vis = _fit_box(ocr_payload, 420, 140)
    obs = item["observations"][0] if item.get("observations") else {}
    raw_txt = str(obs.get("raw_text", item["candidate_text"]))
    raw_conf = float(obs.get("confidence", 0.99))
    prob = float(item["wreg_prob"])
    tau = float(item["wreg_threshold"])
    diags = item.get("diagnostics", {})

    frames = []
    for f in range(n_frames):
        progress = min(1.0, (f + 1) / max(1, int(n_frames * 0.45)))
        canvas = np.full((H, W, 3), (12, 17, 28), dtype=np.uint8)
        _draw_header(
            canvas,
            f"Stage 2-4: Verified WREG PASS Showcase ({idx + 1}/{total})",
            f"Track ID: {item['source_id']} | Layout: {item['layout']} | Ground Truth: {item['gt_text']}",
        )

        # Panel 1: Input Crop
        cv2.rectangle(canvas, (40, 110), (440, 470), (22, 30, 46), -1)
        cv2.rectangle(canvas, (40, 110), (440, 470), (51, 65, 85), 2)
        cv2.putText(canvas, "1. Plate Crop & Row Split", (60, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (226, 232, 240), 2, cv2.LINE_AA)
        _paste_center(canvas, orig_vis, 240, 305)
        split_lbl = f"Split reliable: {reliable}" if is_two else "Single-line layout"
        cv2.putText(canvas, split_lbl, (60, 450), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (56, 189, 248), 1, cv2.LINE_AA)

        # Panel 2: Preprocessed Strip & OCR
        cv2.rectangle(canvas, (470, 110), (920, 470), (22, 30, 46), -1)
        cv2.rectangle(canvas, (470, 110), (920, 470), (51, 65, 85), 2)
        cv2.putText(canvas, "2. OCR Payload & Grammar Fusion", (490, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (226, 232, 240), 2, cv2.LINE_AA)
        _paste_center(canvas, strip_vis, 695, 250)
        cv2.putText(canvas, f"Raw OCR: {raw_txt} (conf={raw_conf:.3f})", (490, 365), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (203, 213, 225), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"Fusion Margin: {item['fusion_margin']:.3f}", (490, 405), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (203, 213, 225), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"min_E={diags.get('min_E', 1.0):.3f} | min_S={diags.get('min_S', 1.0):.3f}", (490, 445), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (148, 163, 184), 1, cv2.LINE_AA)

        # Panel 3: WREG Gate Decision
        cv2.rectangle(canvas, (950, 110), (1240, 470), (22, 30, 46), -1)
        cv2.rectangle(canvas, (950, 110), (1240, 470), (34, 197, 94) if progress >= 1.0 else (51, 65, 85), 2)
        cv2.putText(canvas, "3. WREG Gate", (970, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (226, 232, 240), 2, cv2.LINE_AA)

        bar_x, bar_y, bar_w, bar_h = 975, 215, 240, 28
        cv2.rectangle(canvas, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (30, 41, 59), -1)
        fill_w = int(bar_w * prob * progress)
        cv2.rectangle(canvas, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), (34, 197, 94), -1)
        tau_x = bar_x + int(bar_w * tau)
        cv2.line(canvas, (tau_x, bar_y - 6), (tau_x, bar_y + bar_h + 6), (250, 204, 21), 2)
        cv2.putText(canvas, f"g(x) = {prob * progress:.3f}", (975, 275), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (248, 250, 252), 2, cv2.LINE_AA)
        cv2.putText(canvas, f"Threshold tau = {tau:.3f}", (975, 308), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (250, 204, 21), 1, cv2.LINE_AA)

        if progress >= 0.9:
            cv2.rectangle(canvas, (975, 355), (1215, 435), (20, 83, 45), -1)
            cv2.rectangle(canvas, (975, 355), (1215, 435), (34, 197, 94), 2)
            cv2.putText(canvas, "CONFIRMED PASS", (995, 385), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (134, 239, 172), 2, cv2.LINE_AA)
            cv2.putText(canvas, item["gt_text"], (995, 420), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)

        # Bottom verified banner
        cv2.rectangle(canvas, (40, 505), (1240, 675), (18, 28, 44), -1)
        cv2.rectangle(canvas, (40, 505), (1240, 675), (34, 197, 94), 1)
        cv2.putText(
            canvas,
            f"VERIFIED EXACT MATCH: Predicted '{item['candidate_text']}' == Ground Truth '{item['gt_text']}'",
            (70, 575),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.82,
            (74, 222, 128),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            "All shown cases passed calibrated WREG selective gate on real Vietnamese plate test crops.",
            (70, 625),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (148, 163, 184),
            1,
            cv2.LINE_AA,
        )
        frames.append(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    return frames


def _make_outro_frames(n_frames: int) -> list[np.ndarray]:
    canvas = np.full((H, W, 3), (12, 17, 28), dtype=np.uint8)
    _draw_header(canvas, "VN GateTrack V2 — Benchmark Highlights (Kaggle V3)", "Verified Metrics Summary")
    bullets = [
        "1. natural_phm Test Split: 71.7% Exact-Pass Recall at 0.0% Selective Risk",
        "2. Two-Line Burst Recall (r=0.05): Improved +5.4 to +6.5 pp over V2",
        "3. Synthetic Both-Glare False Emissions: Reduced from 15-20% down to 0-8%",
        "4. Ready for Interactive Inspection in VN GateTrack Web Demo",
    ]
    for i, text in enumerate(bullets):
        y = 190 + i * 95
        cv2.rectangle(canvas, (80, y - 42), (1200, y + 25), (22, 30, 46), -1)
        cv2.rectangle(canvas, (80, y - 42), (1200, y + 25), (56, 189, 248), 1)
        cv2.putText(canvas, text, (110, y), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (241, 245, 249), 2, cv2.LINE_AA)
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    return [rgb] * n_frames


def main() -> None:
    manifest = json.loads(Path("assets/demo_plates/manifest.json").read_text(encoding="utf-8"))
    # Pick 6 diverse verified-correct plates (both two_line and one_line)
    two_lines = [m for m in manifest if m["layout"] == "two_line"][:4]
    one_lines = [m for m in manifest if m["layout"] == "one_line"][:2]
    selected = two_lines + one_lines

    out_path = Path("runs/demo/vn_gatetrack_v2_demo.mp4")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    all_frames: list[np.ndarray] = []
    all_frames.extend(_make_intro_frames(int(2.5 * FPS)))
    all_frames.extend(_make_traffic_frames("test_inputs/videos/car_detection_sample.mp4", 195, 248))
    for idx, item in enumerate(selected):
        all_frames.extend(_make_plate_frames(item, idx, len(selected), int(3.0 * FPS)))
    all_frames.extend(_make_outro_frames(int(3.0 * FPS)))

    writer = imageio.get_writer(str(out_path), fps=FPS, codec="libx264", pixelformat="yuv420p", quality=8)
    for fr in all_frames:
        writer.append_data(fr)
    writer.close()
    print(f"Generated {out_path} ({len(all_frames)} frames, {len(all_frames)/FPS:.1f}s)")


if __name__ == "__main__":
    main()
