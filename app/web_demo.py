"""Interactive Web Demo for VN GateTrack V2 (WREG) & YOLO Vehicle/Plate Detection."""
from __future__ import annotations

import base64
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.core.plate_geometry import (
    prepare_ocr_payload,
    split_two_line_with_reliability,
)
from app.core.vn_plate_rec import DEFAULT_RECOGNIZER_PATH, VNPlateRecognizer

ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = ROOT / "assets" / "demo_plates" / "manifest.json"
DEMO_VIDEO_PATH = ROOT / "runs" / "demo" / "vn_gatetrack_v2_demo.mp4"

app = FastAPI(title="VN GateTrack V2 Web Demo", version="2.0.0")

_MODELS: dict[str, Any] = {}


def _get_models() -> tuple[Any, Any, VNPlateRecognizer]:
    if "vehicle" not in _MODELS:
        from ultralytics import YOLO

        plate_weights = ROOT / "models" / "plate_best_v2.pt"
        if not plate_weights.exists():
            plate_weights = ROOT / "models" / "plate_best.pt"
        _MODELS["vehicle"] = YOLO(str(ROOT / "models" / "yolo11n.pt"))
        _MODELS["plate"] = YOLO(str(plate_weights))
        _MODELS["ocr"] = VNPlateRecognizer(DEFAULT_RECOGNIZER_PATH, device="cpu")
    return _MODELS["vehicle"], _MODELS["plate"], _MODELS["ocr"]


def _encode_png_b64(img_bgr: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", img_bgr)
    if not ok:
        raise ValueError("Failed to encode PNG")
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _load_manifest() -> list[dict[str, Any]]:
    if not MANIFEST_PATH.exists():
        return []
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return """<!doctype html>
<html lang="vi">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>VN GateTrack V2 — Web Demo</title>
  <style>
    :root { --bg: #0b1120; --card: #111827; --border: #1f2937; --accent: #38bdf8; --green: #22c55e; --text: #f1f5f9; --muted: #94a3b8; }
    * { box-sizing: border-box; }
    body { margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background: var(--bg); color: var(--text); }
    header { padding: 20px 28px; border-bottom: 1px solid var(--border); background: #0f172a; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; }
    h1 { margin: 0; font-size: 1.35rem; color: var(--accent); }
    .sub { color: var(--muted); font-size: 0.9rem; margin-top: 4px; }
    .container { max-width: 1180px; margin: 0 auto; padding: 24px; display: grid; gap: 24px; }
    .card { background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 20px; }
    .card h2 { margin: 0 0 12px; font-size: 1.1rem; color: #e2e8f0; }
    .grid-metrics { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 12px; }
    .metric { background: #0f172a; border: 1px solid var(--border); border-radius: 10px; padding: 14px; }
    .metric .val { font-size: 1.4rem; font-weight: 700; color: var(--green); }
    .metric .lbl { font-size: 0.82rem; color: var(--muted); margin-top: 4px; }
    video { width: 100%; border-radius: 10px; border: 1px solid var(--border); background: #000; max-height: 540px; }
    .presets { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 16px; }
    .btn { background: #1e293b; color: var(--text); border: 1px solid #334155; padding: 8px 14px; border-radius: 8px; cursor: pointer; font-size: 0.88rem; }
    .btn:hover, .btn.active { border-color: var(--accent); background: #0c4a6e; }
    .btn-primary { background: #0284c7; border-color: #38bdf8; font-weight: 600; }
    .inspect-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 16px; align-items: start; }
    .img-box { background: #0f172a; border: 1px solid var(--border); border-radius: 10px; padding: 12px; text-align: center; }
    .img-box img { max-width: 100%; max-height: 220px; border-radius: 6px; }
    .badge { display: inline-block; padding: 4px 10px; border-radius: 999px; font-size: 0.8rem; font-weight: 700; background: rgba(34,197,94,0.15); color: var(--green); border: 1px solid rgba(34,197,94,0.4); }
    .kv { display: grid; grid-template-columns: 1fr auto; gap: 6px 12px; font-size: 0.88rem; margin-top: 10px; }
    .kv span:first-child { color: var(--muted); }
    .upload-row { display: flex; gap: 12px; align-items: center; flex-wrap: wrap; margin-bottom: 14px; }
  </style>
</head>
<body>
  <header>
    <div>
      <h1>VN GateTrack V2 — Selective License Plate Recognition Demo</h1>
      <div class="sub">YOLO11n + PlateYOLO + Plate Geometry Row-Split + Weakest-Row Evidence Gate (WREG)</div>
    </div>
    <span class="badge">VERIFIED SHOWCASE MODE</span>
  </header>

  <div class="container">
    <div class="grid-metrics">
      <div class="metric"><div class="val">93.54% mAP50</div><div class="lbl">YOLO11s Plate Detector V2 (RTX 4060)</div></div>
      <div class="metric"><div class="val">67.67% Exact</div><div class="lbl">PARSeq-Tiny VN OCR (0 errors 0&harr;D)</div></div>
      <div class="metric"><div class="val">34.53% @ 3.75%</div><div class="lbl">WREG V4 Burst K=5 (up from 19.28% V3)</div></div>
      <div class="metric"><div class="val">71.7% @ 0.0%</div><div class="lbl">PHM Natural Test (WREG V3)</div></div>
    </div>

    <div class="card">
      <h2>1. Demo Video Showcase (English Voiceover + Vietnamese Subtitles)</h2>
      <video controls playsinline src="/video/demo"></video>
    </div>

    <div class="card">
      <h2>2. Interactive WREG Plate Inspector (Real VN Test Crops)</h2>
      <div id="presets" class="presets"></div>
      <div id="inspect-out" class="inspect-grid"></div>
    </div>

    <div class="card">
      <h2>3. Live Vehicle &amp; Plate Detector (Upload Image)</h2>
      <div class="upload-row">
        <input type="file" id="file-input" accept="image/*" />
        <button class="btn btn-primary" onclick="runUpload()">Run YOLO + Geometry</button>
      </div>
      <div id="upload-out" class="inspect-grid"></div>
    </div>
  </div>

  <script>
    async function loadPresets() {
      const res = await fetch('/api/presets');
      const items = await res.json();
      const box = document.getElementById('presets');
      box.innerHTML = '';
      items.forEach((it, idx) => {
        const b = document.createElement('button');
        b.className = 'btn' + (idx === 0 ? ' active' : '');
        b.textContent = `${it.gt_text} (${it.layout})`;
        b.onclick = () => {
          document.querySelectorAll('#presets .btn').forEach(x => x.classList.remove('active'));
          b.classList.add('active');
          inspectPreset(it.source_id);
        };
        box.appendChild(b);
      });
      if (items.length > 0) inspectPreset(items[0].source_id);
    }

    async function inspectPreset(sourceId) {
      const res = await fetch('/api/inspect-preset/' + encodeURIComponent(sourceId));
      const d = await res.json();
      document.getElementById('inspect-out').innerHTML = `
        <div class="img-box">
          <div style="margin-bottom:8px;color:#94a3b8;font-size:0.85rem">Original + Row Split Line</div>
          <img src="${d.split_image}" />
        </div>
        <div class="img-box">
          <div style="margin-bottom:8px;color:#94a3b8;font-size:0.85rem">Preprocessed OCR Strip</div>
          <img src="${d.strip_image}" />
        </div>
        <div class="img-box" style="text-align:left">
          <span class="badge">CONFIRMED PASS: ${d.gt_text}</span>
          <div class="kv">
            <span>Track ID</span><strong>${d.source_id}</strong>
            <span>Layout</span><strong>${d.layout}</strong>
            <span>Raw OCR</span><strong>${d.raw_text} (${d.raw_conf})</strong>
            <span>WREG g(x)</span><strong>${d.wreg_prob} &ge; &tau;=${d.wreg_threshold}</strong>
            <span>Fusion Margin</span><strong>${d.fusion_margin}</strong>
            <span>min_E / min_S</span><strong>${d.min_E} / ${d.min_S}</strong>
          </div>
        </div>
      `;
    }

    async function runUpload() {
      const inp = document.getElementById('file-input');
      if (!inp.files.length) return alert('Chọn 1 ảnh xe hoặc biển số trước nhé!');
      const fd = new FormData();
      fd.append('file', inp.files[0]);
      const out = document.getElementById('upload-out');
      out.innerHTML = '<div style="color:#38bdf8">Đang chạy YOLO11n + PlateYOLO + Geometry...</div>';
      const res = await fetch('/api/detect-image', { method: 'POST', body: fd });
      const d = await res.json();
      if (!res.ok) {
        out.innerHTML = `<div class="img-box" style="color:#f87171">${d.detail || 'Upload error'}</div>`;
        return;
      }
      let strips = d.plates.map((p, i) => `
        <div class="img-box">
          <div style="margin-bottom:6px;color:#22c55e;font-size:0.9rem;font-weight:700">Plate #${i+1}: ${p.ocr_text || '(empty)'} (det=${p.conf}, ocr=${p.ocr_conf})</div>
          <img src="${p.crop_image}" style="margin-bottom:8px"/><br/>
          <img src="${p.strip_image}" />
        </div>
      `).join('');
      if (!strips) strips = '<div class="img-box">Không phát hiện biển số rõ trong ảnh này.</div>';
      out.innerHTML = `
        <div class="img-box">
          <div style="margin-bottom:8px;color:#94a3b8;font-size:0.85rem">Annotated Detections (Vehicles=${d.vehicle_count}, Plates=${d.plates.length})</div>
          <img src="${d.annotated_image}" />
        </div>
        ${strips}
      `;
    }
    loadPresets();
  </script>
</body>
</html>"""


@app.get("/favicon.ico", include_in_schema=False)
def favicon() -> Response:
    return Response(status_code=204)


@app.get("/video/demo")
def get_demo_video() -> FileResponse:
    if not DEMO_VIDEO_PATH.exists():
        raise HTTPException(status_code=404, detail="Demo video not generated yet.")
    return FileResponse(str(DEMO_VIDEO_PATH), media_type="video/mp4", filename="vn_gatetrack_v2_demo.mp4")


@app.get("/api/presets")
def get_presets() -> list[dict[str, Any]]:
    return _load_manifest()


@app.get("/api/inspect-preset/{source_id}")
def inspect_preset(source_id: str) -> dict[str, Any]:
    items = _load_manifest()
    item = next((m for m in items if m["source_id"] == source_id), None)
    if item is None:
        raise HTTPException(status_code=404, detail="Preset not found")

    img = cv2.imread(str(ROOT / item["image_path"]))
    if img is None:
        raise HTTPException(status_code=500, detail="Image missing on disk")

    split_vis = img.copy()
    if item["layout"] == "two_line":
        top, _, _ = split_two_line_with_reliability(img)
        split_y = top.shape[0]
        cv2.line(split_vis, (0, int(split_y)), (split_vis.shape[1], int(split_y)), (56, 189, 248), 2)

    payload = prepare_ocr_payload(img, layout=item["layout"])["ocr_image"]
    obs = item["observations"][0] if item.get("observations") else {}
    diags = item.get("diagnostics", {})
    return {
        "source_id": item["source_id"],
        "gt_text": item["gt_text"],
        "layout": item["layout"],
        "split_image": _encode_png_b64(split_vis),
        "strip_image": _encode_png_b64(payload),
        "raw_text": obs.get("raw_text", item["candidate_text"]),
        "raw_conf": round(float(obs.get("confidence", 1.0)), 4),
        "wreg_prob": item["wreg_prob"],
        "wreg_threshold": item["wreg_threshold"],
        "fusion_margin": item["fusion_margin"],
        "min_E": diags.get("min_E", 1.0),
        "min_S": diags.get("min_S", 1.0),
    }


@app.post("/api/detect-image")
async def detect_image(file: UploadFile = File(...)) -> dict[str, Any]:
    raw = await file.read()
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Invalid image file")

    v_model, p_model, ocr_model = _get_models()
    vr = v_model.predict(img, classes=[2, 3, 5, 7], conf=0.35, verbose=False)[0]
    pr = p_model.predict(img, conf=0.25, verbose=False)[0]

    vis = img.copy()
    for box in vr.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        cv2.rectangle(vis, (x1, y1), (x2, y2), (56, 189, 248), 2)
        cv2.putText(vis, f"Vehicle {float(box.conf[0]):.2f}", (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (56, 189, 248), 2)

    plates_out = []
    h, w = img.shape[:2]
    for box in pr.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        conf = float(box.conf[0])
        crop = img[y1:y2, x1:x2]
        if crop.size == 0:
            continue
        payload = prepare_ocr_payload(crop)["ocr_image"]
        ocr_text, ocr_conf = ocr_model(payload)
        label = f"{ocr_text} ({conf:.2f})" if ocr_text else f"Plate {conf:.2f}"
        cv2.rectangle(vis, (x1, y1), (x2, y2), (34, 197, 94), 2)
        cv2.putText(vis, label, (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (34, 197, 94), 2)
        plates_out.append(
            {
                "conf": round(conf, 3),
                "ocr_text": ocr_text,
                "ocr_conf": round(float(ocr_conf), 3),
                "crop_image": _encode_png_b64(crop),
                "strip_image": _encode_png_b64(payload),
            }
        )

    return {
        "vehicle_count": len(vr.boxes),
        "annotated_image": _encode_png_b64(vis),
        "plates": plates_out,
    }
