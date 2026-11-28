from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from app.core.traffic_types import TrackObservation


@dataclass
class PlateCandidate:
    """Detected license plate in original image coordinates with plate & per-row quality."""

    frame_idx: int
    t_source_s: float
    bbox_xyxy_px: list[float]
    detector_conf: float
    owner_track_generation: str | None = None
    owner_reason: str = "unassigned"
    crop_bgr: np.ndarray | None = None
    rectified_bgr: np.ndarray | None = None
    rectify_status: str = "not_run"  # "rectified" | "fallback" | "not_run"
    is_two_line: bool = False
    layout: str = "one_line"  # "one_line" | "two_line" | "unknown"
    split_reliable: bool = True
    row_quality: list[float] = field(default_factory=list)
    row_details: list[dict[str, float]] = field(default_factory=list)
    quality_score: float = 0.0
    quality_details: dict[str, float] | None = None


def crop_bbox_to_frame(plate_bbox_crop: list[float], crop_offset_xy: tuple[float, float]) -> list[float]:
    """Convert plate bbox detected inside a vehicle crop back to original image pixels."""
    ox, oy = crop_offset_xy
    x1, y1, x2, y2 = plate_bbox_crop
    return [float(x1 + ox), float(y1 + oy), float(x2 + ox), float(y2 + oy)]


def bbox_iou(a: list[float], b: list[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 1e-9 else 0.0


def dedup_plate_detections(detections: list[dict[str, Any]], iou_thresh: float = 0.5) -> list[dict[str, Any]]:
    """NMS deduplication for plate boxes mapped from overlapping vehicle ROIs."""
    ordered = sorted(detections, key=lambda d: float(d.get("confidence", 0.0)), reverse=True)
    kept: list[dict[str, Any]] = []
    for det in ordered:
        box = det["bbox_xyxy_px"]
        if any(bbox_iou(box, k["bbox_xyxy_px"]) >= iou_thresh for k in kept):
            continue
        kept.append(det)
    return kept


def _containment_ratio(plate_box: list[float], vehicle_box: list[float]) -> float:
    ix1, iy1 = max(plate_box[0], vehicle_box[0]), max(plate_box[1], vehicle_box[1])
    ix2, iy2 = min(plate_box[2], vehicle_box[2]), min(plate_box[3], vehicle_box[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    plate_area = max(1e-6, (plate_box[2] - plate_box[0]) * (plate_box[3] - plate_box[1]))
    return inter / plate_area


def _relative_plausibility(plate_box: list[float], vehicle_box: list[float]) -> float:
    vx1, vy1, vx2, vy2 = vehicle_box
    vw = max(1.0, vx2 - vx1)
    vh = max(1.0, vy2 - vy1)
    pcx = (plate_box[0] + plate_box[2]) / 2.0
    pcy = (plate_box[1] + plate_box[3]) / 2.0
    rel_x = (pcx - vx1) / vw
    rel_y = (pcy - vy1) / vh
    horiz_score = max(0.0, 1.0 - 2.0 * abs(rel_x - 0.5))
    vert_score = 1.0 if 0.35 <= rel_y <= 0.98 else max(0.0, 1.0 - abs(rel_y - 0.65))
    return 0.5 * horiz_score + 0.5 * vert_score


def assign_plates_to_tracks(
    plate_dets: list[dict[str, Any]],
    observations: list[TrackObservation],
    *,
    prev_plate_centers: dict[str, tuple[float, float]] | None = None,
    min_inside_ratio: float = 0.7,
    ambiguity_margin: float = 0.15,
) -> list[dict[str, Any]]:
    """Assign plates 1-to-1 to tracks in original image coords, rejecting ambiguous overlap."""
    if not plate_dets or not observations:
        return [
            {**det, "owner_track_generation": None, "owner_reason": "no_tracks"}
            for det in plate_dets
        ]

    from scipy.optimize import linear_sum_assignment

    n_plates = len(plate_dets)
    n_tracks = len(observations)
    scores = np.full((n_plates, n_tracks), -1.0, dtype=np.float64)

    for pi, pdet in enumerate(plate_dets):
        pbox = pdet["bbox_xyxy_px"]
        pcx = (pbox[0] + pbox[2]) / 2.0
        pcy = (pbox[1] + pbox[3]) / 2.0
        for ti, obs in enumerate(observations):
            inside = _containment_ratio(pbox, obs.bbox_xyxy_px)
            if inside < min_inside_ratio:
                continue
            rel = _relative_plausibility(pbox, obs.bbox_xyxy_px)
            cont_bonus = 0.0
            if prev_plate_centers and obs.track_generation in prev_plate_centers:
                px_prev, py_prev = prev_plate_centers[obs.track_generation]
                dist = float(np.hypot(pcx - px_prev, pcy - py_prev))
                diag = max(
                    1.0,
                    float(
                        np.hypot(
                            obs.bbox_xyxy_px[2] - obs.bbox_xyxy_px[0],
                            obs.bbox_xyxy_px[3] - obs.bbox_xyxy_px[1],
                        )
                    ),
                )
                cont_bonus = max(0.0, 0.25 * (1.0 - min(1.0, dist / diag)))
            scores[pi, ti] = 0.65 * inside + 0.35 * rel + cont_bonus

    ambiguous_plates: set[int] = set()
    for pi in range(n_plates):
        valid_scores = sorted((scores[pi, ti] for ti in range(n_tracks) if scores[pi, ti] >= 0.0), reverse=True)
        if len(valid_scores) >= 2 and (valid_scores[0] - valid_scores[1]) < ambiguity_margin:
            ambiguous_plates.add(pi)

    BIG_COST = 1e6
    cost = np.full((n_plates, n_tracks), BIG_COST, dtype=np.float64)
    for pi in range(n_plates):
        if pi in ambiguous_plates:
            continue
        for ti in range(n_tracks):
            if scores[pi, ti] >= 0.0:
                cost[pi, ti] = -scores[pi, ti]

    row_ind, col_ind = linear_sum_assignment(cost)
    assigned_track: dict[int, str] = {}
    for pi, ti in zip(row_ind, col_ind):
        if cost[pi, ti] < BIG_COST * 0.5:
            assigned_track[int(pi)] = observations[int(ti)].track_generation

    results: list[dict[str, Any]] = []
    for pi, pdet in enumerate(plate_dets):
        if pi in ambiguous_plates:
            results.append({**pdet, "owner_track_generation": None, "owner_reason": "ambiguous_owner"})
        elif pi in assigned_track:
            results.append({**pdet, "owner_track_generation": assigned_track[pi], "owner_reason": "assigned"})
        else:
            results.append({**pdet, "owner_track_generation": None, "owner_reason": "no_valid_owner"})
    return results


def is_likely_two_line(bbox: list[float], aspect_thresh: float = 2.1) -> bool:
    w = max(0.0, bbox[2] - bbox[0])
    h = max(1e-6, bbox[3] - bbox[1])
    return (w / h) < aspect_thresh


def infer_plate_layout(crop_or_bbox: list[float] | np.ndarray, aspect_thresh: float = 2.1) -> str:
    if isinstance(crop_or_bbox, np.ndarray):
        if crop_or_bbox.size == 0 or crop_or_bbox.shape[0] < 4 or crop_or_bbox.shape[1] < 4:
            return "unknown"
        h, w = crop_or_bbox.shape[:2]
        return "two_line" if (w / max(h, 1)) < aspect_thresh else "one_line"
    return "two_line" if is_likely_two_line(crop_or_bbox, aspect_thresh=aspect_thresh) else "one_line"


def _order_quad_points(pts: np.ndarray) -> np.ndarray:
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).reshape(-1)
    tl = pts[int(np.argmin(s))]
    br = pts[int(np.argmax(s))]
    tr = pts[int(np.argmin(diff))]
    bl = pts[int(np.argmax(diff))]
    return np.array([tl, tr, br, bl], dtype=np.float32)


def rectify_plate_crop(
    crop_bgr: np.ndarray,
    *,
    min_area_ratio: float = 0.25,
    max_area_ratio: float = 0.98,
    min_edge_px: float = 12.0,
) -> tuple[np.ndarray, list[list[float]] | None, str]:
    """Attempt quadrilateral contour rectification; return original crop + 'fallback' if unreliable."""
    if crop_bgr.size == 0 or crop_bgr.shape[0] < 12 or crop_bgr.shape[1] < 16:
        return crop_bgr, None, "fallback"

    h, w = crop_bgr.shape[:2]
    crop_area = float(h * w)
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY) if crop_bgr.ndim == 3 else crop_bgr
    blur = cv2.bilateralFilter(gray, 5, 50, 50)
    edges = cv2.Canny(blur, 40, 140)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return crop_bgr, None, "fallback"

    best_quad: np.ndarray | None = None
    best_area = 0.0
    for cnt in sorted(contours, key=cv2.contourArea, reverse=True)[:8]:
        peri = cv2.arcLength(cnt, True)
        if peri <= 0:
            continue
        approx = cv2.approxPolyDP(cnt, 0.03 * peri, True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            continue
        area = float(cv2.contourArea(approx))
        area_ratio = area / crop_area
        if not (min_area_ratio <= area_ratio <= max_area_ratio):
            continue
        ordered = _order_quad_points(approx.reshape(4, 2).astype(np.float32))
        edges_len = [float(np.linalg.norm(ordered[(i + 1) % 4] - ordered[i])) for i in range(4)]
        if min(edges_len) < min_edge_px:
            continue
        if area > best_area:
            best_area = area
            best_quad = ordered

    if best_quad is None:
        return crop_bgr, None, "fallback"

    tl, tr, br, bl = best_quad
    dst_w = int(round(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))))
    dst_h = int(round(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))))
    if dst_w < 16 or dst_h < 10:
        return crop_bgr, None, "fallback"

    dst_pts = np.array([[0, 0], [dst_w - 1, 0], [dst_w - 1, dst_h - 1], [0, dst_h - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(best_quad, dst_pts)
    warped = cv2.warpPerspective(crop_bgr, M, (dst_w, dst_h), flags=cv2.INTER_CUBIC)
    return warped, best_quad.tolist(), "rectified"


def split_two_line_with_reliability(crop: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
    """Split a 2-line plate at its horizontal ink valley and report split reliability."""
    h, w = crop.shape[:2]
    if h < 16:
        mid = max(1, h // 2)
        return crop[:mid, :], crop[mid:, :], False
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    # Ignore outer left/right 10% border frame screws/edges when locating the inter-row valley
    x_lo = int(0.10 * w) if w >= 20 else 0
    x_hi = int(0.90 * w) if w >= 20 else w
    inner = gray[:, x_lo:x_hi] if x_hi > x_lo + 4 else gray
    grad_x = np.abs(cv2.Sobel(inner, cv2.CV_32F, 1, 0, ksize=3))
    row_energy = grad_x.mean(axis=1)
    y_lo = max(2, int(0.35 * h))
    y_hi = min(h - 2, int(0.65 * h))
    if y_hi <= y_lo:
        mid = h // 2
        return crop[:mid, :], crop[mid:, :], False
    band = row_energy[y_lo:y_hi]
    valley_rel = int(np.argmin(band))
    mid = y_lo + valley_rel
    valley_val = float(band[valley_rel])
    top_peak = float(np.max(row_energy[:mid])) if mid > 0 else 0.0
    bot_peak = float(np.max(row_energy[mid:])) if mid < h else 0.0
    peak_min = min(top_peak, bot_peak)
    # Reliable split when both halves have visible stroke energy separated by a clear valley
    split_reliable = bool(peak_min >= 4.0 and valley_val <= 0.85 * peak_min)
    return crop[:mid, :], crop[mid:, :], split_reliable


def split_two_line_by_gap(crop: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Backward-compatible wrapper returning (top, bottom) halves."""
    top, bottom, _ = split_two_line_with_reliability(crop)
    return top, bottom


def score_region_quality(region_bgr: np.ndarray) -> tuple[float, dict[str, float]]:
    """Measure visual quality of a single plate or row region in [0, 1] before strip stitching."""
    if region_bgr.size == 0 or region_bgr.shape[0] < 4 or region_bgr.shape[1] < 4:
        return 0.0, {"height_px": 0.0, "sharpness_norm": 0.0, "glare_ratio": 1.0, "dark_ratio": 1.0, "exposure_score": 0.0}
    h = float(region_bgr.shape[0])
    gray = cv2.cvtColor(region_bgr, cv2.COLOR_BGR2GRAY) if region_bgr.ndim == 3 else region_bgr
    std = float(np.std(gray))
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    # Penalize both blurry gradients and washed-out / flat contrast
    sharpness_norm = min(1.0, (lap_var / max(std * std, 16.0)) / 3.0)
    contrast_score = min(1.0, std / 42.0)
    height_score = min(1.0, max(0.0, (h - 6.0) / 28.0))
    glare_ratio = float(np.mean(gray >= 245))
    dark_ratio = float(np.mean(gray <= 10))
    exposure_score = max(0.0, 1.0 - 1.8 * glare_ratio - 1.0 * dark_ratio)

    quality = 0.25 * height_score + 0.30 * sharpness_norm + 0.20 * contrast_score + 0.25 * exposure_score
    details = {
        "height_px": h,
        "height_score": round(height_score, 4),
        "sharpness_norm": round(sharpness_norm, 4),
        "contrast_score": round(contrast_score, 4),
        "glare_ratio": round(glare_ratio, 4),
        "dark_ratio": round(dark_ratio, 4),
        "exposure_score": round(exposure_score, 4),
    }
    return float(min(1.0, max(0.0, quality))), details


def build_two_line_strip(crop: np.ndarray, gap_px: int = 24) -> np.ndarray:
    """Concatenate top and bottom halves into one padded single-line strip for 1-call OCR."""
    top, bottom, _ = split_two_line_with_reliability(crop)
    if top.size == 0 or bottom.size == 0:
        return crop
    target_h = max(top.shape[0], bottom.shape[0], 48)

    def _resize_h(part: np.ndarray) -> np.ndarray:
        scale = target_h / max(1, part.shape[0])
        new_w = max(12, int(round(part.shape[1] * scale)))
        return cv2.resize(part, (new_w, target_h), interpolation=cv2.INTER_CUBIC)

    t_res = _resize_h(top)
    b_res = _resize_h(bottom)
    ch = t_res.shape[2] if t_res.ndim == 3 else 1
    if ch == 1:
        spacer = np.full((target_h, gap_px), 255, dtype=t_res.dtype)
    else:
        spacer = np.full((target_h, gap_px, ch), 255, dtype=t_res.dtype)
    return np.hstack([t_res, spacer, b_res])


def prepare_ocr_payload(
    crop_bgr: np.ndarray,
    *,
    layout: str | None = None,
    aspect_thresh: float = 2.1,
) -> dict[str, Any]:
    """Build OCR strip + per-row quality metrics BEFORE stitching/padding so row signals stay intact."""
    resolved_layout = layout if layout in ("one_line", "two_line") else infer_plate_layout(crop_bgr, aspect_thresh)
    if crop_bgr.size == 0:
        return {
            "ocr_image": crop_bgr,
            "layout": "unknown",
            "split_reliable": False,
            "row_quality": [0.0],
            "row_details": [{}],
        }

    if resolved_layout == "two_line":
        top, bottom, split_ok = split_two_line_with_reliability(crop_bgr)
        q_top, d_top = score_region_quality(top)
        q_bot, d_bot = score_region_quality(bottom)
        arranged = build_two_line_strip(crop_bgr, gap_px=24)
        row_quality = [q_top, q_bot]
        row_details = [d_top, d_bot]
    else:
        q_single, d_single = score_region_quality(crop_bgr)
        arranged = crop_bgr
        if arranged.shape[0] < 48:
            scale = 48.0 / max(1, arranged.shape[0])
            new_w = max(16, int(round(arranged.shape[1] * scale)))
            arranged = cv2.resize(arranged, (new_w, 48), interpolation=cv2.INTER_CUBIC)
        split_ok = resolved_layout == "one_line"
        row_quality = [q_single]
        row_details = [d_single]

    gray = cv2.cvtColor(arranged, cv2.COLOR_BGR2GRAY) if arranged.ndim == 3 else arranged
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    ocr_core = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
    # Add clean outer white margin after CLAHE so text detectors never clip edge-touching plate chars
    ocr_img = cv2.copyMakeBorder(ocr_core, 16, 16, 24, 24, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    return {
        "ocr_image": ocr_img,
        "layout": resolved_layout,
        "split_reliable": split_ok,
        "row_quality": row_quality,
        "row_details": row_details,
    }


def preprocess_plate_image(crop_bgr: np.ndarray, two_line: bool) -> np.ndarray:
    """Apply optional 2-line strip layout + CLAHE contrast normalization."""
    if crop_bgr.size == 0:
        return crop_bgr
    layout = "two_line" if two_line else "one_line"
    return prepare_ocr_payload(crop_bgr, layout=layout)["ocr_image"]


def score_plate_crop(crop_bgr: np.ndarray, detector_conf: float) -> tuple[float, dict[str, float]]:
    """Score whole-plate crop quality from height_px, sharpness, glare ratio, and detector_conf."""
    if crop_bgr.size == 0:
        return 0.0, {"height_px": 0.0, "sharpness_norm": 0.0, "glare_ratio": 1.0, "detector_conf": 0.0}
    h = float(crop_bgr.shape[0])
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY) if crop_bgr.ndim == 3 else crop_bgr
    std = float(np.std(gray))
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    sharpness_norm = min(1.0, (lap_var / max(std * std, 16.0)) / 3.0)
    height_score = min(1.0, max(0.0, (h - 12.0) / 48.0))
    glare_ratio = float(np.mean(gray >= 245))
    dark_ratio = float(np.mean(gray <= 10))
    exposure_score = max(0.0, 1.0 - 1.8 * glare_ratio - 1.0 * dark_ratio)
    conf_clamped = min(1.0, max(0.0, float(detector_conf)))

    quality = 0.30 * height_score + 0.30 * sharpness_norm + 0.20 * exposure_score + 0.20 * conf_clamped
    details = {
        "height_px": h,
        "height_score": round(height_score, 4),
        "sharpness_norm": round(sharpness_norm, 4),
        "glare_ratio": round(glare_ratio, 4),
        "exposure_score": round(exposure_score, 4),
        "detector_conf": round(conf_clamped, 4),
    }
    return float(min(1.0, max(0.0, quality))), details
