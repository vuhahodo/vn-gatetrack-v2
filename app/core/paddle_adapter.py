"""Shared PaddleOCR v2/v3 compatibility adapter for VN GateTrack and cache builder."""
from __future__ import annotations

import os
from typing import Any

import cv2
import numpy as np


def init_paddle_ocr(lang: str = "en", use_gpu: bool = False) -> Any:
    """Initialize lightweight PaddleOCR safely across 2.x and 3.x API signatures."""
    os.environ.setdefault("DISABLE_MODEL_SOURCE_CHECK", "True")
    os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
    os.environ.setdefault("FLAGS_use_mkldnn", "0")
    os.environ.setdefault("PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT", "0")
    from paddleocr import PaddleOCR

    dev = "gpu:0" if use_gpu else "cpu"
    candidate_kwargs: list[dict[str, Any]] = [
        # PaddleOCR 3.x lightweight mobile models without slow document unwarping or oneDNN PIR bug
        {
            "lang": lang,
            "ocr_version": "PP-OCRv4",
            "use_doc_orientation_classify": False,
            "use_doc_unwarping": False,
            "use_textline_orientation": False,
            "enable_mkldnn": False,
            "device": dev,
        },
        {
            "lang": lang,
            "ocr_version": "PP-OCRv4",
            "use_doc_orientation_classify": False,
            "use_doc_unwarping": False,
            "use_textline_orientation": False,
            "device": dev,
        },
        {
            "lang": lang,
            "use_doc_orientation_classify": False,
            "use_doc_unwarping": False,
            "use_textline_orientation": False,
            "enable_mkldnn": False,
            "device": dev,
        },
        {
            "lang": lang,
            "use_doc_orientation_classify": False,
            "use_doc_unwarping": False,
            "use_textline_orientation": False,
            "device": dev,
        },
        {
            "lang": lang,
            "use_textline_orientation": False,
        },
        # PaddleOCR 2.x signatures
        {"use_angle_cls": False, "lang": lang, "show_log": False, "use_gpu": use_gpu},
        {"use_angle_cls": False, "lang": lang, "show_log": False},
        {"lang": lang},
    ]
    last_exc: Exception | None = None
    for kwargs in candidate_kwargs:
        try:
            return PaddleOCR(**kwargs)
        except (TypeError, ValueError) as exc:
            last_exc = exc
            continue
    raise RuntimeError(f"Failed to initialize PaddleOCR with known signatures: {last_exc}")


def _extract_left_x(poly: Any, fallback_idx: int) -> float:
    """Return minimum x-coordinate of a polygon/box for deterministic left-to-right joining."""
    if poly is None:
        return float(fallback_idx)
    try:
        xs = [float(pt[0]) for pt in poly]
        if xs:
            return min(xs)
    except (TypeError, ValueError, IndexError):
        pass
    try:
        return float(poly[0])
    except (TypeError, ValueError, IndexError):
        return float(fallback_idx)


def _extract_v3_mapping(first: Any) -> dict[str, Any] | None:
    """Unwrap PaddleOCR 3.x OCRResult / dict cleanly."""
    if isinstance(first, dict):
        return first.get("res", first) if "rec_texts" not in first and isinstance(first.get("res"), dict) else first
    if hasattr(first, "get"):
        if first.get("rec_texts") is not None:
            return first
        inner = first.get("res")
        if isinstance(inner, dict):
            return inner
    if hasattr(first, "json") and isinstance(getattr(first, "json"), dict):
        j = first.json
        return j.get("res", j) if isinstance(j.get("res"), dict) else j
    if hasattr(first, "rec_texts"):
        return {
            "rec_texts": getattr(first, "rec_texts", []),
            "rec_scores": getattr(first, "rec_scores", []),
            "rec_polys": getattr(first, "rec_polys", None),
            "dt_polys": getattr(first, "dt_polys", None),
        }
    return None


def run_paddle_ocr(paddle_ocr: Any, img: np.ndarray) -> tuple[str, float]:
    """Run 1 PaddleOCR forward pass and return left-to-right joined `(text, mean_conf)`."""
    if img is None or img.size == 0:
        return "", 0.0
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    # Prefer v3 `.predict(img)` when available; otherwise use v2 `.ocr(img, cls=False)`
    res: Any = None
    if hasattr(paddle_ocr, "predict"):
        res = paddle_ocr.predict(img)
    elif hasattr(paddle_ocr, "ocr"):
        try:
            res = paddle_ocr.ocr(img, cls=False)
        except TypeError:
            res = paddle_ocr.ocr(img)
    else:
        raise AttributeError("PaddleOCR object exposes neither 'predict' nor 'ocr'.")

    if not res:
        return "", 0.0

    first = res[0]
    if not first:
        return "", 0.0

    # PaddleOCR 3.x dict / OCRResult format
    v3_map = _extract_v3_mapping(first)
    if v3_map is not None and v3_map.get("rec_texts") is not None:
        rec_texts = list(v3_map.get("rec_texts") or [])
        rec_scores = list(v3_map.get("rec_scores") or [])
        polys = list(v3_map.get("rec_polys") or v3_map.get("dt_polys") or [None] * len(rec_texts))
        items: list[tuple[float, str, float]] = []
        for idx, txt in enumerate(rec_texts):
            score = float(rec_scores[idx]) if idx < len(rec_scores) else 0.0
            poly = polys[idx] if idx < len(polys) else None
            items.append((_extract_left_x(poly, idx), str(txt), score))
        if not items:
            return "", 0.0
        items.sort(key=lambda it: it[0])
        joined = "".join(it[1] for it in items).upper().replace(" ", "")
        mean_conf = float(sum(it[2] for it in items) / len(items))
        return joined, mean_conf

    # PaddleOCR 2.x list of [poly, (text, conf)]
    items_v2: list[tuple[float, str, float]] = []
    for idx, line in enumerate(first):
        if not line or len(line) < 2:
            continue
        poly = line[0]
        rec = line[1]
        txt = str(rec[0]) if len(rec) >= 1 else ""
        conf = float(rec[1]) if len(rec) >= 2 else 0.0
        items_v2.append((_extract_left_x(poly, idx), txt, conf))

    if not items_v2:
        return "", 0.0
    items_v2.sort(key=lambda it: it[0])
    joined_v2 = "".join(it[1] for it in items_v2).upper().replace(" ", "")
    mean_conf_v2 = float(sum(it[2] for it in items_v2) / len(items_v2))
    return joined_v2, mean_conf_v2
