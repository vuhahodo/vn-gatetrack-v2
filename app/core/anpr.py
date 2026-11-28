from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from app.core.plate_fusion import (
    PassPlateBuffer,
    VNPlateGrammar,
    analyze_plate_observations,
)
from app.core.plate_geometry import (
    PlateCandidate,
    assign_plates_to_tracks,
    crop_bbox_to_frame,
    dedup_plate_detections,
    is_likely_two_line,
    prepare_ocr_payload,
    rectify_plate_crop,
    score_plate_crop,
)
from app.core.row_evidence_gate import decide, extract_features, load_gate_artifact
from app.core.traffic_types import FramePacket, PlateDecision, TrackObservation


class PlateDetector:
    """Dedicated 1-class YOLO plate detector running inside vehicle ROIs."""

    def __init__(self, config: dict[str, Any]):
        anpr_cfg = config.get("anpr", {})
        self.model_path = Path(anpr_cfg.get("plate_detector_path", "models/plate_best.pt"))
        self.input_size = int(anpr_cfg.get("plate_detector_input_size", 640))
        self.conf = float(anpr_cfg.get("plate_detector_conf", 0.35))
        self.model = None
        self._load_model()

    def _load_model(self) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError("Missing dependency: install ultralytics with `pip install -r requirements.txt`.") from exc
        if not self.model_path.exists():
            raise FileNotFoundError(f"Plate detector not found: {self.model_path}")
        self.model = YOLO(str(self.model_path))

    def detect(self, vehicle_crop: np.ndarray) -> list[dict[str, Any]]:
        if vehicle_crop is None or vehicle_crop.size == 0:
            return []
        result = self.model.predict(
            source=vehicle_crop, imgsz=self.input_size, conf=self.conf, verbose=False
        )[0]
        plates: list[dict[str, Any]] = []
        if result.boxes is None:
            return plates
        for box in result.boxes:
            plates.append(
                {
                    "bbox": [float(v) for v in box.xyxy[0].tolist()],
                    "confidence": float(box.conf[0]),
                }
            )
        return plates


def preprocess_plate_crop(crop: np.ndarray) -> np.ndarray:
    """CLAHE contrast normalization helper kept for direct unit/legacy compatibility."""
    if crop.size == 0:
        return crop
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray)


def split_two_line_plate(crop: np.ndarray) -> list[np.ndarray]:
    """Split a 2-line plate crop into top and bottom halves."""
    from app.core.plate_geometry import split_two_line_by_gap

    top, bottom = split_two_line_by_gap(crop)
    return [top, bottom]


class PlateRecognizer:
    """OCR adapter supporting PaddleOCR, injected callables (for tests/replay), and budget tracking."""

    def __init__(self, config: dict[str, Any], ocr_callable: Callable[[np.ndarray], tuple[str, float]] | None = None):
        anpr_cfg = config.get("anpr", {})
        self.backend = "callable" if ocr_callable is not None else str(anpr_cfg.get("ocr_backend", "paddleocr"))
        self._ocr_callable = ocr_callable
        self._paddle_ocr = None
        self.available = True
        self.unavailable_reason: str | None = None

        if self.backend == "callable":
            pass
        elif self.backend == "paddleocr":
            self._init_paddleocr()
        elif self.backend == "vn_plate_rec":
            from app.core.vn_plate_rec import DEFAULT_RECOGNIZER_PATH, VNPlateRecognizer

            self._ocr_callable = VNPlateRecognizer(
                anpr_cfg.get("ocr_model", DEFAULT_RECOGNIZER_PATH),
                device=anpr_cfg.get("ocr_device", "cpu"),
            )
        elif self.backend == "crnn":
            raise NotImplementedError(
                "crnn backend not trained yet — deferred beyond V1 until VN plate dataset is benchmarked."
            )
        elif self.backend == "none":
            self.available = False
            self.unavailable_reason = "ocr_disabled"
        else:
            raise ValueError(f"Unknown anpr.ocr_backend: {self.backend}")

    def _init_paddleocr(self) -> None:
        from app.core.paddle_adapter import init_paddle_ocr

        try:
            self._paddle_ocr = init_paddle_ocr(lang="en", use_gpu=False)
        except ImportError:
            self.available = False
            self.unavailable_reason = "paddleocr_not_installed"

    def read(self, plate_image: np.ndarray) -> dict[str, Any]:
        """Run 1 OCR invocation returning {'plate_text': str, 'confidence': float, 'ocr_calls': 1}."""
        if not self.available:
            return {"plate_text": "", "confidence": 0.0, "ocr_calls": 0, "error": self.unavailable_reason}
        if self._ocr_callable is not None:
            text, conf = self._ocr_callable(plate_image)
            return {"plate_text": str(text), "confidence": float(conf), "ocr_calls": 1}
        return self._read_paddleocr(plate_image)

    def _read_paddleocr(self, plate_crop: np.ndarray) -> dict[str, Any]:
        from app.core.paddle_adapter import run_paddle_ocr

        assert self._paddle_ocr is not None
        plate_text, avg_conf = run_paddle_ocr(self._paddle_ocr, plate_crop)
        return {"plate_text": plate_text, "confidence": avg_conf, "ocr_calls": 1}


class PlateReader:
    """End-to-end VN ANPR coordinator: ROI detect -> dedup/assign -> buffer -> V1/WREG gated fusion."""

    def __init__(
        self,
        config: dict[str, Any],
        *,
        detector: Any | None = None,
        recognizer: PlateRecognizer | None = None,
        grammar: VNPlateGrammar | None = None,
    ):
        anpr_cfg = config.get("anpr", {})
        self.config = config
        self.detector = detector if detector is not None else PlateDetector(config)
        self.recognizer = recognizer if recognizer is not None else PlateRecognizer(config)
        tpl_path = anpr_cfg.get("templates_path")
        self.grammar = grammar if grammar is not None else (
            VNPlateGrammar.from_yaml(tpl_path) if tpl_path else VNPlateGrammar.from_yaml()
        )
        self.max_ocr_calls = int(anpr_cfg.get("max_ocr_calls_per_pass", 5))
        self.roi_padding_ratio = float(anpr_cfg.get("vehicle_padding_ratio", 0.15))
        self.dedup_iou = float(anpr_cfg.get("dedup_iou_threshold", 0.5))
        self.min_inside_ratio = float(anpr_cfg.get("min_owner_inside_ratio", 0.7))
        self.ambiguity_margin = float(anpr_cfg.get("owner_ambiguity_margin", 0.15))
        self.lambda_grammar = float(anpr_cfg.get("lambda_grammar", 0.25))
        self.max_loss = float(anpr_cfg.get("max_fusion_loss", 0.35))
        self.min_margin = float(anpr_cfg.get("min_fusion_margin", 0.05))
        self.gate_variant = str(anpr_cfg.get("gate_variant", "v1"))
        self.gate_artifact: dict[str, Any] | None = None
        if self.gate_variant != "v1":
            art_path = anpr_cfg.get("gate_artifact_path")
            if not art_path:
                raise ValueError(f"anpr.gate_variant='{self.gate_variant}' requires anpr.gate_artifact_path.")
            self.gate_artifact = load_gate_artifact(art_path)

        self.buffer = PassPlateBuffer(
            pre_window_s=float(anpr_cfg.get("pre_window_s", 1.0)),
            post_window_s=float(anpr_cfg.get("post_window_s", 0.5)),
            max_buffer_size=int(anpr_cfg.get("max_buffer_size", 30)),
            max_ocr_calls=self.max_ocr_calls,
        )
        self._prev_plate_centers: dict[str, tuple[float, float]] = {}

    def _crop_with_offset(self, frame: np.ndarray, bbox: list[float]) -> tuple[np.ndarray, tuple[int, int]]:
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = bbox
        bw, bh = x2 - x1, y2 - y1
        cx1 = max(0, int(x1 - bw * self.roi_padding_ratio))
        cy1 = max(0, int(y1 - bh * self.roi_padding_ratio))
        cx2 = min(w, int(x2 + bw * self.roi_padding_ratio))
        cy2 = min(h, int(y2 + bh * self.roi_padding_ratio))
        return frame[cy1:cy2, cx1:cx2], (cx1, cy1)

    def observe_frame(
        self, packet: FramePacket, observations: list[TrackObservation]
    ) -> dict[str, list[PlateCandidate]]:
        """Detect plates in vehicle ROIs, deduplicate in original frame, assign 1-to-1, and buffer."""
        if packet.image is None or not observations:
            return {}
        if packet.discontinuity:
            self.reset()

        frame = packet.image
        img_h, img_w = frame.shape[:2]
        raw_frame_plates: list[dict[str, Any]] = []
        for obs in observations:
            crop, (ox, oy) = self._crop_with_offset(frame, obs.bbox_xyxy_px)
            if crop.size == 0:
                continue
            for pdet in self.detector.detect(crop):
                fbox = crop_bbox_to_frame(pdet["bbox"], (ox, oy))
                fbox = [max(0.0, fbox[0]), max(0.0, fbox[1]), min(float(img_w), fbox[2]), min(float(img_h), fbox[3])]
                if fbox[2] <= fbox[0] or fbox[3] <= fbox[1]:
                    continue
                raw_frame_plates.append({"bbox_xyxy_px": fbox, "confidence": float(pdet["confidence"])})

        deduped = dedup_plate_detections(raw_frame_plates, iou_thresh=self.dedup_iou)
        assigned = assign_plates_to_tracks(
            deduped,
            observations,
            prev_plate_centers=self._prev_plate_centers,
            min_inside_ratio=self.min_inside_ratio,
            ambiguity_margin=self.ambiguity_margin,
        )

        by_track: dict[str, list[PlateCandidate]] = {}
        for item in assigned:
            fbox = item["bbox_xyxy_px"]
            x1, y1, x2, y2 = [int(round(v)) for v in fbox]
            pcrop = frame[max(0, y1) : min(img_h, y2), max(0, x1) : min(img_w, x2)]
            if pcrop.size == 0:
                continue
            rectified, _quad, rect_status = rectify_plate_crop(pcrop)
            two_line = is_likely_two_line(fbox)
            payload = prepare_ocr_payload(rectified, layout="two_line" if two_line else "one_line")
            q_score, q_details = score_plate_crop(rectified, item["confidence"])
            cand = PlateCandidate(
                frame_idx=packet.frame_idx,
                t_source_s=packet.t_source_s,
                bbox_xyxy_px=fbox,
                detector_conf=float(item["confidence"]),
                owner_track_generation=item["owner_track_generation"],
                owner_reason=item["owner_reason"],
                crop_bgr=pcrop,
                rectified_bgr=rectified,
                rectify_status=rect_status,
                is_two_line=two_line,
                layout=payload["layout"],
                split_reliable=bool(payload["split_reliable"]),
                row_quality=list(payload["row_quality"]),
                row_details=list(payload["row_details"]),
                quality_score=q_score,
                quality_details=q_details,
            )
            owner = item["owner_track_generation"]
            if owner is not None and item["owner_reason"] == "assigned":
                self._prev_plate_centers[owner] = ((fbox[0] + fbox[2]) / 2.0, (fbox[1] + fbox[3]) / 2.0)
                self.buffer.add_candidate(owner, cand)
                by_track.setdefault(owner, []).append(cand)
            elif item["owner_reason"] == "ambiguous_owner":
                by_track.setdefault("__ambiguous__", []).append(cand)
        return by_track

    def finalize_pass(
        self, track_generation: str, crossing_t_s: float, *, had_ambiguous_owner: bool = False
    ) -> PlateDecision:
        """Select <= max_ocr_calls crops from time bins, run OCR within budget, and apply V1 or WREG gate."""
        selected = self.buffer.select_for_pass(track_generation, crossing_t_s)
        if not selected:
            status = "ambiguous_owner" if had_ambiguous_owner else "no_plate_detected"
            return PlateDecision(plate_status=status, ocr_calls=0)

        if not self.recognizer.available:
            return PlateDecision(
                plate_status="ocr_unavailable",
                ocr_calls=0,
                evidence_frame_ids=[c.frame_idx for c in selected],
            )

        ocr_obs: list[dict[str, Any]] = []
        calls_used = 0
        for bin_idx, cand in enumerate(selected):
            if calls_used >= self.max_ocr_calls:
                break
            src_img = cand.rectified_bgr if cand.rectified_bgr is not None else cand.crop_bgr
            assert src_img is not None
            payload = prepare_ocr_payload(src_img, layout=cand.layout)
            res = self.recognizer.read(payload["ocr_image"])
            step_calls = int(res.get("ocr_calls", 1))
            calls_used += step_calls
            ocr_obs.append(
                {
                    "frame_idx": cand.frame_idx,
                    "bin_idx": bin_idx,
                    "t_source_s": cand.t_source_s,
                    "raw_text": res.get("plate_text", ""),
                    "ocr_conf": float(res.get("confidence", 0.0)),
                    "quality_score": cand.quality_score,
                    "row_quality": cand.row_quality or payload["row_quality"],
                    "layout": payload["layout"],
                    "split_reliable": bool(cand.split_reliable if cand.row_quality else payload["split_reliable"]),
                    "rectify_status": cand.rectify_status,
                    "is_two_line": payload["layout"] == "two_line",
                    "ocr_calls": step_calls,
                }
            )
            if calls_used >= self.max_ocr_calls:
                break

        analysis = analyze_plate_observations(
            ocr_obs,
            grammar=self.grammar,
            lambda_grammar=self.lambda_grammar,
            max_loss=self.max_loss,
            min_margin=self.min_margin,
        )
        if self.gate_variant == "v1":
            return analysis.soft_decision

        feats, diag = extract_features(analysis, ocr_obs, variant=self.gate_variant, max_budget_k=self.max_ocr_calls)
        gdec = decide(
            feats,
            self.gate_artifact,
            variant=self.gate_variant,
            candidate=analysis.candidate_before_soft_gate,
            hard_reject_reason=analysis.hard_reject_reason,
            diagnostics=diag,
        )
        return PlateDecision(
            plate_text=gdec.plate_text,
            raw_consensus=analysis.candidate_before_soft_gate,
            plate_status=gdec.plate_status,
            plate_confidence=round(gdec.probability, 4),
            decision_margin=round(analysis.decision_margin, 4),
            ocr_calls=calls_used,
            evidence_frame_ids=[c.frame_idx for c in selected[: len(ocr_obs)]],
            raw_observations=ocr_obs,
        )

    def forget_track(self, track_generation: str) -> None:
        self.buffer.clear_track(track_generation)
        self._prev_plate_centers.pop(track_generation, None)

    def reset(self) -> None:
        self.buffer.clear_all()
        self._prev_plate_centers.clear()

    def read(self, vehicle_crop: np.ndarray) -> dict[str, Any] | None:
        """Single-crop backward-compatible interface using rectification + 2-line strip."""
        plates = self.detector.detect(vehicle_crop)
        if not plates:
            return None
        best = max(plates, key=lambda p: p["confidence"])
        x1, y1, x2, y2 = [int(v) for v in best["bbox"]]
        plate_crop = vehicle_crop[max(0, y1) : y2, max(0, x1) : x2]
        if plate_crop.size == 0:
            return None
        rectified, _quad, rect_status = rectify_plate_crop(plate_crop)
        two_line = is_likely_two_line(best["bbox"])
        payload = prepare_ocr_payload(rectified, layout="two_line" if two_line else "one_line")
        ocr_res = self.recognizer.read(payload["ocr_image"])
        return {
            "plate_text": ocr_res["plate_text"],
            "plate_confidence": ocr_res["confidence"],
            "plate_bbox": best["bbox"],
            "plate_detector_confidence": best["confidence"],
            "rectify_status": rect_status,
            "layout": payload["layout"],
            "split_reliable": payload["split_reliable"],
            "row_quality": payload["row_quality"],
        }
