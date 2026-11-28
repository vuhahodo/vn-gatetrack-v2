"""Build cached OCR + per-row quality datasets (.parquet) for WREG V2 fitting and ablation.

Supports adapters:
  - synthetic-smoke : generates controlled 1-line & 2-line VN plates with top-glare / clean /
                      both-glare / uniform-blur bursts (for verifying pipeline & stats offline)
  - vnlp-burst      : loads manifest referencing VNLP crop/box annotations, applies controlled bursts
  - lrlpr26         : loads 5-LR track manifest (no VN grammar applied)
  - gate-video      : loads real gate-video pass manifests with pre-extracted or live crops

Enforces:
  1. Zero identity_group overlap across splits (rejects identity leakage).
  2. n_crops_encoded <= max_ocr_calls budget per track/pass.
  3. Tracks ocr_config_hash and synthetic_burst flag cleanly.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.core.plate_fusion import VNPlateGrammar, analyze_plate_observations, normalize_plate_text
from app.core.plate_geometry import infer_plate_layout, prepare_ocr_payload, score_plate_crop


def compute_config_hash(cfg: dict[str, Any], ocr_backend: str) -> str:
    payload = json.dumps({"cfg": cfg, "ocr_backend": ocr_backend}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def vn_rec_cache_config(config: dict[str, Any], artifact: Path) -> dict[str, Any]:
    return {
        **config,
        "ocr_model_sha256": hashlib.sha256((artifact / "recognizer.pt").read_bytes()).hexdigest(),
        "ocr_metadata_sha256": hashlib.sha256((artifact / "recognizer.json").read_bytes()).hexdigest(),
    }


def _render_synthetic_vn_plate(text: str, layout: str) -> np.ndarray:
    """Render a crisp synthetic 1-line or 2-line white plate for controlled noise/glare tests."""
    if layout == "two_line":
        img = np.full((96, 136, 3), 232, dtype=np.uint8)
        cv2.rectangle(img, (2, 2), (133, 93), (30, 30, 30), 2)
        split = len(text) - 5 if len(text) >= 8 else len(text) // 2
        top_txt, bot_txt = text[:split], text[split:]
        cv2.putText(img, top_txt, (16, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (18, 18, 18), 2, cv2.LINE_AA)
        cv2.putText(img, bot_txt, (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (18, 18, 18), 2, cv2.LINE_AA)
        return img
    img = np.full((48, 220, 3), 232, dtype=np.uint8)
    cv2.rectangle(img, (2, 2), (217, 45), (30, 30, 30), 2)
    cv2.putText(img, text, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (18, 18, 18), 2, cv2.LINE_AA)
    return img


def apply_burst_degradation(
    img: np.ndarray,
    condition: str,
    rng: random.Random,
    frame_idx: int = 0,
) -> np.ndarray:
    """Apply reproducible per-frame per-row glare or uniform blur to a plate crop."""
    out = img.copy()
    h, w = out.shape[:2]
    # Small frame-to-frame micro-shift / brightness jitter so burst frames differ realistically
    if frame_idx > 0:
        dx = rng.randint(-1, 1)
        dy = rng.randint(-1, 1)
        if dx != 0 or dy != 0:
            mat = np.float32([[1.0, 0.0, float(dx)], [0.0, 1.0, float(dy)]])
            out = cv2.warpAffine(out, mat, (w, h), borderMode=cv2.BORDER_REPLICATE)
        gain = rng.uniform(0.95, 1.05)
        out = np.clip(out.astype(np.float32) * gain, 0, 255).astype(np.uint8)

    split_y = max(4, min(h - 4, h // 2))
    if condition == "top_glare":
        # Asymmetric glare & defocus across upper row with varied frame intensity
        boost = rng.randint(120, 165)
        k = rng.choice([5, 7])
        sigma = rng.uniform(1.8, 2.8)
        top_part = np.clip(out[:split_y, :].astype(np.int16) + boost, 0, 255).astype(np.uint8)
        out[:split_y, :] = cv2.GaussianBlur(top_part, (k, k), sigma)
    elif condition == "bottom_glare":
        boost = rng.randint(120, 165)
        k = rng.choice([5, 7])
        sigma = rng.uniform(1.8, 2.8)
        bot_part = np.clip(out[split_y:, :].astype(np.int16) + boost, 0, 255).astype(np.uint8)
        out[split_y:, :] = cv2.GaussianBlur(bot_part, (k, k), sigma)
    elif condition == "both_glare":
        # Compress contrast heavily before heavy blur so post-CLAHE enhancement cannot recover strokes
        scale = rng.uniform(0.06, 0.12)
        lift = rng.uniform(222.0, 236.0)
        k = rng.choice([13, 15])
        sigma = rng.uniform(4.0, 5.5)
        out = np.clip(out.astype(np.float32) * scale + lift, 0, 255).astype(np.uint8)
        out = cv2.GaussianBlur(out, (k, k), sigma)
    elif condition == "uniform_blur":
        k = rng.choice([5, 7, 9])
        sigma = rng.uniform(1.6, 2.8)
        out = cv2.GaussianBlur(out, (k, k), sigma)
    elif condition == "natural":
        return img.copy()
    return out


def _simulate_ocr_from_row_quality(
    gt_text: str,
    layout: str,
    row_quality: list[float],
    rng: random.Random,
    *,
    confusion_map: dict[str, str] | None = None,
) -> tuple[str, float]:
    """Deterministic degradation-coupled OCR simulator used ONLY for smoke/synthetic testing."""
    c_map = confusion_map or {"0": "O", "8": "B", "5": "S", "2": "Z", "1": "I", "6": "G", "D": "0", "B": "8"}
    chars = list(gt_text)
    if layout == "two_line" and len(row_quality) >= 2:
        split = len(gt_text) - 5 if len(gt_text) >= 8 else len(gt_text) // 2
        q_top, q_bot = row_quality[0], row_quality[1]
        if q_top < 0.45:
            idx = rng.randrange(0, max(1, split))
            chars[idx] = c_map.get(chars[idx], "X" if chars[idx] != "X" else "H")
        if q_bot < 0.45:
            idx = rng.randrange(split, len(chars))
            chars[idx] = c_map.get(chars[idx], "9" if chars[idx] != "9" else "3")
        eff_q = min(q_top, q_bot)
    else:
        eff_q = row_quality[0] if row_quality else 0.5
        if eff_q < 0.45 and chars:
            idx = rng.randrange(0, len(chars))
            chars[idx] = c_map.get(chars[idx], "X")
    # Confidence intentionally reflects global readability (often optimistic when bottom row looks crisp!)
    mean_q = sum(row_quality) / max(len(row_quality), 1)
    conf = min(0.97, max(0.35, 0.55 + 0.40 * mean_q + rng.uniform(-0.04, 0.04)))
    if eff_q < 0.35 and layout == "two_line":
        # Replicate real failure mode: confident OCR despite top-row glare
        conf = max(conf, 0.84)
    return "".join(chars), round(float(conf), 4)


def _make_synthetic_smoke_manifest(seed: int = 42, n_per_split: int = 60) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    letters = "ABCDEFGHKLMNPRSTUVXYZ"
    records: list[dict[str, Any]] = []
    splits = [("fit", n_per_split), ("calibration", n_per_split), ("test", n_per_split)]
    seen_ids: set[str] = set()

    for split_name, count in splits:
        for i in range(count):
            while True:
                prov = rng.randint(15, 92)
                is_two = (i % 3 != 0)
                if is_two:
                    ser = rng.choice(letters) + rng.choice(letters)
                    digits = f"{rng.randint(0, 99999):05d}"
                    plate = f"{prov}{ser}{digits}"
                    layout = "two_line"
                else:
                    ser = rng.choice(letters)
                    digits = f"{rng.randint(0, 99999):05d}"
                    plate = f"{prov}{ser}{digits}"
                    layout = "one_line"
                if plate not in seen_ids:
                    seen_ids.add(plate)
                    break

            cond_roll = i % 4
            if cond_roll == 0:
                cond = "clean"
            elif cond_roll == 1:
                cond = "top_glare"
            elif cond_roll == 2:
                cond = "uniform_blur"
            else:
                cond = "both_glare"

            readable = cond != "both_glare"
            records.append(
                {
                    "source_id": f"smoke_{split_name}_{i:04d}",
                    "identity_group": plate,
                    "split": split_name,
                    "layout": layout,
                    "gt_text": plate,
                    "readable_by_human": readable,
                    "owner_status": "assigned",
                    "condition": cond,
                    "synthetic_burst": True,
                }
            )
    return records


def check_no_identity_leakage(records: list[dict[str, Any]]) -> None:
    seen: dict[str, str] = {}
    for rec in records:
        ident = str(rec["identity_group"])
        split = str(rec["split"])
        prev = seen.get(ident)
        if prev is not None and prev != split:
            raise ValueError(f"Identity leakage detected: '{ident}' appears in both '{prev}' and '{split}'.")
        seen[ident] = split


def _load_manifest_records(manifest_path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if manifest_path.suffix.lower() == ".jsonl":
        for line in manifest_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                records.append(json.loads(line))
    else:
        df = pd.read_csv(manifest_path)
        records = df.to_dict(orient="records")
    return records


def _init_real_paddle_ocr():
    from app.core.paddle_adapter import init_paddle_ocr

    return init_paddle_ocr(lang="en", use_gpu=False)


def _run_paddle_on_image(paddle_ocr, img: np.ndarray) -> tuple[str, float]:
    from app.core.paddle_adapter import run_paddle_ocr

    return run_paddle_ocr(paddle_ocr, img)


def build_cache(
    *,
    source: str,
    manifest_path: str | Path | None,
    config: dict[str, Any],
    out_path: str | Path,
    ocr_backend: str | None = None,
) -> Path:
    rng = random.Random(int(config.get("seed", 42)))
    max_budget = int(config.get("max_ocr_calls", 5))
    backend = ocr_backend or str(config.get("ocr_backend", "paddleocr"))
    use_grammar = source != "lrlpr26"
    grammar = VNPlateGrammar.from_yaml(config.get("templates_path", "configs/traffic/vn_plate_templates.yaml")) if use_grammar else None
    soft_cfg = config.get("v1_soft_thresholds", {})

    if source == "synthetic-smoke" and manifest_path is None:
        raw_records = _make_synthetic_smoke_manifest(seed=int(config.get("seed", 42)))
    else:
        if manifest_path is None:
            raise ValueError(f"--manifest is required for source={source}")
        raw_records = _load_manifest_records(Path(manifest_path))

    check_no_identity_leakage(raw_records)

    recognize = None
    if backend == "paddleocr":
        try:
            paddle_ocr = _init_real_paddle_ocr()

            def recognize(image):
                return _run_paddle_on_image(paddle_ocr, image)
        except ImportError:
            if source == "synthetic-smoke":
                backend = "synthetic-sim"
            else:
                raise RuntimeError("paddleocr is not installed; install it or pass --ocr-backend cached/synthetic-sim.")

    if backend == "vn_plate_rec":
        from app.core.vn_plate_rec import VNPlateRecognizer

        artifact = Path(config.get("ocr_model", "models/vn_plate_rec"))
        recognize = VNPlateRecognizer(artifact, device=config.get("ocr_device", "cpu"))
        config = vn_rec_cache_config(config, artifact)

    cfg_hash = compute_config_hash(config, backend)
    rows: list[dict[str, Any]] = []

    for rec in raw_records:
        source_id = str(rec["source_id"])
        ident = str(rec["identity_group"])
        split = str(rec["split"])
        gt_text = normalize_plate_text(str(rec.get("gt_text", "")))
        readable = bool(rec.get("readable_by_human", True))
        owner_status = str(rec.get("owner_status", "assigned"))
        layout_hint = str(rec.get("layout", "one_line"))
        is_synth = bool(rec.get("synthetic_burst", source == "synthetic-smoke"))

        obs_list: list[dict[str, Any]] = []
        if "observations" in rec and isinstance(rec["observations"], list):
            obs_list = list(rec["observations"])
        elif "crop_paths" in rec and isinstance(rec["crop_paths"], list):
            for b_idx, cpath in enumerate(rec["crop_paths"][:max_budget]):
                img = cv2.imread(str(cpath))
                if img is None:
                    continue
                payload = prepare_ocr_payload(img, layout=layout_hint if layout_hint in ("one_line", "two_line") else None)
                q_whole, _ = score_plate_crop(img, float(rec.get("detector_conf", 0.9)))
                if recognize is not None:
                    t0 = time.perf_counter()
                    raw_txt, ocr_conf = recognize(payload["ocr_image"])
                    lat_ms = (time.perf_counter() - t0) * 1000.0
                else:
                    raw_txt, ocr_conf = _simulate_ocr_from_row_quality(gt_text, payload["layout"], payload["row_quality"], rng)
                    lat_ms = 0.0
                obs_list.append(
                    {
                        "frame_idx": b_idx,
                        "bin_idx": b_idx,
                        "raw_text": raw_txt,
                        "ocr_conf": ocr_conf,
                        "quality_score": q_whole,
                        "row_quality": payload["row_quality"],
                        "layout": payload["layout"],
                        "split_reliable": payload["split_reliable"],
                        "ocr_calls": 1,
                        "latency_ms": round(float(lat_ms), 3),
                    }
                )
        else:
            # Single source image (VNLP) or synthetic plate -> burst of <= max_budget crops
            base_path = rec.get("image_path")
            base_img = cv2.imread(str(base_path)) if base_path else _render_synthetic_vn_plate(gt_text or "59AB12345", layout_hint)
            if base_img is None:
                raise FileNotFoundError(f"Source crop not found: {base_path}")
            cond = str(rec.get("condition", "clean"))
            for b_idx in range(max_budget):
                degraded = apply_burst_degradation(base_img, cond, rng, frame_idx=b_idx)
                payload = prepare_ocr_payload(degraded, layout=layout_hint if layout_hint in ("one_line", "two_line") else None)
                q_whole, _ = score_plate_crop(degraded, 0.92)
                if recognize is not None:
                    t0 = time.perf_counter()
                    raw_txt, ocr_conf = recognize(payload["ocr_image"])
                    lat_ms = (time.perf_counter() - t0) * 1000.0
                else:
                    raw_txt, ocr_conf = _simulate_ocr_from_row_quality(gt_text, payload["layout"], payload["row_quality"], rng)
                    lat_ms = 0.0
                obs_list.append(
                    {
                        "frame_idx": b_idx,
                        "bin_idx": b_idx,
                        "raw_text": raw_txt,
                        "ocr_conf": ocr_conf,
                        "quality_score": q_whole,
                        "row_quality": payload["row_quality"],
                        "layout": payload["layout"],
                        "split_reliable": payload["split_reliable"],
                        "ocr_calls": 1,
                        "latency_ms": round(float(lat_ms), 3),
                    }
                )

        n_crops_encoded = len(obs_list)
        if n_crops_encoded > max_budget:
            raise ValueError(f"Record '{source_id}' exceeded budget: n_crops_encoded={n_crops_encoded} > {max_budget}")

        analysis = analyze_plate_observations(
            obs_list,
            grammar=grammar,
            use_grammar=use_grammar,
            lambda_grammar=float(soft_cfg.get("lambda_grammar", 0.25)),
            max_loss=float(soft_cfg.get("max_loss", 0.35)),
            min_margin=float(soft_cfg.get("min_margin", 0.05)),
            single_obs_min_weight=float(soft_cfg.get("single_obs_min_weight", 0.45)),
        )
        hard_reason = analysis.hard_reject_reason
        if owner_status != "assigned":
            hard_reason = owner_status

        rows.append(
            {
                "source_id": source_id,
                "identity_group": ident,
                "split": split,
                "source_type": source,
                "layout": layout_hint,
                "condition": str(rec.get("condition", "unknown")),
                "gt_text": gt_text,
                "readable_by_human": readable,
                "owner_status": owner_status,
                "synthetic_burst": is_synth,
                "use_grammar": use_grammar,
                "candidate_before_soft_gate": analysis.candidate_before_soft_gate,
                "v1_plate_text": None if owner_status != "assigned" else analysis.soft_decision.plate_text,
                "v1_status": owner_status if owner_status != "assigned" else analysis.soft_decision.plate_status,
                "best_loss": analysis.best_loss,
                "fusion_margin": analysis.decision_margin,
                "grammar_edits": analysis.grammar_edits,
                "hard_reject_reason": hard_reason,
                "n_crops_encoded": n_crops_encoded,
                "n_recognizer_forwards": sum(int(o.get("ocr_calls", 1)) for o in obs_list),
                "total_ocr_latency_ms": round(sum(float(o.get("latency_ms", 0.0)) for o in obs_list), 3),
                "ocr_backend": backend,
                "ocr_config_hash": cfg_hash,
                "observations_json": json.dumps(obs_list, ensure_ascii=False),
                "camera_id": rec.get("camera_id", "cam01"),
                "crossing_t_s": rec.get("crossing_t_s"),
                "direction": rec.get("direction", "in"),
                "bbox_json": json.dumps(rec.get("bbox", [])) if rec.get("bbox") else None,
            }
        )

    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(out_file, index=False)
    print(f"Wrote {len(rows)} cached tracks to {out_file} (source={source}, ocr={backend}, hash={cfg_hash})")
    return out_file


def main() -> None:
    parser = argparse.ArgumentParser(description="Build WREG V2 OCR cache (.parquet)")
    parser.add_argument("--source", required=True, choices=["lrlpr26", "vnlp-burst", "gate-video", "synthetic-smoke"])
    parser.add_argument("--manifest", default=None, help="Path to split manifest JSONL/CSV")
    parser.add_argument("--config", default="configs/traffic/row_gate_v2.yaml")
    parser.add_argument("--out", required=True, help="Output parquet path")
    parser.add_argument("--ocr-backend", default=None, help="Override ocr_backend (paddleocr|vn_plate_rec|synthetic-sim|cached)")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}
    build_cache(
        source=args.source,
        manifest_path=args.manifest,
        config=cfg,
        out_path=args.out,
        ocr_backend=args.ocr_backend,
    )


if __name__ == "__main__":
    main()
