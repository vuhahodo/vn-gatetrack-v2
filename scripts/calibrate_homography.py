"""Per-camera homography calibration & validation helper.

Interactive mode clicks >= 4 (recommended >= 6 across near and far field)
calibration correspondences plus optional held-out check points, optional
calibrated ground-plane ROI polygon, and gate line endpoints. Writes schema
with image_size, undistort flags, calibration_id, and check residuals.

Usage:
    python scripts/calibrate_homography.py --frame path/to/frame.jpg --camera-id cam01 --config configs/config.yaml
    python scripts/calibrate_homography.py --verify --camera-id cam01 --config configs/traffic/gate.example.yaml
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.core.homography import HomographyCalibration


def pick_points(frame, title: str) -> list[list[int]]:
    points: list[list[int]] = []

    def on_click(event, x, y, _flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append([int(x), int(y)])
            cv2.circle(frame, (x, y), 5, (0, 0, 255), -1)
            cv2.putText(frame, str(len(points)), (x + 8, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    cv2.namedWindow(title)
    cv2.setMouseCallback(title, on_click)
    while True:
        cv2.imshow(title, frame)
        if cv2.waitKey(20) & 0xFF == ord("q"):
            break
    cv2.destroyAllWindows()
    return points


def _prompt_world_points(pixel_points: list[list[int]], label: str) -> list[list[float]]:
    dst_points: list[list[float]] = []
    print(f"\nEnter real-world (x, y) in meters for each of the {len(pixel_points)} {label} points:")
    for i, p in enumerate(pixel_points):
        raw = input(f"  {label} {i + 1} (pixel {p}) -> x,y meters (e.g. 0,0): ").strip()
        x_str, y_str = raw.split(",")
        dst_points.append([float(x_str), float(y_str)])
    return dst_points


def build_calibration_record(
    *,
    calibration_id: str,
    image_size: list[int],
    src_points: list[list[int]],
    dst_points_meters: list[list[float]],
    check_src_points: list[list[int]] | None = None,
    check_dst_points_meters: list[list[float]] | None = None,
    valid_polygon_px: list[list[int]] | None = None,
    undistort: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    cfg: dict[str, Any] = {
        "calibration_id": calibration_id,
        "image_size": [int(image_size[0]), int(image_size[1])],
        "undistort": undistort or {"enabled": False},
        "src_points": [[float(p[0]), float(p[1])] for p in src_points],
        "dst_points_meters": [[float(p[0]), float(p[1])] for p in dst_points_meters],
        "check_src_points": [[float(p[0]), float(p[1])] for p in (check_src_points or [])],
        "check_dst_points_meters": [[float(p[0]), float(p[1])] for p in (check_dst_points_meters or [])],
        "valid_polygon_px": [[float(p[0]), float(p[1])] for p in (valid_polygon_px or [])] or None,
    }
    if cfg["valid_polygon_px"] is None:
        cfg.pop("valid_polygon_px")
    cal = HomographyCalibration.from_config(cfg)
    residuals = cal.evaluate_check_points()
    cfg["check_rmse_m"] = residuals["rmse_m"]
    cfg["check_max_error_m"] = residuals["max_error_m"]
    return cfg, residuals


def verify_calibration(config_path: Path, camera_id: str) -> int:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    cam_cfg = (config.get("homography") or {}).get("cameras", {}).get(camera_id)
    if not cam_cfg:
        print(f"No calibration entry found for camera '{camera_id}' in {config_path}")
        return 1
    cal = HomographyCalibration.from_config(cam_cfg)
    residuals = cal.evaluate_check_points()
    print(
        f"calibration_id={cal.calibration_id} image_size={cal.image_size} "
        f"undistort={cal.undistort_enabled} fit_points={len(cal.src_points)} "
        f"check_points={residuals['count']} check_rmse_m={residuals['rmse_m']} "
        f"check_max_error_m={residuals['max_error_m']}"
    )
    return 0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frame", help="Path to representative frame from the fixed camera")
    parser.add_argument("--camera-id", required=True, help="Camera id matching config/DB")
    parser.add_argument("--calibration-id", default=None, help="Versioned calibration identifier")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--verify", action="store_true", help="Validate existing calibration and check residuals")
    args = parser.parse_args()

    config_path = Path(args.config)
    if args.verify:
        raise SystemExit(verify_calibration(config_path, args.camera_id))

    if not args.frame:
        raise SystemExit("--frame is required unless --verify is passed.")
    frame = cv2.imread(args.frame)
    if frame is None:
        raise FileNotFoundError(f"Could not read frame: {args.frame}")

    h, w = frame.shape[:2]
    print("Step 1: Click >= 4 (prefer >= 6 near+far) ground-plane fit points, press 'q' when done.")
    src_points = pick_points(frame.copy(), "Fit points (>=4, prefer >=6), press 'q'")
    if len(src_points) < 4:
        raise SystemExit(f"Need at least 4 fit points, got {len(src_points)}.")
    dst_points = _prompt_world_points(src_points, "fit")

    print("\nStep 2 (optional): Click independent check points to measure metric residual, or press 'q' to skip.")
    check_src = pick_points(frame.copy(), "Check points (optional), press 'q'")
    check_dst = _prompt_world_points(check_src, "check") if check_src else []

    print("\nStep 3 (optional): Click valid road polygon ROI points, or press 'q' to skip.")
    valid_poly = pick_points(frame.copy(), "Valid calibrated ROI polygon (optional), press 'q'")

    cal_id = args.calibration_id or f"{args.camera_id}-v{time.strftime('%Y%m%d%H%M')}"
    cam_cfg, residuals = build_calibration_record(
        calibration_id=cal_id,
        image_size=[w, h],
        src_points=src_points,
        dst_points_meters=dst_points,
        check_src_points=check_src,
        check_dst_points_meters=check_dst,
        valid_polygon_px=valid_poly if len(valid_poly) >= 3 else None,
    )

    config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    config.setdefault("homography", {}).setdefault("cameras", {})
    config["homography"]["cameras"][args.camera_id] = cam_cfg
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")
    print(f"\nSaved calibration '{cal_id}' for '{args.camera_id}' into {config_path}")
    print(f"Independent check residuals: {residuals}")


if __name__ == "__main__":
    main()
