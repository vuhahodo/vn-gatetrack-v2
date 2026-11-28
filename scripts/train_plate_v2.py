"""Fine-tune YOLO11s on a YOLO-format Vietnamese license-plate dataset."""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--weights", default="yolo11s.pt")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--batch", type=int, choices=(8, 16), default=8)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--freeze", type=int, default=0, help="Number of initial layers to freeze")
    parser.add_argument("--project", type=Path, default=Path("runs/plate_v2"))
    parser.add_argument("--output", type=Path, default=Path("models/plate_best_v2.pt"))
    parser.add_argument("--evaluate-only", type=Path, help="Evaluate and export a saved best.pt checkpoint")
    args = parser.parse_args()

    import torch
    from ultralytics import YOLO
    from ultralytics.models.yolo.detect import DetectionTrainer
    from ultralytics.utils.torch_utils import strip_optimizer

    class PlateTrainer(DetectionTrainer):
        def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
            if mode == "train" and batch_size < args.batch:
                raise torch.cuda.OutOfMemoryError(f"Training at the requested batch={args.batch} exhausted CUDA memory")
            if mode == "val":
                batch_size = min(batch_size, args.batch)
            return super().get_dataloader(dataset_path, batch_size, rank, mode)

    if not torch.cuda.is_available():
        parser.error("CUDA is required")
    if not args.data.is_file():
        parser.error(f"Missing dataset YAML: {args.data}")

    best = args.evaluate_only
    if best is None:
        detector = YOLO(args.weights)
        detector.train(
            trainer=PlateTrainer,
            data=str(args.data.resolve()), imgsz=960, batch=args.batch, epochs=args.epochs, patience=args.patience,
            amp=True, device=0, workers=args.workers, project=str(args.project.resolve()),
            name="yolo11s", fliplr=0.0, seed=42, freeze=args.freeze,
        )
        best = Path(detector.trainer.best)
    metrics = YOLO(str(best)).val(
        data=str(args.data.resolve()), imgsz=960, batch=args.batch, device=0,
        workers=args.workers, split="test", project=str(best.parent.parent.resolve()), name="test",
    )
    report = {"split": "test", "mAP50": float(metrics.box.map50), "mAP50-95": float(metrics.box.map)}
    (best.parent.parent / "test_metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(best, args.output)
    strip_optimizer(args.output)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
