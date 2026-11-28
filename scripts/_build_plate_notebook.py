"""One-off generator for kaggle_notebook/plate_detector/train_plate_detector.ipynb."""
import json
from pathlib import Path

def code(src: str):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src.splitlines(keepends=True)}

def md(src: str):
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)}

cells = []

cells.append(md(
"""# Plate Detector Training (YOLO11n, 1-class "plate")

Train mot detector rieng, nhe (YOLO11n) chi de dinh vi hinh chu nhat bien so trong crop xe
(chay sau ByteTrack, chi kich hoat khi 1 track vua chuyen sang "violating" — xem
`app/core/anpr.py` va kien truc trong plan). Khong gop chung vao model detect xe (giu cascade
2 model rieng de nhanh + de nang cap doc lap — dung ly do da chot trong plan).

Dataset: `topkek69/vietnamese-license-plates-detection` (bien so xe Viet Nam, format YOLO,
kem san 1 pretrained detector.pt de doi chieu benchmark). Notebook tu dong doc `dataset.yaml`
cua dataset da attach, remap ve 1 class duy nhat `plate` bat ke ten class goc.
"""
))

cells.append(code(
"""# =========================
# 1. INSTALL & ENVIRONMENT CONFIG
# =========================
!pip -q install ultralytics==8.4.50

import os
os.environ["WANDB_DISABLED"] = "true"
os.environ["YOLO_VERBOSE"] = "True"
os.environ["ULTRALYTICS_VERBOSE"] = "True"
os.environ["PYTHONWARNINGS"] = "ignore"

print("Ultralytics installed and environment configured.")
"""
))

cells.append(code(
"""# =========================
# 2. GLOBAL CONFIG
# =========================
from pathlib import Path
import os, shutil, random, yaml, time, gc
from collections import Counter

INPUT_ROOT = Path("/kaggle/input")
KAGGLE_INPUT_DIRS = [d for d in INPUT_ROOT.iterdir() if d.is_dir()] if INPUT_ROOT.exists() else []

PROJECT_ROOT = Path("/kaggle/working/Final_ComputerVision")
WORK_DIR = Path("/kaggle/working/plate_train_work")
RAW_DIR = WORK_DIR / "raw_datasets"
MERGED_DATASET_DIR = WORK_DIR / "merged_plate_dataset"
RUNS_DIR = WORK_DIR / "runs"
FINAL_MODEL_DIR = PROJECT_ROOT / "final_models"
FINAL_MODEL_DIR.mkdir(parents=True, exist_ok=True)

BASE_MODEL = "yolo11n.pt"  # nhe, du nhanh vi chi chay tren crop xe (anh nho hon)
SEED = 42
random.seed(SEED)

TARGET_CLASSES = ["plate"]

STAGE1_EPOCHS = 50
STAGE1_PATIENCE = 10
BATCH_STAGE1 = 32
BATCH_STAGE2 = 16
RUN_STAGE2 = True

WORKERS = 1
CACHE = False

print("KAGGLE_INPUT_DIRS:", KAGGLE_INPUT_DIRS)
print("TARGET_CLASSES:", TARGET_CLASSES)
"""
))

cells.append(code(
"""# =========================
# 3. UTILS (giong pattern vehicle/PPE notebook)
# =========================
from pathlib import Path
from collections import Counter, defaultdict
from tqdm.auto import tqdm
import hashlib, yaml, shutil, random

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def read_yaml(path):
    with open(Path(path), "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def write_yaml(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)

def parse_names(names):
    if isinstance(names, dict):
        return [names[k] for k in sorted(names.keys(), key=lambda x: int(x))]
    if isinstance(names, list):
        return names
    return []

def file_md5(path, chunk_size=1024 * 1024):
    h = hashlib.md5()
    with open(Path(path), "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()

def collect_images(path):
    path = Path(path)
    if not path.exists():
        return []
    return [p for p in path.rglob("*") if p.suffix.lower() in IMAGE_EXTS]

def resolve_split_path(data_yaml_path, split_value):
    data_yaml_path = Path(data_yaml_path)
    data = read_yaml(data_yaml_path)
    root = Path(data.get("path", data_yaml_path.parent))
    if not root.is_absolute():
        root = data_yaml_path.parent / root
    split_path = Path(str(split_value))
    if not split_path.is_absolute():
        split_path = root / split_path
    return split_path.resolve()

def image_to_label_path(img_path):
    img_path = Path(img_path)
    parts = list(img_path.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i].lower() == "images":
            parts[i] = "labels"
            return Path(*parts).with_suffix(".txt")
    return img_path.parent.parent / "labels" / (img_path.stem + ".txt")

def read_yolo_labels(label_path, names_len=None):
    labels = []
    label_path = Path(label_path)
    if not label_path.exists():
        return labels, 0
    invalid = 0
    text = label_path.read_text(encoding="utf-8").strip()
    if not text:
        return labels, invalid
    for line in text.splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            invalid += 1
            continue
        try:
            cls = int(float(parts[0]))
            x, y, w, h = map(float, parts[1:5])
        except Exception:
            invalid += 1
            continue
        if names_len is not None and not (0 <= cls < names_len):
            invalid += 1
            continue
        if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
            invalid += 1
            continue
        labels.append((cls, x, y, w, h, parts[1:]))
    return labels, invalid
"""
))

cells.append(code(
"""# =========================
# 4. TIM + CHUAN HOA DATASET(S) DA ATTACH -> 1 CLASS "plate"
# =========================
if RAW_DIR.exists():
    shutil.rmtree(RAW_DIR)
RAW_DIR.mkdir(parents=True, exist_ok=True)

yaml_candidates = []
for input_dir in KAGGLE_INPUT_DIRS:
    yaml_candidates.extend(sorted(set(input_dir.rglob("data.yaml")) | set(input_dir.rglob("dataset.yaml"))))

print("Found yaml candidates:", yaml_candidates)

DATASET_SOURCES = []
for idx, original_yaml in enumerate(yaml_candidates):
    dataset_id = f"ds{idx}_{original_yaml.parent.name[:40].replace(' ', '_').replace('-', '_')}"
    data = read_yaml(original_yaml)
    names = parse_names(data.get("names", []))
    dataset_root = original_yaml.parent

    if not (dataset_root / "train" / "images").exists():
        print(f"SKIP {dataset_id}: khong co train/images tai {dataset_root}")
        continue

    valid_key = "valid" if (dataset_root / "valid" / "images").exists() else "val"
    has_val = (dataset_root / valid_key / "images").exists()
    test_value = "test/images" if (dataset_root / "test" / "images").exists() else (f"{valid_key}/images" if has_val else "train/images")

    # Bat ke dataset co bao nhieu class goc, coi TAT CA class la "plate" (dataset chi phuc vu ANPR)
    mapping = {i: 0 for i in range(len(names))}

    print(f"\\n--- {dataset_id} ---  root={dataset_root}  source_names={names} -> mapped toan bo ve 'plate'")

    fixed_yaml = RAW_DIR / f"{dataset_id}_fixed.yaml"
    write_yaml(fixed_yaml, {
        "path": str(dataset_root.resolve()),
        "train": "train/images",
        "val": f"{valid_key}/images" if has_val else "train/images",
        "test": test_value,
        "nc": len(names),
        "names": names,
    })
    DATASET_SOURCES.append({"id": dataset_id, "yaml": fixed_yaml, "root": dataset_root, "names": names, "mapping": mapping, "has_val": has_val})

assert len(DATASET_SOURCES) >= 1, "Khong tim thay dataset YOLO hop le nao trong /kaggle/input."
"""
))

cells.append(code(
"""# =========================
# 5. MERGE VE 1 CLASS "plate"
# =========================
if MERGED_DATASET_DIR.exists():
    shutil.rmtree(MERGED_DATASET_DIR)
for split in ["train", "val", "test"]:
    (MERGED_DATASET_DIR / split / "images").mkdir(parents=True, exist_ok=True)
    (MERGED_DATASET_DIR / split / "labels").mkdir(parents=True, exist_ok=True)

seen_hashes = set()
merge_stats = defaultdict(lambda: {"images": 0, "backgrounds": 0, "boxes": 0})

def split_name_from_key(key):
    if key == "train":
        return "train"
    if key in ["val", "valid"]:
        return "val"
    if key == "test":
        return "test"
    return None

for src in DATASET_SOURCES:
    data_yaml = Path(src["yaml"])
    data = read_yaml(data_yaml)
    names = src["names"]

    used_out_splits = set()
    for split_key in ["train", "val", "valid", "test"]:
        if split_key not in data or data.get(split_key) in [None, ""]:
            continue
        out_split = split_name_from_key(split_key)
        if out_split is None or out_split in used_out_splits:
            continue
        used_out_splits.add(out_split)

        split_path = resolve_split_path(data_yaml, data[split_key])
        images = collect_images(split_path)
        print(f"{src['id']} {split_key} -> {out_split}: {len(images)} images")

        out_img_dir = MERGED_DATASET_DIR / out_split / "images"
        out_lab_dir = MERGED_DATASET_DIR / out_split / "labels"

        n_failed = 0
        for img_path in tqdm(images, desc=f"{src['id']} {out_split}"):
            # Mot vai file trong dataset public co the loi/truncated - khong de 1 file
            # xau lam crash ca loop (va mat toan bo tien do da xu ly truoc do).
            try:
                lab = image_to_label_path(img_path)
                labels, invalid = read_yolo_labels(lab, names_len=len(names))
                new_lines = [" ".join(["0"] + list(rest)) for (cls, x, y, w, h, rest) in labels]

                h_md5 = file_md5(img_path)
                if h_md5 in seen_hashes:
                    continue
                seen_hashes.add(h_md5)

                safe_src = "".join(ch if ch.isalnum() else "_" for ch in src["id"])[:40]
                new_name = f"{safe_src}_{h_md5[:10]}{img_path.suffix.lower()}"
                shutil.copy2(img_path, out_img_dir / new_name)
                (out_lab_dir / (Path(new_name).stem + ".txt")).write_text("\\n".join(new_lines), encoding="utf-8")

                merge_stats[out_split]["images"] += 1
                merge_stats[out_split]["boxes"] += len(new_lines)
                if not new_lines:
                    merge_stats[out_split]["backgrounds"] += 1
            except Exception as exc:
                n_failed += 1
                print(f"  [skip] {img_path.name}: {type(exc).__name__}: {exc}")
        if n_failed:
            print(f"{src['id']} {out_split}: skipped {n_failed} unreadable/broken files")

# Neu khong co split val rieng, tach 10% tu train
if merge_stats["val"]["images"] == 0 and merge_stats["train"]["images"] > 0:
    train_imgs = sorted((MERGED_DATASET_DIR / "train" / "images").glob("*"))
    random.shuffle(train_imgs)
    n_val = max(1, int(0.1 * len(train_imgs)))
    for img_path in train_imgs[:n_val]:
        lab_path = MERGED_DATASET_DIR / "train" / "labels" / (img_path.stem + ".txt")
        shutil.move(str(img_path), MERGED_DATASET_DIR / "val" / "images" / img_path.name)
        if lab_path.exists():
            shutil.move(str(lab_path), MERGED_DATASET_DIR / "val" / "labels" / lab_path.name)
    print(f"Da tach {n_val} anh tu train sang val (dataset khong co val rieng).")

MERGED_DATA_YAML = MERGED_DATASET_DIR / "data.yaml"
has_test = len(collect_images(MERGED_DATASET_DIR / "test" / "images")) > 0
write_yaml(MERGED_DATA_YAML, {
    "path": str(MERGED_DATASET_DIR),
    "train": "train/images",
    "val": "val/images",
    "test": "test/images" if has_test else "val/images",
    "nc": 1,
    "names": ["plate"],
})

print("\\nMERGED_DATA_YAML:", MERGED_DATA_YAML)
print(MERGED_DATA_YAML.read_text(encoding="utf-8"))
print("\\nMERGE STATS:", dict(merge_stats))
"""
))

cells.append(code(
"""# =========================
# 6. GPU CHECK
# =========================
import gc
import torch

gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()

device = 0 if torch.cuda.is_available() else "cpu"
print("GPU available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
"""
))

cells.append(code(
"""# =========================
# 7. TRAIN STAGE 1 - imgsz 640
# =========================
import time
from pathlib import Path
from ultralytics import YOLO

STAGE1_NAME = f"plate_stage1_{time.strftime('%Y%m%d_%H%M%S')}"

model = YOLO(BASE_MODEL)
results1 = model.train(
    data=str(MERGED_DATA_YAML),
    project=str(RUNS_DIR),
    name=STAGE1_NAME,
    exist_ok=True,
    device=device,
    seed=SEED,
    epochs=STAGE1_EPOCHS,
    patience=STAGE1_PATIENCE,
    batch=BATCH_STAGE1,
    workers=WORKERS,
    cache=CACHE,
    imgsz=640,
    optimizer="AdamW",
    lr0=0.001,
    lrf=0.01,
    weight_decay=0.0005,
    warmup_epochs=3.0,
    box=7.5,
    cls=0.5,
    dfl=1.5,
    mosaic=0.3,
    mixup=0.0,
    copy_paste=0.0,
    close_mosaic=6,
    hsv_h=0.010,
    hsv_s=0.30,
    hsv_v=0.20,
    degrees=2.0,
    translate=0.05,
    scale=0.30,
    shear=0.0,
    perspective=0.0002,
    fliplr=0.0,  # KHONG lat ngang bien so (chu/so se bi dao nguoc, sai ngu nghia)
    flipud=0.0,
    pretrained=True,
    amp=True,
    cos_lr=True,
    plots=True,
    verbose=True,
    save_period=1,
    val=True,
)

STAGE1_DIR = Path(results1.save_dir)
STAGE1_BEST = STAGE1_DIR / "weights" / "best.pt"
STAGE1_LAST = STAGE1_DIR / "weights" / "last.pt"
if not STAGE1_BEST.exists() and STAGE1_LAST.exists():
    STAGE1_BEST = STAGE1_LAST
print("STAGE1_BEST:", STAGE1_BEST)
"""
))

cells.append(code(
"""# =========================
# 7.1 VALIDATE STAGE 1
# =========================
from ultralytics import YOLO

model_val = YOLO(str(STAGE1_BEST))
metrics1 = model_val.val(data=str(MERGED_DATA_YAML), imgsz=640, batch=BATCH_STAGE1, device=device, plots=True, verbose=True)
box = metrics1.box
stage1_eval = {"name": "stage1", "path": str(STAGE1_BEST), "precision": float(box.mp), "recall": float(box.mr), "mAP50": float(box.map50), "mAP50_95": float(box.map)}
print("STAGE1 EVAL:", stage1_eval)
"""
))

cells.append(code(
"""# =========================
# 8. STAGE 2 REFINE 960 (bien so la vat the nho, huong loi tu res cao hon)
# =========================
import time
from pathlib import Path
from ultralytics import YOLO

stage2_eval = None
if RUN_STAGE2:
    STAGE2_NAME = f"plate_stage2_refine960_{time.strftime('%Y%m%d_%H%M%S')}"
    model2 = YOLO(str(STAGE1_BEST))
    results2 = model2.train(
        data=str(MERGED_DATA_YAML),
        project=str(RUNS_DIR),
        name=STAGE2_NAME,
        exist_ok=True,
        device=device,
        seed=SEED,
        epochs=10,
        patience=4,
        batch=BATCH_STAGE2,
        workers=WORKERS,
        cache=CACHE,
        imgsz=960,
        optimizer="AdamW",
        lr0=0.00005,
        lrf=0.01,
        weight_decay=0.0005,
        warmup_epochs=1.0,
        box=7.5,
        cls=0.45,
        dfl=1.5,
        mosaic=0.0,
        mixup=0.0,
        copy_paste=0.0,
        close_mosaic=1,
        hsv_h=0.005,
        hsv_s=0.15,
        hsv_v=0.10,
        degrees=1.0,
        translate=0.03,
        scale=0.15,
        shear=0.0,
        perspective=0.0001,
        fliplr=0.0,
        flipud=0.0,
        pretrained=True,
        amp=True,
        cos_lr=True,
        plots=True,
        verbose=True,
        save_period=1,
        val=True,
    )
    STAGE2_DIR = Path(results2.save_dir)
    STAGE2_BEST = STAGE2_DIR / "weights" / "best.pt"
    STAGE2_LAST = STAGE2_DIR / "weights" / "last.pt"
    if not STAGE2_BEST.exists() and STAGE2_LAST.exists():
        STAGE2_BEST = STAGE2_LAST

    model_val2 = YOLO(str(STAGE2_BEST))
    metrics2 = model_val2.val(data=str(MERGED_DATA_YAML), imgsz=960, batch=BATCH_STAGE2, device=device, plots=True, verbose=True)
    box = metrics2.box
    stage2_eval = {"name": "stage2", "path": str(STAGE2_BEST), "precision": float(box.mp), "recall": float(box.mr), "mAP50": float(box.map50), "mAP50_95": float(box.map)}
    print("STAGE2 EVAL:", stage2_eval)
else:
    STAGE2_BEST = STAGE1_BEST
"""
))

cells.append(code(
"""# =========================
# 9. SELECT BEST + SAVE FINAL MODEL
# =========================
from pathlib import Path
import shutil, time

evals = [e for e in [stage1_eval, stage2_eval] if e is not None]
best_eval = sorted(evals, key=lambda x: (x["mAP50_95"], x["mAP50"]), reverse=True)[0]

SELECTED_MODEL = Path(best_eval["path"])
FINAL_MODEL_PATH = FINAL_MODEL_DIR / "plate_best.pt"
VERSIONED_MODEL_PATH = FINAL_MODEL_DIR / f"plate_{best_eval['name']}_{time.strftime('%Y%m%d_%H%M%S')}.pt"

shutil.copy2(SELECTED_MODEL, FINAL_MODEL_PATH)
shutil.copy2(SELECTED_MODEL, VERSIONED_MODEL_PATH)

print("BEST EVAL:", best_eval)
print("Saved final plate detector to:", FINAL_MODEL_PATH)
"""
))

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

out_path = Path(__file__).resolve().parent.parent / "kaggle_notebook" / "plate_detector" / "train_plate_detector.ipynb"
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps(notebook, indent=1, ensure_ascii=False), encoding="utf-8")
print("Wrote", out_path)
