"""One-off generator for kaggle_notebook/vehicle_detector/train_vehicle_detector.ipynb.
Run once locally to (re)build the notebook JSON, then delete or keep for future edits.
"""
import json
from pathlib import Path

def code(src: str):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": src.splitlines(keepends=True),
    }

def md(src: str):
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)}

cells = []

cells.append(md(
"""# Vehicle Detector Training (YOLO11, 2-stage) — Traffic Violation + ANPR project

Đào tạo detector xe (`motorbike, car, truck, bus`) theo đúng pattern 2-stage (imgsz 640 -> fine-tune 960)
đã dùng trong `final-computervision.ipynb` (PPE project), tái sử dụng cho pipeline mới:
Vehicle Detector -> ByteTrack -> Violation Logic -> ANPR -> Telegram Alert.

Dataset chính: `mohammadsadeqasghari/bdd100k-5class-yolov5` (BDD100K, 5 lớp: bus/car/motor/person/truck,
full-scene, export 416x416 letterboxed). Có thể attach thêm dataset khác (vd Vietnam-specific) —
notebook tự phát hiện mọi dataset gắn vào và merge theo class alias, giống PPE notebook.

Lưu ý trung thực (ghi vào báo cáo): BDD100K là dữ liệu lái xe ở Mỹ, xe máy (`motor`) là lớp hiếm nhất
trong dataset gốc — ngược với thực tế giao thông Việt Nam (xe máy áp đảo). Notebook oversample lớp
`motorbike` khi train để giảm mất cân bằng, nhưng nên bổ sung dataset Việt Nam ở Pha 2 để mAP theo
lớp motorbike đáng tin cậy hơn cho narrative "VN-specific"."""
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
# 2. GLOBAL CONFIG (KAGGLE VERSION)
# =========================
from pathlib import Path
import os, shutil, random, zipfile, json, yaml, time, gc, hashlib
from collections import Counter, defaultdict

# Tự phát hiện mọi dataset đã attach vào notebook dưới /kaggle/input
INPUT_ROOT = Path("/kaggle/input")
KAGGLE_INPUT_DIRS = [d for d in INPUT_ROOT.iterdir() if d.is_dir()] if INPUT_ROOT.exists() else []

PROJECT_ROOT = Path("/kaggle/working/Final_ComputerVision")
WORK_DIR = Path("/kaggle/working/vehicle_train_work")

RAW_DIR = WORK_DIR / "raw_datasets"
MERGED_DATASET_DIR = WORK_DIR / "merged_vehicle_dataset"
RUNS_DIR = WORK_DIR / "runs"

FINAL_MODEL_DIR = PROJECT_ROOT / "final_models"
FINAL_MODEL_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_PROFILE = "balanced"  # fast / balanced / strong

BASE_MODEL = "yolo11s.pt"
SEED = 42
random.seed(SEED)

PROFILES = {
    "fast": {
        "max_train_images_total": 8000, "max_val_images_total": 1200, "max_test_images_total": 1200,
        "stage1_epochs": 30, "stage1_patience": 6, "batch_stage1": 16, "batch_stage2": 8,
    },
    "balanced": {
        "max_train_images_total": 14000, "max_val_images_total": 2000, "max_test_images_total": 2000,
        "stage1_epochs": 50, "stage1_patience": 10, "batch_stage1": 16, "batch_stage2": 8,
    },
    "strong": {
        "max_train_images_total": 20000, "max_val_images_total": 3000, "max_test_images_total": 3000,
        "stage1_epochs": 60, "stage1_patience": 12, "batch_stage1": 16, "batch_stage2": 8,
    },
}
CFG = PROFILES[TRAIN_PROFILE]

TARGET_CLASSES = ["motorbike", "car", "truck", "bus"]

WORKERS = 1
CACHE = False

print("PROJECT_ROOT:", PROJECT_ROOT)
print("WORK_DIR:", WORK_DIR)
print("KAGGLE_INPUT_DIRS:", KAGGLE_INPUT_DIRS)
print("TARGET_CLASSES:", TARGET_CLASSES)
"""
))

cells.append(code(
"""# =========================
# 3. UTILS
# =========================
from pathlib import Path
from collections import Counter, defaultdict
from tqdm.auto import tqdm
import hashlib
import yaml
import shutil
import random

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def read_yaml(path):
    path = Path(path)
    with open(path, "r", encoding="utf-8") as f:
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

def normalize_name(s):
    return (
        str(s).strip().lower()
        .replace("-", "_")
        .replace(" ", "_")
        .replace("/", "_")
        .replace("(", "")
        .replace(")", "")
        .replace(".", "")
        .replace(",", "")
    )

def file_md5(path, chunk_size=1024 * 1024):
    path = Path(path)
    h = hashlib.md5()
    with open(path, "rb") as f:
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
    if path.is_file():
        with open(path, "r", encoding="utf-8") as f:
            return [Path(line.strip()) for line in f if line.strip()]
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

def audit_dataset(data_yaml_path, title="DATASET"):
    data_yaml_path = Path(data_yaml_path)
    data = read_yaml(data_yaml_path)
    names = parse_names(data.get("names", []))
    print("\\n" + "=" * 90)
    print(title)
    print("YAML:", data_yaml_path)
    print("Names:", names)
    report = {}
    for split in ["train", "val", "valid", "test"]:
        if split not in data or data.get(split) in [None, ""]:
            continue
        split_path = resolve_split_path(data_yaml_path, data[split])
        images = collect_images(split_path)
        counter = Counter()
        bg = 0
        missing = 0
        invalid = 0
        for img in images:
            lab = image_to_label_path(img)
            labels, inv = read_yolo_labels(lab, names_len=len(names))
            invalid += inv
            if not lab.exists():
                missing += 1
            if len(labels) == 0:
                bg += 1
            for cls, *_ in labels:
                counter[names[cls]] += 1
        report[split] = {
            "images": len(images),
            "backgrounds": bg,
            "missing_labels": missing,
            "invalid_lines": invalid,
            "instances": dict(counter),
        }
        print(split, report[split])
    return report
"""
))

cells.append(code(
"""# =========================
# 4. CLASS MAPPING (vehicle-specific aliases)
# =========================
CLASS_ALIASES = {
    "motorbike": [
        "motorbike", "motorcycle", "motor", "motobike", "moto",
        "motor_bike", "motor-bike", "bike_motor", "xe_may",
    ],
    "car": ["car", "sedan", "automobile", "suv", "van", "auto"],
    "truck": ["truck", "pickup", "pickup_truck", "lorry", "semi_truck", "delivery_truck"],
    "bus": ["bus", "coach", "minibus"],
}

# Các lớp không thuộc phạm vi (người đi bộ, xe đạp, biển báo...) — bỏ qua, không coi là lỗi mapping
IGNORE_SOURCE_CLASSES = [
    "person", "people", "pedestrian", "rider", "bicycle", "bike",
    "traffic_light", "traffic light", "traffic_sign", "stop_sign",
    "train", "trailer", "other_vehicle", "other_person",
]

def build_optional_mapping(source_names, target_classes=TARGET_CLASSES, aliases=CLASS_ALIASES):
    mapping = {}
    unmapped = []
    ignored = []

    alias_lookup = {}
    for target_name in target_classes:
        alias_set = {normalize_name(target_name)}
        for a in aliases.get(target_name, []):
            alias_set.add(normalize_name(a))
        alias_lookup[target_name] = alias_set

    ignored_set = set(normalize_name(x) for x in IGNORE_SOURCE_CLASSES)

    for src_id, src_name in enumerate(source_names):
        norm_src = normalize_name(src_name)
        matched_target = None
        for target_name, alias_set in alias_lookup.items():
            if norm_src in alias_set:
                matched_target = target_name
                break
        if matched_target is not None:
            mapping[src_id] = target_classes.index(matched_target)
        elif norm_src in ignored_set:
            ignored.append(src_name)
        else:
            unmapped.append(src_name)

    print("Source names:", source_names)
    print("Mapping source_id -> target_id:", mapping)
    for src_id, target_id in mapping.items():
        print(f"  {src_id}: {source_names[src_id]} -> {target_classes[target_id]}")
    if unmapped:
        print("Unmapped classes (check CLASS_ALIASES if this looks wrong):", unmapped)
    if ignored:
        print("Ignored classes (expected, out of scope):", ignored)

    return mapping, unmapped, ignored
"""
))

cells.append(code(
"""# =========================
# 5. PROCESS KAGGLE INPUT DATASETS
# =========================
from pathlib import Path
import shutil

DATASET_SOURCES = []

if RAW_DIR.exists():
    shutil.rmtree(RAW_DIR)
RAW_DIR.mkdir(parents=True, exist_ok=True)

# Duyệt sâu để tìm mọi data.yaml bên trong các dataset đã attach (không chỉ 1 cấp thư mục)
yaml_candidates = []
for input_dir in KAGGLE_INPUT_DIRS:
    yaml_candidates.extend(sorted(set(input_dir.rglob("data.yaml"))))

print("Found data.yaml candidates:", yaml_candidates)

for idx, original_yaml in enumerate(yaml_candidates):
    dataset_id = f"ds{idx}_{original_yaml.parent.name[:45].replace(' ', '_').replace('-', '_')}"
    data = read_yaml(original_yaml)
    names = parse_names(data.get("names", []))
    dataset_root = original_yaml.parent

    if not (dataset_root / "train" / "images").exists():
        print(f"SKIP {dataset_id}: no train/images under {dataset_root}")
        continue

    valid_key = "valid" if (dataset_root / "valid" / "images").exists() else "val"
    test_value = "test/images" if (dataset_root / "test" / "images").exists() else f"{valid_key}/images"

    fixed_yaml = RAW_DIR / f"{dataset_id}_fixed.yaml"
    fixed = {
        "path": str(dataset_root.resolve()),
        "train": "train/images",
        "val": f"{valid_key}/images",
        "test": test_value,
        "nc": len(names),
        "names": names,
    }
    write_yaml(fixed_yaml, fixed)

    print(f"\\n--- Processed: {dataset_id} ---")
    print("Root:", dataset_root)
    print("Classes:", names)

    audit_dataset(fixed_yaml, title=f"RAW AUDIT {dataset_id}")

    DATASET_SOURCES.append({"id": dataset_id, "yaml": fixed_yaml, "root": dataset_root, "names": names})

assert len(DATASET_SOURCES) >= 1, "Không tìm thấy dataset YOLO hợp lệ nào trong /kaggle/input — kiểm tra lại dataset đã attach."
"""
))

cells.append(code(
"""# =========================
# 6. MERGE + REMAP DATASETS SAFELY
# =========================
if MERGED_DATASET_DIR.exists():
    shutil.rmtree(MERGED_DATASET_DIR)

for split in ["train", "val", "test"]:
    (MERGED_DATASET_DIR / split / "images").mkdir(parents=True, exist_ok=True)
    (MERGED_DATASET_DIR / split / "labels").mkdir(parents=True, exist_ok=True)

MAX_TRAIN_TOTAL = CFG["max_train_images_total"]
MAX_VAL_TOTAL = CFG["max_val_images_total"]
MAX_TEST_TOTAL = CFG["max_test_images_total"]

# motorbike la lop trong tam cho narrative VN-specific va thuong la lop hiem nhat trong dataset
# lai xe phuong Tay (nguoc voi thuc te giao thong VN) -> oversample khi train de giam mat can bang.
PRIORITY_CLASS_NAMES = ["motorbike"]
PRIORITY_CLASS_IDS = {TARGET_CLASSES.index(c) for c in PRIORITY_CLASS_NAMES if c in TARGET_CLASSES}
OVERSAMPLE_CLASS_WEIGHTS = {"motorbike": 3}

print("TARGET_CLASSES:", TARGET_CLASSES)
print("PRIORITY_CLASS_IDS:", PRIORITY_CLASS_IDS)
print("MAX_TRAIN_TOTAL:", MAX_TRAIN_TOTAL)

seen_hashes = set()
all_items_by_split = defaultdict(list)
merge_stats = defaultdict(lambda: {
    "images": 0, "backgrounds": 0, "instances": Counter(),
    "skipped_no_target": 0, "duplicates": 0, "invalid_lines": 0,
})

def remap_label_lines(label_path, source_names, mapping):
    labels, invalid = read_yolo_labels(label_path, names_len=len(source_names))
    new_lines, class_ids = [], []
    original_had_labels = len(labels) > 0
    for cls, x, y, w, h, rest in labels:
        if cls not in mapping:
            continue
        new_cls = mapping[cls]
        new_lines.append(" ".join([str(new_cls)] + rest))
        class_ids.append(new_cls)
    return new_lines, original_had_labels, class_ids, invalid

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
    source_names = src["names"]

    print("\\n" + "=" * 90)
    print("PROCESS DATASET:", src["id"])
    print("Source names:", source_names)

    mapping, unmapped, ignored = build_optional_mapping(source_names)
    if not mapping:
        print("SKIP dataset because no mapped classes:", src["id"])
        continue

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
        print(f"Scanning {src['id']} {split_key} -> {out_split}: {len(images)} images")

        for img_path in tqdm(images, desc=f"Scan {src['id']} {out_split}"):
            img_path = Path(img_path)
            lab = image_to_label_path(img_path)
            new_lines, original_had_labels, class_ids, invalid = remap_label_lines(lab, source_names, mapping)
            merge_stats[out_split]["invalid_lines"] += invalid
            if original_had_labels and len(new_lines) == 0:
                merge_stats[out_split]["skipped_no_target"] += 1
                continue
            priority = sum(1 for c in class_ids if c in PRIORITY_CLASS_IDS)
            all_items_by_split[out_split].append({
                "src_id": src["id"], "img": img_path, "lines": new_lines,
                "class_ids": class_ids, "priority": priority,
            })

def sample_items(items, max_n, split):
    if max_n is None or len(items) <= max_n:
        return items
    if split == "train":
        items_sorted = sorted(items, key=lambda x: (x["priority"], random.random()), reverse=True)
        selected = items_sorted[:max_n]
        random.shuffle(selected)
        return selected
    random.shuffle(items)
    return items[:max_n]

selected_by_split = {
    "train": sample_items(all_items_by_split["train"], MAX_TRAIN_TOTAL, "train"),
    "val": sample_items(all_items_by_split["val"], MAX_VAL_TOTAL, "val"),
    "test": sample_items(all_items_by_split["test"], MAX_TEST_TOTAL, "test"),
}
print("\\nSelected item counts:", {k: len(v) for k, v in selected_by_split.items()})

for split, items in selected_by_split.items():
    out_img_dir = MERGED_DATASET_DIR / split / "images"
    out_lab_dir = MERGED_DATASET_DIR / split / "labels"

    for item in tqdm(items, desc=f"Copy {split}"):
        img_path = Path(item["img"])
        h = file_md5(img_path)
        if h in seen_hashes:
            merge_stats[split]["duplicates"] += 1
            continue
        seen_hashes.add(h)

        safe_src = "".join(ch if ch.isalnum() else "_" for ch in item["src_id"])[:45]
        base_name = f"{safe_src}_{h[:10]}"

        repeat = 1
        if split == "train" and item["class_ids"]:
            repeat = max(OVERSAMPLE_CLASS_WEIGHTS.get(TARGET_CLASSES[c], 1) for c in item["class_ids"])

        for r in range(repeat):
            suffix = "" if r == 0 else f"_os{r}"
            new_name = f"{base_name}{suffix}{img_path.suffix.lower()}"
            dst_img = out_img_dir / new_name
            dst_lab = out_lab_dir / (Path(new_name).stem + ".txt")
            shutil.copy2(img_path, dst_img)
            dst_lab.write_text("\\n".join(item["lines"]), encoding="utf-8")

            merge_stats[split]["images"] += 1
            if len(item["lines"]) == 0:
                merge_stats[split]["backgrounds"] += 1
            for c in item["class_ids"]:
                merge_stats[split]["instances"][TARGET_CLASSES[c]] += 1

MERGED_DATA_YAML = MERGED_DATASET_DIR / "data.yaml"
write_yaml(MERGED_DATA_YAML, {
    "path": str(MERGED_DATASET_DIR),
    "train": "train/images",
    "val": "val/images",
    "test": "test/images" if len(collect_images(MERGED_DATASET_DIR / "test" / "images")) > 0 else "val/images",
    "nc": len(TARGET_CLASSES),
    "names": TARGET_CLASSES,
})

print("\\nMERGED_DATA_YAML:", MERGED_DATA_YAML)
print(MERGED_DATA_YAML.read_text(encoding="utf-8"))

print("\\nMERGE STATS:")
for split, st in merge_stats.items():
    printable = dict(st)
    printable["instances"] = dict(printable["instances"])
    print(split, printable)

merged_report = audit_dataset(MERGED_DATA_YAML, title="MERGED DATASET AUDIT")

train_instances = merged_report.get("train", {}).get("instances", {})
print("\\nTRAIN CLASS COUNTS (kiem tra mat can bang lop truoc khi train):")
for cls in TARGET_CLASSES:
    print(cls, train_instances.get(cls, 0))

missing = [cls for cls in TARGET_CLASSES if train_instances.get(cls, 0) == 0]
if missing:
    print("\\nWARNING: cac lop nay khong co box nao trong train:", missing)
    print("Kiem tra lai CLASS_ALIASES hoac attach them dataset co lop nay, roi chay lai Cell 5-6.")
else:
    print("\\nTat ca target classes deu co du lieu train. San sang huan luyen.")
"""
))

cells.append(code(
"""# =========================
# 6.9 REDUCE TRAINING LAG
# =========================
import os
import gc
import torch

os.environ["WANDB_DISABLED"] = "true"
os.environ["YOLO_VERBOSE"] = "True"
os.environ["ULTRALYTICS_VERBOSE"] = "True"
os.environ["PYTHONWARNINGS"] = "ignore"

gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()

print("GPU available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
"""
))

cells.append(code(
"""# =========================
# 7. TRAIN STAGE 1 - imgsz 640
# =========================
import gc
import time
import torch
from pathlib import Path
from ultralytics import YOLO

gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()

device = 0 if torch.cuda.is_available() else "cpu"

STAGE1_NAME = f"vehicle_stage1_{TRAIN_PROFILE}_{time.strftime('%Y%m%d_%H%M%S')}"
STAGE1_EPOCHS = CFG["stage1_epochs"]

STAGE1_CONFIG = dict(
    epochs=STAGE1_EPOCHS,
    imgsz=640,
    optimizer="AdamW",
    lr0=0.0007,
    lrf=0.01,
    weight_decay=0.0005,
    patience=CFG["stage1_patience"],
    warmup_epochs=3.0,
    warmup_momentum=0.8,
    warmup_bias_lr=0.08,
    box=7.5,
    cls=0.6,
    dfl=1.5,
    mosaic=0.35,
    mixup=0.05,
    copy_paste=0.10,
    close_mosaic=8,
)

print("========== TRAIN STAGE 1 ==========")
print("TRAIN_PROFILE:", TRAIN_PROFILE)
print("BASE_MODEL:", BASE_MODEL)
print("MERGED_DATA_YAML:", MERGED_DATA_YAML)
print("EPOCHS:", STAGE1_EPOCHS)

model = YOLO(BASE_MODEL)

results1 = model.train(
    data=str(MERGED_DATA_YAML),
    project=str(RUNS_DIR),
    name=STAGE1_NAME,
    exist_ok=True,
    device=device,
    seed=SEED,
    batch=CFG["batch_stage1"],
    workers=WORKERS,
    cache=CACHE,
    pretrained=True,
    amp=True,
    cos_lr=True,
    plots=True,
    verbose=True,
    save_period=1,
    val=True,
    hsv_h=0.010,
    hsv_s=0.25,
    hsv_v=0.16,
    degrees=1.0,
    translate=0.06,
    scale=0.30,
    shear=0.0,
    perspective=0.0,
    fliplr=0.50,
    flipud=0.0,
    **STAGE1_CONFIG,
)

STAGE1_DIR = Path(results1.save_dir)
STAGE1_BEST = STAGE1_DIR / "weights" / "best.pt"
STAGE1_LAST = STAGE1_DIR / "weights" / "last.pt"
if not STAGE1_BEST.exists() and STAGE1_LAST.exists():
    STAGE1_BEST = STAGE1_LAST

print("\\n========== STAGE 1 DONE ==========")
print("STAGE1_DIR:", STAGE1_DIR)
print("STAGE1_BEST:", STAGE1_BEST)
"""
))

cells.append(code(
"""# =========================
# 7.1 VALIDATE STAGE 1 ONCE
# =========================
from ultralytics import YOLO
import gc
import torch

gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()

model_val = YOLO(str(STAGE1_BEST))

metrics_stage1 = model_val.val(
    data=str(MERGED_DATA_YAML),
    imgsz=640,
    batch=CFG["batch_stage1"],
    device=device,
    plots=True,
    verbose=True,
)

box = metrics_stage1.box
stage1_eval = {
    "name": "stage1",
    "path": str(STAGE1_BEST),
    "precision": float(box.mp),
    "recall": float(box.mr),
    "mAP50": float(box.map50),
    "mAP50_95": float(box.map),
}
print("STAGE1 EVAL:", stage1_eval)
print("Per-class mAP50-95 (kiem tra mat can bang, dac biet lop motorbike):")
for i, cls_name in enumerate(TARGET_CLASSES):
    try:
        print(" ", cls_name, float(box.ap_class_index[i]) if hasattr(box, "ap_class_index") else "-", float(box.maps[i]))
    except Exception as e:
        print(" ", cls_name, "n/a", e)
"""
))

cells.append(code(
"""# =========================
# 8. OPTIONAL STAGE 2 REFINE 960
# =========================
RUN_STAGE2 = True

if RUN_STAGE2:
    import gc
    import time
    import torch
    from pathlib import Path
    from ultralytics import YOLO

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    STAGE2_NAME = f"vehicle_stage2_refine960_{TRAIN_PROFILE}_{time.strftime('%Y%m%d_%H%M%S')}"
    STAGE2_CONFIG = dict(
        epochs=8,
        imgsz=960,
        optimizer="AdamW",
        lr0=0.00005,
        lrf=0.01,
        weight_decay=0.0005,
        patience=4,
        warmup_epochs=1.0,
        box=7.5,
        cls=0.55,
        dfl=1.5,
        mosaic=0.0,
        mixup=0.0,
        copy_paste=0.0,
        close_mosaic=1,
    )

    print("========== TRAIN STAGE 2 REFINE 960 ==========")
    print("CONFIG:", STAGE2_CONFIG)

    model2 = YOLO(str(STAGE1_BEST))
    results2 = model2.train(
        data=str(MERGED_DATA_YAML),
        project=str(RUNS_DIR),
        name=STAGE2_NAME,
        exist_ok=True,
        device=device,
        seed=SEED,
        batch=CFG["batch_stage2"],
        workers=WORKERS,
        cache=CACHE,
        pretrained=True,
        amp=True,
        cos_lr=True,
        plots=True,
        verbose=True,
        save_period=1,
        val=True,
        hsv_h=0.005,
        hsv_s=0.12,
        hsv_v=0.09,
        degrees=0.5,
        translate=0.03,
        scale=0.15,
        shear=0.0,
        perspective=0.0,
        fliplr=0.50,
        flipud=0.0,
        **STAGE2_CONFIG,
    )

    STAGE2_DIR = Path(results2.save_dir)
    STAGE2_BEST = STAGE2_DIR / "weights" / "best.pt"
    STAGE2_LAST = STAGE2_DIR / "weights" / "last.pt"
    if not STAGE2_BEST.exists() and STAGE2_LAST.exists():
        STAGE2_BEST = STAGE2_LAST
else:
    STAGE2_DIR = STAGE1_DIR
    STAGE2_BEST = STAGE1_BEST
    STAGE2_LAST = STAGE1_LAST

print("STAGE2_DIR:", STAGE2_DIR)
print("STAGE2_BEST:", STAGE2_BEST)
"""
))

cells.append(code(
"""# =========================
# 8.1 VALIDATE STAGE 2 ONCE
# =========================
from ultralytics import YOLO
import gc
import torch

stage2_eval = None
if RUN_STAGE2:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    model_val2 = YOLO(str(STAGE2_BEST))
    metrics_stage2 = model_val2.val(
        data=str(MERGED_DATA_YAML),
        imgsz=960,
        batch=CFG["batch_stage2"],
        device=device,
        plots=True,
        verbose=True,
    )

    box = metrics_stage2.box
    stage2_eval = {
        "name": "stage2",
        "path": str(STAGE2_BEST),
        "precision": float(box.mp),
        "recall": float(box.mr),
        "mAP50": float(box.map50),
        "mAP50_95": float(box.map),
    }
    print("STAGE2 EVAL:", stage2_eval)
"""
))

cells.append(code(
"""# =========================
# 9. SELECT BEST + SAVE FINAL MODEL
# =========================
from pathlib import Path
import shutil
import time

evals = []
if "stage1_eval" in globals():
    evals.append(stage1_eval)
if "stage2_eval" in globals() and stage2_eval is not None:
    evals.append(stage2_eval)

assert evals, "Khong co ket qua eval de chon model."

best_eval = sorted(evals, key=lambda x: (x["mAP50_95"], x["mAP50"]), reverse=True)[0]

SELECTED_MODEL = Path(best_eval["path"])
SELECTED_NAME = best_eval["name"]

FINAL_MODEL_DIR.mkdir(parents=True, exist_ok=True)
FINAL_MODEL_PATH = FINAL_MODEL_DIR / "vehicle_best.pt"
VERSIONED_MODEL_PATH = FINAL_MODEL_DIR / f"vehicle_{SELECTED_NAME}_{time.strftime('%Y%m%d_%H%M%S')}.pt"

shutil.copy2(SELECTED_MODEL, FINAL_MODEL_PATH)
shutil.copy2(SELECTED_MODEL, VERSIONED_MODEL_PATH)

print("BEST EVAL:", best_eval)
print("Saved final model to:", FINAL_MODEL_PATH)
print("Saved versioned model to:", VERSIONED_MODEL_PATH)
"""
))

cells.append(code(
"""# =========================
# 10. QUICK PREDICT TEST IMAGES (optional, upload anh test vao TEST_IMAGE_DIR)
# =========================
from ultralytics import YOLO
from pathlib import Path
import torch

TEST_IMAGE_DIR = PROJECT_ROOT / "test_images"
PREDICT_DIR = PROJECT_ROOT / "predictions"
TEST_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
PREDICT_DIR.mkdir(parents=True, exist_ok=True)

print("FINAL_MODEL_PATH:", FINAL_MODEL_PATH)
print("TEST_IMAGE_DIR:", TEST_IMAGE_DIR)

if any(TEST_IMAGE_DIR.glob("*")):
    model_pred = YOLO(str(FINAL_MODEL_PATH))
    pred = model_pred.predict(
        source=str(TEST_IMAGE_DIR),
        imgsz=960,
        conf=0.35,
        iou=0.5,
        save=True,
        project=str(PREDICT_DIR),
        name="predict_test_images",
        exist_ok=True,
        device=0 if torch.cuda.is_available() else "cpu",
    )
    print("Predictions saved to:", PREDICT_DIR / "predict_test_images")
else:
    print("Chua co anh test. Upload anh vao:", TEST_IMAGE_DIR, "roi chay lai cell nay.")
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

out_path = Path(__file__).resolve().parent.parent / "kaggle_notebook" / "vehicle_detector" / "train_vehicle_detector.ipynb"
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps(notebook, indent=1, ensure_ascii=False), encoding="utf-8")
print("Wrote", out_path)
