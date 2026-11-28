"""Run WREG V4 with the V3 test recipe and a larger calibration set."""
from __future__ import annotations

import argparse
from collections import Counter
from difflib import SequenceMatcher
import json
from pathlib import Path

import cv2
import pandas as pd
import yaml

from app.core.plate_fusion import normalize_plate_text
from eval.selective_pass import run_evaluation
from scripts.build_gate_cache import build_cache, compute_config_hash, vn_rec_cache_config
from scripts.fit_row_gate import fit_gate_from_cache
from scripts.prepare_vnlp_manifest import build_manifests


def load_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phm-dir", type=Path, required=True)
    parser.add_argument("--topkek-dir", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=Path("models/vn_plate_rec"))
    parser.add_argument("--output", type=Path, default=Path("runs/v4_eval"))
    parser.add_argument("--version", type=int, choices=(4, 5), default=4)
    parser.add_argument("--v3", type=Path, default=Path("runs/kaggle_wreg_out_v3"))
    parser.add_argument("--detector-metrics", type=Path, help="Optional held-out detector metrics JSON")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--reuse-cache", action="store_true", help="Reuse caches for the same manifest and OCR artifact")
    args = parser.parse_args()
    cv2.setNumThreads(1)

    out = args.output
    cfg = yaml.safe_load(Path("configs/traffic/row_gate_v2.yaml").read_text())
    cfg.update(ocr_model=str(args.model), ocr_device=args.device)
    roots = {"phm_dir": args.phm_dir, "topkek_dir": args.topkek_dir}
    paired = out / "manifests" / "v3_recipe"
    full = out / "manifests" / "full"
    original = build_manifests(**roots, out_dir=paired, max_burst_items=750, max_natural_items=1000)
    published = json.loads((args.v3 / "manifest_stats.json").read_text())
    for key in ("phm_total", "topkek_total", "burst_splits", "burst_layouts", "natural_splits", "natural_conditions"):
        if original[key] != published[key]:
            raise ValueError(f"V3 recipe mismatch for {key}: {original[key]} vs {published[key]}")
    build_manifests(**roots, out_dir=full, max_burst_items=0, max_natural_items=0)

    all_comparisons = []
    report = [
        f"# Kết quả WREG V{args.version}",
        "",
        "Benchmark sử dụng test tái tạo từ công thức Kaggle V3, seed 42. "
        "Số mẫu theo split, layout và điều kiện được đối chiếu với thống kê V3. "
        "Thiếu manifest gốc để xác thực từng ID độc lập. "
        "Các dòng V3 và thứ tự của chúng được giữ nguyên để bảo toàn chuỗi ngẫu nhiên của burst. "
        "Chỉ bổ sung dữ liệu calibration và fit từ tập đầy đủ.",
        "",
        "OCR accuracy đo exact match của ảnh tự nhiên trước fusion và gate.",
        "",
    ]
    if args.detector_metrics:
        detector = json.loads(args.detector_metrics.read_text())
        report.append(f"- YOLO11s đạt mAP50 {detector['mAP50']:.2%} và mAP50–95 "
                      f"{detector['mAP50-95']:.2%} trên test detector.")
    training_metrics = args.model / "training_metrics.json"
    if training_metrics.is_file():
        trained = json.loads(training_metrics.read_text())
        best = max(trained["epochs"], key=lambda row: row["val_accuracy"])
        architecture = trained.get("architecture", "PARSeq-Tiny")
        report.append(f"- OCR {architecture} dùng {trained['train_count']:,} ảnh train.")
        report.append(f"- OCR đạt {best['val_accuracy']:.2%} exact match validation tại epoch "
                      f"{best['epoch']}/{len(trained['epochs'])} trên {trained['val_count']:,} ảnh.")
    total_tracks = 0
    for track in ("burst", "natural"):
        name = f"{track}_manifest.jsonl"
        original_rows = load_jsonl(paired / name)
        test_rows = [row for row in original_rows if row["split"] == "test"]
        reference = json.loads((args.v3 / f"metrics_{track}_r05.json").read_text())["results"][0]
        for group in ("layout", "condition"):
            counts = Counter(row[group] for row in test_rows)
            expected = {value: summary["n_items"] for value, summary in reference[f"by_{group}"].items()}
            if counts != expected:
                raise ValueError(f"V3 {track} test {group} counts differ: {counts} vs {expected}")
        original_ids = {row["source_id"] for row in original_rows}
        rows = original_rows + [
            row for row in load_jsonl(full / name)
            if row["split"] != "test" and row["source_id"] not in original_ids
        ]
        counts = Counter(row["split"] for row in rows)
        total_tracks += len(rows)
        manifest = out / "manifests" / name
        contents = "".join(json.dumps(row) + "\n" for row in rows)
        cache = out / f"cache_{track}.parquet"
        reuse = args.reuse_cache and cache.is_file() and manifest.is_file() and manifest.read_text() == contents
        if reuse:
            existing = pd.read_parquet(cache, columns=["source_id", "ocr_config_hash"])
            expected_hash = compute_config_hash(vn_rec_cache_config(cfg, args.model), "vn_plate_rec")
            reuse = (
                existing["source_id"].tolist() == [row["source_id"] for row in rows]
                and existing["ocr_config_hash"].eq(expected_hash).all()
            )
        if not reuse:
            manifest.write_text(contents)
            cache = build_cache(
                source="vnlp-burst", manifest_path=manifest, config=cfg,
                out_path=cache, ocr_backend="vn_plate_rec",
            )
        report.extend([f"- {track} có {len(rows):,} tracks, gồm {counts['fit']:,} fit, "
                       f"{counts['calibration']:,} calibration và {counts['test']:,} test."])
        if track == "natural":
            test = pd.read_parquet(cache).query("split == 'test'")
            predicted = test["observations_json"].map(lambda obs: normalize_plate_text(json.loads(obs)[0]["raw_text"]))
            report.append(f"- OCR accuracy trên natural test đạt {(predicted == test['gt_text']).mean():.2%}.")
            confusions = Counter()
            for expected, actual in zip(test["gt_text"], predicted):
                sequence = SequenceMatcher(None, expected, actual, autojunk=False)
                for action, i, j, start, end in sequence.get_opcodes():
                    if action == "replace" and j - i == end - start:
                        confusions.update(zip(expected[i:j], actual[start:end]))
            pairs = [("0", "D"), ("D", "0"), ("6", "8"), ("8", "6")]
            counts_text = ", ".join(f"{truth}→{pred} ({confusions[truth, pred]})" for truth, pred in pairs)
            report.append(f"- Số lỗi thay ký tự OCR trên natural test gồm {counts_text}.")
        cases = (
            [("r02", 0.02, 5, [1, 3, 5]), ("r05", 0.05, 5, [1, 3, 5])]
            + [(f"r05_k{k}", 0.05, k, [k]) for k in (1, 3, 5)]
            if track == "burst" else [("r05", 0.05, 1, [1])]
        )
        for case, target, max_k, budgets in cases:
            label = f"{track}_{case}"
            gate_name = f"row_gate_v{args.version}.json" if label == "burst_r05" else f"row_gate_{label}.json"
            gate = out / gate_name
            artifact = fit_gate_from_cache(
                cache_path=cache, risk_target=target, min_calibration_samples=20,
                max_budget_k=max_k, out_path=gate,
            )
            evaluated = run_evaluation(
                mode="crop-track", cache_path=cache, split="test", gate_path=gate,
                variants=cfg["variants"], budgets=budgets, out_dir=out / label,
            )
            stats = pd.DataFrame(evaluated["results"]).drop(columns=["by_layout", "by_condition"])
            v3_name = f"{track}_r05_per_budget" if case.startswith("r05_k") else label
            v3 = pd.read_csv(args.v3 / f"ablation_{v3_name}.csv")
            fields = ["budget_k", "variant", "n_items", "exact_pass_recall", "selective_risk", "aurc", "coverage"]
            comparison = v3.loc[v3.budget_k.isin(budgets), fields].merge(
                stats[fields], on=["budget_k", "variant"], suffixes=("_v3", f"_v{args.version}"), validate="one_to_one",
            )
            comparison.insert(0, "configuration", label)
            if args.version == 5:
                v4_path = Path("runs/v4_eval/ablation_v4_vs_v3.csv")
                if v4_path.is_file():
                    v4 = pd.read_csv(v4_path)
                    keys = ["budget_k", "variant"]
                    selected = keys + [f"{field}_v4" for field in fields if field not in keys]
                    comparison = comparison.merge(
                        v4.loc[v4["configuration"] == label, selected],
                        on=keys, validate="one_to_one",
                    )
            all_comparisons.append(comparison)
            for result in evaluated["results"]:
                if result["variant"] == "wreg":
                    risk = result["selective_risk"]
                    risk_text = f"{risk:.2%}" if isinstance(risk, (int, float)) else "NA"
                    wreg_gate = artifact["variants"].get("wreg", {})
                    status = wreg_gate.get("status", artifact["status"])
                    accepted = wreg_gate.get("calibration_metrics", {}).get("accepted_count", 0)
                    report.append(f"- {label}, K={result['budget_k']}, WREG recall "
                                  f"{result['exact_pass_recall']:.2%}, risk {risk_text}, trạng thái {status}, "
                                  f"chấp nhận {accepted} mẫu calibration.")
            if label == "natural_r05":
                wreg = next(result for result in evaluated["results"] if result["variant"] == "wreg")
                car = wreg["by_condition"]["natural_car"]
                risk = car["selective_risk"]
                risk_text = f"{risk:.2%}" if isinstance(risk, (int, float)) else "NA"
                report.append(f"- Natural car WREG tại K=1 đạt recall {car['exact_pass_recall']:.2%} "
                              f"và risk {risk_text} trên {car['n_items']} tracks. "
                              "Kết quả V3 tương ứng là 31,6% recall và 14,1% risk.")
    if total_tracks < 2000:
        raise ValueError("The benchmark requires at least 2,000 tracks")
    pd.concat(all_comparisons, ignore_index=True).to_csv(out / ("ablation_v5.csv" if args.version == 5 else "ablation_v4_vs_v3.csv"), index=False)
    (out / f"FINAL_REPORT_V{args.version}.md").write_text("\n".join(report) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
