"""Selective pass & crop-track evaluation harness for VN GateTrack V1 vs WREG V2.

Supports two modes:
  --mode crop-track : evaluates cached multi-frame track predictions (LRLPR-26 / VNLP-burst / synthetic)
  --mode gate-pass  : 1-to-1 spatial-temporal matching between predicted gate passes and GT passes
                      WITHOUT using plate_text for matching, capturing missed passes, duplicate
                      accepted passes, wrong-owner swaps, and unreadable false emissions.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.core.plate_fusion import VNPlateGrammar, analyze_plate_observations, normalize_plate_text
from app.core.row_evidence_gate import decide, extract_features, load_gate_artifact


def _score_single_row(
    row: dict[str, Any],
    *,
    variant: str,
    budget_k: int,
    artifact: dict[str, Any] | None,
    grammar: VNPlateGrammar | None,
) -> dict[str, Any]:
    obs_full = json.loads(row["observations_json"]) if isinstance(row["observations_json"], str) else list(row["observations_json"])
    obs_k = obs_full[:budget_k]
    n_crops_encoded = len(obs_k)
    n_forwards = sum(int(o.get("ocr_calls", 1)) for o in obs_k)
    latency_ms = sum(float(o.get("latency_ms", 0.0)) for o in obs_k)
    owner_status = str(row.get("owner_status", "assigned"))
    use_grammar = bool(row.get("use_grammar", True))

    analysis = analyze_plate_observations(
        obs_k,
        grammar=grammar,
        use_grammar=use_grammar,
    )
    hard_reject = analysis.hard_reject_reason if owner_status == "assigned" else owner_status

    if variant == "v1":
        if owner_status != "assigned":
            accepted = False
            pred_text = None
            status = owner_status
            score = 0.0
        else:
            dec = analysis.soft_decision
            accepted = dec.plate_status == "confirmed" and bool(dec.plate_text)
            pred_text = dec.plate_text if accepted else None
            status = dec.plate_status
            score = float(dec.plate_confidence or 0.0)
        return {
            "accepted": accepted,
            "pred_text": pred_text,
            "candidate": analysis.candidate_before_soft_gate,
            "status": status,
            "score": score,
            "n_crops_encoded": n_crops_encoded,
            "n_recognizer_forwards": n_forwards,
            "ocr_latency_ms": round(latency_ms, 3),
        }

    feats, diag = extract_features(analysis, obs_k, variant=variant, max_budget_k=budget_k)
    gdec = decide(
        feats,
        artifact,
        variant=variant,
        candidate=analysis.candidate_before_soft_gate,
        hard_reject_reason=hard_reject,
        diagnostics=diag,
    )
    return {
        "accepted": gdec.accepted,
        "pred_text": gdec.plate_text,
        "candidate": analysis.candidate_before_soft_gate,
        "status": gdec.plate_status,
        "score": gdec.probability,
        "n_crops_encoded": n_crops_encoded,
        "n_recognizer_forwards": n_forwards,
        "ocr_latency_ms": round(latency_ms, 3),
    }


def _compute_aurc(scored_items: list[dict[str, Any]]) -> tuple[float | None, float, float]:
    """Compute AURC strictly over achieved coverage domain (never extrapolating across hard rejects)."""
    verifiable = [it for it in scored_items if it["verifiable_gt"]]
    if not verifiable:
        return None, 0.0, 0.0
    eligible = [it for it in verifiable if not it["hard_rejected"]]
    n_total = len(verifiable)
    max_cov = len(eligible) / n_total
    if not eligible:
        return None, 0.0, 0.0

    ordered = sorted(eligible, key=lambda x: (-float(x["score"]), str(x["source_id"])))
    covs, risks = [], []
    errs = 0
    for idx, it in enumerate(ordered, start=1):
        if not it["correct"]:
            errs += 1
        covs.append(idx / n_total)
        risks.append(errs / idx)

    if len(covs) == 1:
        return float(risks[0]), float(covs[0]), float(max_cov)
    # Integrate trapezoidal risk over achieved coverage span [min_cov, max_cov]
    area = float(np.trapezoid(risks, covs) if hasattr(np, "trapezoid") else np.trapz(risks, covs))
    span = covs[-1] - covs[0]
    aurc_norm = area / span if span > 1e-12 else float(risks[0])
    return round(aurc_norm, 6), round(float(covs[0]), 6), round(float(max_cov), 6)


def _bootstrap_paired_delta(
    items_a: list[dict[str, Any]],
    items_b: list[dict[str, Any]],
    *,
    n_boot: int = 400,
    seed: int = 42,
) -> dict[str, Any]:
    """Cluster-bootstrap paired delta (B - A) in exact-pass recall grouped by identity_group."""
    by_id_a: dict[str, list[int]] = {}
    by_id_b: dict[str, list[int]] = {}
    for it_a, it_b in zip(items_a, items_b):
        if not it_a["verifiable_gt"]:
            continue
        grp = str(it_a["identity_group"])
        by_id_a.setdefault(grp, []).append(1 if (it_a["accepted"] and it_a["correct"]) else 0)
        by_id_b.setdefault(grp, []).append(1 if (it_b["accepted"] and it_b["correct"]) else 0)

    groups = sorted(by_id_a.keys())
    if not groups:
        return {"delta": None, "ci95": [None, None], "n_clusters": 0}

    num_a = sum(sum(by_id_a[g]) for g in groups)
    num_b = sum(sum(by_id_b[g]) for g in groups)
    den = sum(len(by_id_a[g]) for g in groups)
    point_delta = (num_b - num_a) / max(den, 1)

    rng = random.Random(seed)
    deltas: list[float] = []
    for _ in range(n_boot):
        sample = [rng.choice(groups) for _ in range(len(groups))]
        sa = sum(sum(by_id_a[g]) for g in sample)
        sb = sum(sum(by_id_b[g]) for g in sample)
        sden = sum(len(by_id_a[g]) for g in sample)
        deltas.append((sb - sa) / max(sden, 1))
    deltas.sort()
    lo = deltas[int(0.025 * len(deltas))]
    hi = deltas[min(len(deltas) - 1, int(0.975 * len(deltas)))]
    return {
        "delta": round(float(point_delta), 6),
        "ci95": [round(float(lo), 6), round(float(hi), 6)],
        "n_clusters": len(groups),
    }


def match_gate_passes_1to1(
    preds: list[dict[str, Any]],
    gts: list[dict[str, Any]],
    *,
    time_window_s: float = 1.0,
) -> tuple[dict[int, int], list[int], list[int]]:
    """Strict 1-to-1 matching by (camera_id, direction, crossing_t_s, spatial overlap) — NEVER plate_text."""
    BIG = 1e6
    if not preds or not gts:
        return {}, list(range(len(preds))), list(range(len(gts)))

    cost = np.full((len(preds), len(gts)), BIG, dtype=np.float64)
    for pi, p in enumerate(preds):
        for gi, g in enumerate(gts):
            if str(p.get("camera_id")) != str(g.get("camera_id")):
                continue
            if str(p.get("direction", "in")) != str(g.get("direction", "in")):
                continue
            dt = abs(float(p["crossing_t_s"]) - float(g["crossing_t_s"]))
            if dt > time_window_s:
                continue
            dist_term = 0.0
            pb, gb = p.get("bbox"), g.get("bbox")
            if pb and gb and len(pb) == 4 and len(gb) == 4:
                pcx, pcy = (pb[0] + pb[2]) / 2.0, pb[3]
                gcx, gcy = (gb[0] + gb[2]) / 2.0, gb[3]
                dist_term = math.hypot(pcx - gcx, pcy - gcy) / 1000.0
            cost[pi, gi] = dt + dist_term

    r_ind, c_ind = linear_sum_assignment(cost)
    pred_to_gt: dict[int, int] = {}
    matched_gt: set[int] = set()
    for pi, gi in zip(r_ind, c_ind):
        if cost[pi, gi] < BIG * 0.5:
            pred_to_gt[int(pi)] = int(gi)
            matched_gt.add(int(gi))

    unmatched_preds = [pi for pi in range(len(preds)) if pi not in pred_to_gt]
    unmatched_gts = [gi for gi in range(len(gts)) if gi not in matched_gt]
    return pred_to_gt, unmatched_preds, unmatched_gts


def _evaluate_subset(
    items: list[dict[str, Any]],
    *,
    mode: str,
    gt_records: list[dict[str, Any]] | None,
    risk_target: float,
) -> dict[str, Any]:
    if mode == "crop-track":
        verifiable = [it for it in items if it["verifiable_gt"]]
        unreadable = [it for it in items if not it["readable_by_human"]]
        unverif_acc = [
            it for it in items if it["accepted"] and it["readable_by_human"] and not it["verifiable_gt"]
        ]

        accepted_verif = [it for it in verifiable if it["accepted"]]
        correct_acc = [it for it in accepted_verif if it["correct"]]
        wrong_acc = [it for it in accepted_verif if not it["correct"]]
        unreadable_acc = [it for it in unreadable if it["accepted"]]

        sel_risk = (len(wrong_acc) / len(accepted_verif)) if accepted_verif else None
        recall = (len(correct_acc) / len(verifiable)) if verifiable else None
        cov = (len(accepted_verif) / len(verifiable)) if verifiable else None
        unr_rate = (len(unreadable_acc) / len(unreadable)) if unreadable else None
        aurc, min_c, max_c = _compute_aurc(items)
        return {
            "n_items": len(items),
            "n_verifiable_gt": len(verifiable),
            "accepted_verifiable": len(accepted_verif),
            "correct_accepted": len(correct_acc),
            "wrong_accepted": len(wrong_acc),
            "selective_risk": "NA" if sel_risk is None else round(sel_risk, 6),
            "operating_point_violated": bool(sel_risk is not None and sel_risk > risk_target),
            "exact_pass_recall": "NA" if recall is None else round(recall, 6),
            "coverage": "NA" if cov is None else round(cov, 6),
            "aurc": aurc,
            "aurc_domain": [min_c, max_c],
            "unreadable_total": len(unreadable),
            "unreadable_false_emission_count": len(unreadable_acc),
            "unreadable_false_emission_rate": "NA" if unr_rate is None else round(unr_rate, 6),
            "unverifiable_outputs": len(unverif_acc),
            "max_n_crops_encoded": max((it["n_crops_encoded"] for it in items), default=0),
            "mean_n_crops_encoded": round(float(np.mean([it["n_crops_encoded"] for it in items])), 4) if items else 0.0,
            "mean_n_recognizer_forwards": round(float(np.mean([it["n_recognizer_forwards"] for it in items])), 4) if items else 0.0,
            "mean_ocr_latency_ms": round(float(np.mean([it.get("ocr_latency_ms", 0.0) for it in items])), 4) if items else 0.0,
        }

    # mode == "gate-pass"
    assert gt_records is not None
    pred_to_gt, unmatched_preds, unmatched_gts = match_gate_passes_1to1(items, gt_records)
    verifiable_gt_indices = {
        gi
        for gi, g in enumerate(gt_records)
        if bool(g.get("readable_by_human", True)) and bool(normalize_plate_text(str(g.get("gt_text", ""))))
    }
    unreadable_gt_indices = {gi for gi, g in enumerate(gt_records) if not bool(g.get("readable_by_human", True))}

    accepted_verif_count = 0
    wrong_accepted = 0
    correct_gt_hits: set[int] = set()
    accepted_gt_hits: set[int] = set()
    unreadable_emitted = 0
    unverifiable_outputs = 0

    for pi, pred in enumerate(items):
        if not pred["accepted"]:
            continue
        if pi not in pred_to_gt:
            # Unmatched accepted prediction (duplicate pass / phantom pass) counts as selective risk error
            accepted_verif_count += 1
            wrong_accepted += 1
            continue
        gi = pred_to_gt[pi]
        gt = gt_records[gi]
        if gi in unreadable_gt_indices:
            unreadable_emitted += 1
            continue
        if gi not in verifiable_gt_indices:
            unverifiable_outputs += 1
            continue
        accepted_verif_count += 1
        accepted_gt_hits.add(gi)
        gt_norm = normalize_plate_text(str(gt["gt_text"]))
        pred_norm = normalize_plate_text(str(pred["pred_text"] or ""))
        pred_owner = pred.get("owner_id") if pred.get("owner_id") is not None else pred.get("gt_owner_id")
        gt_owner = gt.get("owner_id")
        owner_ok = True if (pred_owner is None or gt_owner is None) else (str(pred_owner) == str(gt_owner))
        if pred_norm == gt_norm and owner_ok:
            correct_gt_hits.add(gi)
        else:
            wrong_accepted += 1

    sel_risk = (wrong_accepted / accepted_verif_count) if accepted_verif_count > 0 else None
    recall = (len(correct_gt_hits) / len(verifiable_gt_indices)) if verifiable_gt_indices else None
    cov = (len(accepted_gt_hits) / len(verifiable_gt_indices)) if verifiable_gt_indices else None
    unr_rate = (unreadable_emitted / len(unreadable_gt_indices)) if unreadable_gt_indices else None

    return {
        "n_pred_passes": len(items),
        "n_gt_passes": len(gt_records),
        "n_verifiable_gt": len(verifiable_gt_indices),
        "missed_gt_passes": len(unmatched_gts),
        "unmatched_pred_passes": len(unmatched_preds),
        "accepted_verifiable": accepted_verif_count,
        "correct_accepted": len(correct_gt_hits),
        "wrong_accepted": wrong_accepted,
        "selective_risk": "NA" if sel_risk is None else round(sel_risk, 6),
        "operating_point_violated": bool(sel_risk is not None and sel_risk > risk_target),
        "exact_pass_recall": "NA" if recall is None else round(recall, 6),
        "coverage": "NA" if cov is None else round(cov, 6),
        "aurc": None,
        "unreadable_total": len(unreadable_gt_indices),
        "unreadable_false_emission_count": unreadable_emitted,
        "unreadable_false_emission_rate": "NA" if unr_rate is None else round(unr_rate, 6),
        "unverifiable_outputs": unverifiable_outputs,
        "max_n_crops_encoded": max((it["n_crops_encoded"] for it in items), default=0),
    }


def run_evaluation(
    *,
    mode: str,
    cache_path: str | Path,
    split: str,
    gate_path: str | Path | None,
    variants: list[str],
    budgets: list[int],
    out_dir: str | Path,
    gt_manifest_path: str | Path | None = None,
    templates_path: str | Path = "configs/traffic/vn_plate_templates.yaml",
) -> dict[str, Any]:
    df = pd.read_parquet(cache_path)
    sub_df = df[df["split"] == split].copy()
    records = sub_df.to_dict(orient="records")

    artifact = load_gate_artifact(gate_path) if gate_path else None
    risk_target = float(artifact.get("risk_target", 0.02)) if artifact else 0.02
    use_grammar = bool(records[0].get("use_grammar", True)) if records else True
    grammar = VNPlateGrammar.from_yaml(templates_path) if use_grammar else None

    gt_records: list[dict[str, Any]] | None = None
    if mode == "gate-pass":
        if gt_manifest_path is not None:
            gt_records = [
                json.loads(ln)
                for ln in Path(gt_manifest_path).read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
        else:
            gt_records = [
                {
                    "camera_id": r.get("camera_id", "cam01"),
                    "crossing_t_s": float(r.get("crossing_t_s") or 0.0),
                    "direction": r.get("direction", "in"),
                    "gt_text": r.get("gt_text", ""),
                    "readable_by_human": r.get("readable_by_human", True),
                    "bbox": json.loads(r["bbox_json"]) if r.get("bbox_json") else None,
                    "owner_id": r.get("identity_group"),
                }
                for r in records
            ]

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    results_table: list[dict[str, Any]] = []
    scored_cache: dict[tuple[str, int], list[dict[str, Any]]] = {}
    failures: list[dict[str, Any]] = []

    for budget_k in budgets:
        for variant in variants:
            if variant != "v1" and artifact is None:
                results_table.append(
                    {"budget_k": budget_k, "variant": variant, "status": "not_evaluated", "reason": "missing_gate_artifact"}
                )
                continue

            scored_items: list[dict[str, Any]] = []
            for row in records:
                res = _score_single_row(row, variant=variant, budget_k=budget_k, artifact=artifact, grammar=grammar)
                gt_norm = normalize_plate_text(str(row.get("gt_text", "")))
                readable = bool(row.get("readable_by_human", True))
                owner_ok = str(row.get("owner_status", "assigned")) == "assigned"
                verifiable_gt = readable and bool(gt_norm)
                hard_rej = (not owner_ok) or (res["status"] in ("unsupported_format", "ambiguous_owner", "empty_observations", "zero_evidence_weight"))
                correct = owner_ok and verifiable_gt and (normalize_plate_text(str(res["pred_text"] or "")) == gt_norm)

                item = {
                    **res,
                    "source_id": row["source_id"],
                    "identity_group": row["identity_group"],
                    "layout": row.get("layout", "one_line"),
                    "condition": row.get("condition", "unknown"),
                    "synthetic_burst": bool(row.get("synthetic_burst", False)),
                    "gt_text": gt_norm,
                    "readable_by_human": readable,
                    "verifiable_gt": verifiable_gt,
                    "hard_rejected": hard_rej,
                    "correct": correct,
                    "camera_id": row.get("camera_id", "cam01"),
                    "crossing_t_s": float(row.get("crossing_t_s") or 0.0),
                    "direction": row.get("direction", "in"),
                    "bbox": json.loads(row["bbox_json"]) if row.get("bbox_json") else None,
                    "gt_owner_id": row.get("identity_group"),
                }
                scored_items.append(item)

                if res["accepted"] and not correct and verifiable_gt:
                    failures.append(
                        {
                            "budget_k": budget_k,
                            "variant": variant,
                            "source_id": row["source_id"],
                            "layout": item["layout"],
                            "gt_text": gt_norm,
                            "pred_text": res["pred_text"],
                            "score": res["score"],
                        }
                    )

            scored_cache[(variant, budget_k)] = scored_items
            overall = _evaluate_subset(scored_items, mode=mode, gt_records=gt_records, risk_target=risk_target)
            by_layout = {}
            by_condition = {}
            if mode == "crop-track":
                for lay in sorted(set(it["layout"] for it in scored_items)):
                    lay_items = [it for it in scored_items if it["layout"] == lay]
                    by_layout[lay] = _evaluate_subset(lay_items, mode=mode, gt_records=None, risk_target=risk_target)
                for cond in sorted(set(str(it.get("condition", "unknown")) for it in scored_items)):
                    c_items = [it for it in scored_items if str(it.get("condition", "unknown")) == cond]
                    by_condition[cond] = _evaluate_subset(c_items, mode=mode, gt_records=None, risk_target=risk_target)

            row_entry = {
                "budget_k": budget_k,
                "variant": variant,
                "status": "evaluated",
                **overall,
                "by_layout": by_layout,
                "by_condition": by_condition,
            }
            results_table.append(row_entry)

    # Paired bootstrap deltas vs v1 and vs global on crop-track
    paired_deltas: list[dict[str, Any]] = []
    if mode == "crop-track":
        for budget_k in budgets:
            if ("wreg", budget_k) in scored_cache:
                for base_var in ("v1", "global", "wreg_no_row"):
                    if (base_var, budget_k) in scored_cache:
                        delta = _bootstrap_paired_delta(
                            scored_cache[(base_var, budget_k)],
                            scored_cache[("wreg", budget_k)],
                        )
                        paired_deltas.append({"budget_k": budget_k, "compare": f"wreg - {base_var}", **delta})

    summary = {
        "mode": mode,
        "split": split,
        "risk_target": risk_target,
        "results": results_table,
        "paired_deltas": paired_deltas,
    }
    (out_path / "metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    if results_table:
        flat_rows = [{k: v for k, v in r.items() if k not in ("by_layout", "by_condition")} for r in results_table]
        fieldnames = list(dict.fromkeys(k for r in flat_rows for k in r.keys()))
        with (out_path / "ablation.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in flat_rows:
                writer.writerow(r)

    with (out_path / "failures.jsonl").open("w", encoding="utf-8") as f:
        for fail in failures:
            f.write(json.dumps(fail, ensure_ascii=False) + "\n")

    print(f"Evaluation ({mode}) complete -> {out_path / 'metrics.json'}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="WREG V2 selective pass & crop-track evaluation")
    parser.add_argument("--mode", required=True, choices=["crop-track", "gate-pass"])
    parser.add_argument("--cache", required=True, help="Parquet cache from build_gate_cache.py")
    parser.add_argument("--split", default="test")
    parser.add_argument("--gate", default=None, help="Path to calibrated row_gate.json artifact")
    parser.add_argument("--variants", default="v1,global,wreg,wreg_no_row")
    parser.add_argument("--budgets", default="1,3,5")
    parser.add_argument("--gt-manifest", default=None, help="Optional separate GT manifest for gate-pass mode")
    parser.add_argument("--out", required=True, help="Output directory")
    args = parser.parse_args()

    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    budgets = [int(b.strip()) for b in args.budgets.split(",") if b.strip()]
    run_evaluation(
        mode=args.mode,
        cache_path=args.cache,
        split=args.split,
        gate_path=args.gate,
        variants=variants,
        budgets=budgets,
        out_dir=args.out,
        gt_manifest_path=args.gt_manifest,
    )


if __name__ == "__main__":
    main()
