"""Fit L2 Logistic Regression for WREG V2 on `fit` split and lock threshold tau on `calibration`.

Strictly prevents fitting/threshold selection on test data, records manifest hash and
calibration operating-point counts, and emits `status: "insufficient_calibration"`
instead of degenerating into an accept-zero solution when no valid threshold meets risk target.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.core.plate_fusion import VNPlateGrammar, analyze_plate_observations, normalize_plate_text
from app.core.row_evidence_gate import VARIANT_FEATURE_NAMES, extract_features


def _eligible_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Only verifiable, non-hard-rejected candidates participate in soft-gate fitting/calibration."""
    mask = (
        (df["owner_status"] == "assigned")
        & (df["hard_reject_reason"].isna() | (df["hard_reject_reason"] == ""))
        & (df["candidate_before_soft_gate"].notna())
        & (df["candidate_before_soft_gate"] != "")
        & (df["gt_text"].notna())
        & (df["gt_text"] != "")
        & (df["readable_by_human"] == True)  # noqa: E712
    )
    return df[mask].copy()


def _select_threshold_on_calibration(
    probs: np.ndarray,
    y_true: np.ndarray,
    total_cal_verifiable: int,
    risk_target: float,
) -> tuple[float | None, dict[str, Any]]:
    """Select tau maximizing recall subject to selective_risk <= risk_target and accepted > 0."""
    if len(probs) == 0 or total_cal_verifiable == 0:
        return None, {"accepted_count": 0, "error_count": 0, "calibration_risk": None, "calibration_recall": 0.0}

    unique_taus = sorted(set(float(p) for p in probs), reverse=True)
    best_tau: float | None = None
    best_stats: dict[str, Any] = {
        "accepted_count": 0,
        "error_count": 0,
        "calibration_risk": None,
        "calibration_recall": 0.0,
    }
    best_key = (-1, -1.0)

    for tau in unique_taus:
        acc_mask = probs >= tau
        acc_count = int(np.sum(acc_mask))
        if acc_count == 0:
            continue
        correct_count = int(np.sum(y_true[acc_mask] == 1))
        err_count = acc_count - correct_count
        risk = err_count / acc_count
        recall = correct_count / total_cal_verifiable
        if risk <= risk_target + 1e-12:
            key = (correct_count, -risk)
            if key > best_key:
                best_key = key
                best_tau = float(tau)
                best_stats = {
                    "accepted_count": acc_count,
                    "correct_count": correct_count,
                    "error_count": err_count,
                    "calibration_risk": round(float(risk), 6),
                    "calibration_recall": round(float(recall), 6),
                }

    return best_tau, best_stats


def fit_gate_from_cache(
    *,
    cache_path: str | Path,
    fit_split: str = "fit",
    threshold_split: str = "calibration",
    risk_target: float = 0.02,
    c_reg: float = 1.0,
    min_calibration_samples: int = 10,
    max_budget_k: int | None = None,
    templates_path: str | Path = "configs/traffic/vn_plate_templates.yaml",
    out_path: str | Path,
) -> dict[str, Any]:
    cache_file = Path(cache_path)
    df = pd.read_parquet(cache_file)
    cache_hash = hashlib.sha256(cache_file.read_bytes()).hexdigest()[:16]

    df_fit_all = df[df["split"] == fit_split]
    df_cal_all = df[df["split"] == threshold_split]
    df_fit = _eligible_rows(df_fit_all)
    df_cal = _eligible_rows(df_cal_all)

    if max_budget_k is None:
        obs_lens = [len(json.loads(o)) for o in df_fit["observations_json"]] if len(df_fit) else [5]
        inferred_k = max(1, min(5, max(obs_lens))) if obs_lens else 5
        resolved_budget_k = inferred_k
    else:
        resolved_budget_k = max(1, int(max_budget_k))

    use_grammar = bool(df_fit.iloc[0].get("use_grammar", True)) if len(df_fit) and "use_grammar" in df_fit.columns else True
    tpl_file = Path(templates_path)
    grammar = VNPlateGrammar.from_yaml(tpl_file) if (use_grammar and tpl_file.exists()) else None

    total_cal_verifiable = int(
        np.sum((df_cal_all["readable_by_human"] == True) & (df_cal_all["gt_text"].notna()) & (df_cal_all["gt_text"] != ""))  # noqa: E712
    )

    artifact: dict[str, Any] = {
        "schema_version": "wreg_v2_1.0",
        "cache_hash": cache_hash,
        "fit_split": fit_split,
        "threshold_split": threshold_split,
        "risk_target": float(risk_target),
        "max_budget_k": resolved_budget_k,
        "status": "ok",
        "variants": {},
    }

    if len(df_fit) < 4 or len(df_cal) < min_calibration_samples:
        artifact["status"] = "insufficient_calibration"
        artifact["reason"] = f"fit_rows={len(df_fit)}, cal_rows={len(df_cal)}, min_cal={min_calibration_samples}"
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(json.dumps(artifact, indent=2, ensure_ascii=False), encoding="utf-8")
        return artifact

    def _build_xy(sub: pd.DataFrame, variant: str) -> tuple[np.ndarray, np.ndarray]:
        xs, ys = [], []
        for _, row in sub.iterrows():
            obs_full = json.loads(row["observations_json"])
            obs = obs_full[:resolved_budget_k]
            if len(obs) < len(obs_full):
                an = analyze_plate_observations(obs, grammar=grammar, use_grammar=bool(row.get("use_grammar", use_grammar)))
                if an.hard_reject_reason is not None or not an.candidate_before_soft_gate:
                    continue
                cand_text = an.candidate_before_soft_gate
                cand_info: dict[str, Any] = {
                    "candidate_before_soft_gate": cand_text,
                    "fusion_margin": float(an.decision_margin),
                    "grammar_edits": int(an.grammar_edits),
                }
            else:
                cand_text = str(row["candidate_before_soft_gate"])
                cand_info = {
                    "candidate_before_soft_gate": cand_text,
                    "fusion_margin": float(row["fusion_margin"] or 0.0),
                    "grammar_edits": int(row["grammar_edits"] or 0),
                }
            feats, _ = extract_features(cand_info, obs, variant=variant, max_budget_k=resolved_budget_k)
            gt_norm = normalize_plate_text(str(row["gt_text"]))
            cand_norm = normalize_plate_text(cand_text)
            xs.append(feats)
            ys.append(1 if cand_norm == gt_norm else 0)
        if not xs:
            return np.zeros((0, len(VARIANT_FEATURE_NAMES[variant])), dtype=np.float64), np.zeros((0,), dtype=np.int64)
        return np.array(xs, dtype=np.float64), np.array(ys, dtype=np.int64)

    any_insufficient = False
    for variant in ("wreg", "global", "wreg_no_row"):
        X_fit, y_fit = _build_xy(df_fit, variant)
        X_cal, y_cal = _build_xy(df_cal, variant)
        if len(X_fit) < 4 or len(X_cal) == 0 or len(set(y_fit.tolist())) < 2:
            any_insufficient = True
            artifact["variants"][variant] = {
                "status": "insufficient_calibration",
                "reason": "fit/cal rows insufficient or single class",
                "feature_names": VARIANT_FEATURE_NAMES[variant],
                "scaler_mean": [0.0] * len(VARIANT_FEATURE_NAMES[variant]),
                "scaler_scale": [1.0] * len(VARIANT_FEATURE_NAMES[variant]),
                "coef": [0.0] * len(VARIANT_FEATURE_NAMES[variant]),
                "intercept": 0.0,
                "threshold": 1.0,
            }
            continue

        scaler = StandardScaler()
        X_fit_z = scaler.fit_transform(X_fit)
        clf = LogisticRegression(C=float(c_reg), penalty="l2", max_iter=1000, random_state=42)
        clf.fit(X_fit_z, y_fit)

        X_cal_z = scaler.transform(X_cal)
        probs_cal = clf.predict_proba(X_cal_z)[:, 1]
        tau, cal_stats = _select_threshold_on_calibration(probs_cal, y_cal, total_cal_verifiable, risk_target)
        if tau is None:
            any_insufficient = True
            v_status = "insufficient_calibration"
            tau_val = 1.01  # never silently accept when calibration failed
        else:
            v_status = "ok"
            tau_val = float(tau)

        artifact["variants"][variant] = {
            "status": v_status,
            "feature_names": VARIANT_FEATURE_NAMES[variant],
            "scaler_mean": [float(v) for v in scaler.mean_],
            "scaler_scale": [float(v) for v in scaler.scale_],
            "coef": [float(v) for v in clf.coef_[0]],
            "intercept": float(clf.intercept_[0]),
            "threshold": tau_val,
            "calibration_metrics": cal_stats,
        }

    if any_insufficient:
        artifact["status"] = "insufficient_calibration"

    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(artifact, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved gate artifact to {out_file} (status={artifact['status']})")
    return artifact


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit WREG V2 logistic gate & calibrate threshold")
    parser.add_argument("--cache", required=True, help="Parquet cache produced by build_gate_cache.py")
    parser.add_argument("--fit-split", default="fit")
    parser.add_argument("--threshold-split", default="calibration")
    parser.add_argument("--risk-target", type=float, default=0.02)
    parser.add_argument("--c-reg", type=float, default=1.0)
    parser.add_argument("--min-cal", type=int, default=10)
    parser.add_argument("--out", required=True, help="Output JSON artifact path")
    args = parser.parse_args()

    fit_gate_from_cache(
        cache_path=args.cache,
        fit_split=args.fit_split,
        threshold_split=args.threshold_split,
        risk_target=args.risk_target,
        c_reg=args.c_reg,
        min_calibration_samples=args.min_cal,
        out_path=args.out,
    )


if __name__ == "__main__":
    main()
