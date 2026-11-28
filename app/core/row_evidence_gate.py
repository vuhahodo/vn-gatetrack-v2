from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.core.plate_fusion import FusionAnalysis, normalize_plate_text


WREG_FEATURE_NAMES = [
    "min_row_agreement",
    "min_row_support",
    "row_support_gap",
    "fusion_margin",
    "grammar_edits",
    "row_split_missing_flag",
    "alignment_ambiguous_flag",
    "layout_two_line_flag",
]

GLOBAL_FEATURE_NAMES = [
    "global_agreement",
    "global_support",
    "fusion_margin",
    "grammar_edits",
    "row_split_missing_flag",
    "alignment_ambiguous_flag",
    "layout_two_line_flag",
]

WREG_NO_ROW_FEATURE_NAMES = [
    "global_agreement",
    "global_support",
    "zero_row_gap",
    "fusion_margin",
    "grammar_edits",
    "row_split_missing_flag",
    "alignment_ambiguous_flag",
    "layout_two_line_flag",
]

VARIANT_FEATURE_NAMES = {
    "wreg": WREG_FEATURE_NAMES,
    "global": GLOBAL_FEATURE_NAMES,
    "wreg_no_row": WREG_NO_ROW_FEATURE_NAMES,
}


@dataclass
class GateDecision:
    """Output of Weakest-Row Evidence Gate (WREG) or baseline logistic gate."""

    accepted: bool
    probability: float
    threshold: float
    variant: str
    plate_text: str | None
    plate_status: str  # "confirmed" | "unknown" | hard_reject_reason
    feature_vector: list[float]
    diagnostics: dict[str, Any]


def infer_two_line_split_index(candidate: str) -> int:
    """Determine character index separating top row (0..idx) and bottom row (idx..end).

    For standard VN civil 2-line plates (5 digits on bottom row: e.g. 29T112345,
    59AB12345, 29A1234), bottom row length is 5 (or 4 for legacy) leaving 3-4 chars
    on top. For generic non-VN plates (e.g. LRLPR-26), falls back to midpoint.
    """
    n = len(candidate)
    if n >= 8 and candidate[-5:].isdigit() and candidate[:2].isdigit():
        return n - 5
    if n == 7 and candidate[-4:].isdigit() and candidate[:2].isdigit():
        return n - 4
    return max(1, n // 2)


def _levenshtein_align_ops(raw_str: str, cand_str: str) -> list[tuple[str, int | None, int | None]]:
    """Deterministic Levenshtein DP backtrace with fixed tie-break: diag -> delete -> insert."""
    m, n = len(raw_str), len(cand_str)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            sub_cost = 0 if raw_str[i - 1] == cand_str[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j - 1] + sub_cost,
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
            )

    ops: list[tuple[str, int | None, int | None]] = []
    i, j = m, n
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            sub_cost = 0 if raw_str[i - 1] == cand_str[j - 1] else 1
            if dp[i][j] == dp[i - 1][j - 1] + sub_cost:
                op = "match" if sub_cost == 0 else "sub"
                ops.append((op, i - 1, j - 1))
                i -= 1
                j -= 1
                continue
        if i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            ops.append(("del", i - 1, j))  # deletion from raw relative to candidate boundary j
            i -= 1
            continue
        ops.append(("ins", None, j - 1))  # candidate char j-1 missing in raw
        j -= 1
    ops.reverse()
    return ops


def align_raw_to_candidate_rows(
    raw_norm: str,
    cand_norm: str,
    *,
    layout: str = "one_line",
    split_idx: int | None = None,
) -> tuple[list[float], bool]:
    """Map Levenshtein edit agreement onto row segments deterministically.

    Returns `(agreements_per_row, alignment_ambiguous)`.
    Boundary deletion edits (at `cand_pos == split_idx`) deterministically assign to top
    row (r=0) and raise `alignment_ambiguous=True`.
    """
    if not cand_norm:
        return ([0.0, 0.0] if layout == "two_line" else [0.0]), True

    ops = _levenshtein_align_ops(raw_norm, cand_norm)
    if layout != "two_line":
        edits = sum(1 for op, _, _ in ops if op != "match")
        agr = 1.0 - min(1.0, edits / max(1, len(cand_norm)))
        return [float(agr)], False

    s_idx = split_idx if split_idx is not None else infer_two_line_split_index(cand_norm)
    top_len = max(1, s_idx)
    bot_len = max(1, len(cand_norm) - s_idx)
    row_edits = [0, 0]
    ambiguous = False

    for op, _raw_i, cand_j in ops:
        if op == "match":
            continue
        assert cand_j is not None
        if op == "del":
            # Deletion between cand_j-1 and cand_j: exact boundary assigns to r=0 and flags ambiguity
            if cand_j == s_idx:
                row_edits[0] += 1
                ambiguous = True
            elif cand_j < s_idx:
                row_edits[0] += 1
            else:
                row_edits[1] += 1
        else:
            if cand_j < s_idx:
                row_edits[0] += 1
            else:
                row_edits[1] += 1

    agr_top = 1.0 - min(1.0, row_edits[0] / top_len)
    agr_bot = 1.0 - min(1.0, row_edits[1] / bot_len)
    return [float(agr_top), float(agr_bot)], ambiguous


def extract_features(
    candidate_info: dict[str, Any] | FusionAnalysis,
    observations: list[dict[str, Any]],
    *,
    variant: str = "wreg",
    max_budget_k: int = 5,
    eps: float = 1e-6,
) -> tuple[list[float], dict[str, Any]]:
    """Extract pure deterministic feature vector for WREG, global logistic, or wreg_no_row."""
    if variant not in VARIANT_FEATURE_NAMES:
        raise ValueError(f"Unknown gate variant: {variant}")

    if isinstance(candidate_info, FusionAnalysis):
        cand = candidate_info.candidate_before_soft_gate or ""
        fusion_margin = float(candidate_info.decision_margin)
        grammar_edits = int(candidate_info.grammar_edits)
    else:
        cand = str(candidate_info.get("candidate_before_soft_gate") or "")
        fusion_margin = float(candidate_info.get("fusion_margin", candidate_info.get("decision_margin", 0.0)))
        grammar_edits = int(candidate_info.get("grammar_edits", 0))

    # Determine dominant layout from observations
    layouts = [str(ob.get("layout", "one_line")) for ob in observations]
    is_two_line = layouts.count("two_line") > len(layouts) / 2.0 if layouts else False
    layout = "two_line" if is_two_line else ("unknown" if "unknown" in layouts and "one_line" not in layouts else "one_line")

    missing_split = any(
        (ob.get("split_reliable") is False) or (is_two_line and len(ob.get("row_quality", [])) < 2)
        for ob in observations
    ) or layout == "unknown" or not observations

    split_idx = infer_two_line_split_index(cand) if (is_two_line and cand) else None
    n_rows = 2 if is_two_line else 1

    row_num = [0.0] * n_rows
    row_den = [0.0] * n_rows
    row_bins: list[dict[int, float]] = [{} for _ in range(n_rows)]

    g_num = 0.0
    g_den = 0.0
    g_bins: dict[int, float] = {}
    any_ambig = False

    for idx, ob in enumerate(observations[:max_budget_k]):
        raw_norm = normalize_plate_text(str(ob.get("raw_text", "")))
        conf = min(1.0, max(0.0, float(ob.get("ocr_conf", 0.0))))
        q_global = min(1.0, max(0.0, float(ob.get("quality_score", 0.0))))
        bin_idx = int(ob.get("bin_idx", idx))

        row_agrs, ambig = align_raw_to_candidate_rows(raw_norm, cand, layout=layout, split_idx=split_idx)
        if ambig:
            any_ambig = True

        # Global agreement uses whole-plate edit ratio
        g_agr, _ = align_raw_to_candidate_rows(raw_norm, cand, layout="one_line")
        a_glob = g_agr[0]
        g_num += conf * q_global * a_glob
        g_den += conf * q_global
        g_bins[bin_idx] = max(g_bins.get(bin_idx, 0.0), q_global * a_glob)

        r_quals = list(ob.get("row_quality") or [])
        if len(r_quals) < n_rows:
            r_quals = [q_global] * n_rows

        for r in range(n_rows):
            q_ir = min(1.0, max(0.0, float(r_quals[r])))
            a_ir = row_agrs[r] if r < len(row_agrs) else a_glob
            row_num[r] += conf * q_ir * a_ir
            row_den[r] += conf * q_ir
            row_bins[r][bin_idx] = max(row_bins[r].get(bin_idx, 0.0), q_ir * a_ir)

    k_denom = max(1, int(max_budget_k))
    E_rows = [row_num[r] / (row_den[r] + eps) for r in range(n_rows)]
    S_rows = [sum(row_bins[r].values()) / k_denom for r in range(n_rows)]
    E_global = g_num / (g_den + eps)
    S_global = sum(g_bins.values()) / k_denom

    min_E = min(E_rows) if E_rows else 0.0
    min_S = min(S_rows) if S_rows else 0.0
    max_S = max(S_rows) if S_rows else 0.0
    gap_S = max_S - min_S

    miss_flag = 1.0 if missing_split else 0.0
    ambig_flag = 1.0 if any_ambig else 0.0
    two_line_flag = 1.0 if is_two_line else 0.0

    if variant == "wreg":
        vec = [min_E, min_S, gap_S, fusion_margin, float(grammar_edits), miss_flag, ambig_flag, two_line_flag]
    elif variant == "global":
        vec = [E_global, S_global, fusion_margin, float(grammar_edits), miss_flag, ambig_flag, two_line_flag]
    else:  # wreg_no_row
        vec = [E_global, S_global, 0.0, fusion_margin, float(grammar_edits), miss_flag, ambig_flag, two_line_flag]

    diagnostics = {
        "E_rows": [round(v, 5) for v in E_rows],
        "S_rows": [round(v, 5) for v in S_rows],
        "E_global": round(E_global, 5),
        "S_global": round(S_global, 5),
        "min_E": round(min_E, 5),
        "min_S": round(min_S, 5),
        "gap_S": round(gap_S, 5),
        "row_split_missing": missing_split,
        "alignment_ambiguous": any_ambig,
        "layout": layout,
    }
    return [float(v) for v in vec], diagnostics


def load_gate_artifact(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Row evidence gate artifact not found: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def decide(
    features: list[float],
    artifact: dict[str, Any] | None,
    *,
    variant: str = "wreg",
    candidate: str | None = None,
    hard_reject_reason: str | None = None,
    diagnostics: dict[str, Any] | None = None,
) -> GateDecision:
    """Apply hard rejections first, then calibrated logistic threshold on extracted features."""
    if artifact is None:
        raise ValueError(f"Gate variant '{variant}' requires a calibrated artifact JSON (missing artifact).")

    models = artifact.get("variants", {})
    if variant not in models:
        raise ValueError(f"Variant '{variant}' not found in gate artifact (available: {list(models.keys())}).")

    vcfg = models[variant]
    expected_names = VARIANT_FEATURE_NAMES[variant]
    if vcfg.get("feature_names") != expected_names:
        raise ValueError(
            f"Feature schema mismatch for '{variant}': expected {expected_names}, got {vcfg.get('feature_names')}"
        )
    if len(features) != len(expected_names):
        raise ValueError(f"Expected {len(expected_names)} features for '{variant}', got {len(features)}")

    if hard_reject_reason is not None or not candidate:
        reason = hard_reject_reason or "unknown"
        return GateDecision(
            accepted=False,
            probability=0.0,
            threshold=float(vcfg["threshold"]),
            variant=variant,
            plate_text=None,
            plate_status=reason,
            feature_vector=features,
            diagnostics=diagnostics or {},
        )

    means = vcfg["scaler_mean"]
    scales = vcfg["scaler_scale"]
    coefs = vcfg["coef"]
    intercept = float(vcfg["intercept"])
    threshold = float(vcfg["threshold"])

    z_feats = [(x - m) / (s if abs(s) > 1e-12 else 1.0) for x, m, s in zip(features, means, scales)]
    logit = intercept + sum(w * z for w, z in zip(coefs, z_feats))
    prob = _sigmoid(float(logit))
    accepted = prob >= threshold
    return GateDecision(
        accepted=accepted,
        probability=float(prob),
        threshold=threshold,
        variant=variant,
        plate_text=candidate if accepted else None,
        plate_status="confirmed" if accepted else "unknown",
        feature_vector=features,
        diagnostics=diagnostics or {},
    )
