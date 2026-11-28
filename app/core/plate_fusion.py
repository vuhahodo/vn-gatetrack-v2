from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from app.core.plate_geometry import PlateCandidate
from app.core.traffic_types import PlateDecision


DEFAULT_TEMPLATE_PATH = Path(__file__).resolve().parents[2] / "configs" / "traffic" / "vn_plate_templates.yaml"


def normalize_plate_text(raw_text: str) -> str:
    """Normalize OCR string to uppercase alphanumeric for template & Levenshtein matching."""
    return re.sub(r"[^A-Za-z0-9]", "", str(raw_text).upper())


def levenshtein_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


@dataclass
class PlateTemplate:
    template_id: str
    pattern_slots: list[str]
    vehicle_types: list[str] = field(default_factory=list)


class VNPlateGrammar:
    """Versioned Vietnamese civil license plate grammar with slot-aware confusion rules."""

    def __init__(self, data: dict[str, Any]):
        self.version = str(data.get("version", "1.0.0"))
        prov = data.get("province_code", {})
        self.prov_min = int(prov.get("min", 11))
        self.prov_max = int(prov.get("max", 99))
        self.allowed_letters = set(str(data.get("allowed_serial_letters", "ABCDEFGHKLMNPRSTUVXYZ")))
        self.confusion_pairs: dict[str, dict[str, list[str]]] = data.get("confusion_pairs", {})
        self.templates: list[PlateTemplate] = [
            PlateTemplate(
                template_id=t["id"],
                pattern_slots=list(t["pattern_slots"]),
                vehicle_types=list(t.get("vehicle_types", [])),
            )
            for t in data.get("templates", [])
        ]
        self.unsupported_regexes = [re.compile(pat) for pat in data.get("unsupported_patterns", [])]

    @classmethod
    def from_yaml(cls, path: str | Path = DEFAULT_TEMPLATE_PATH) -> "VNPlateGrammar":
        with Path(path).open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        return cls(data)

    def _slot_matches(self, ch: str, slot: str) -> bool:
        if slot == "D":
            return ch.isdigit()
        if slot == "L":
            return ch in self.allowed_letters
        if slot == "X":
            return ch.isdigit() or (ch in self.allowed_letters)
        return False

    def _province_ok(self, norm_text: str) -> bool:
        if len(norm_text) < 2 or not norm_text[:2].isdigit():
            return False
        code = int(norm_text[:2])
        return self.prov_min <= code <= self.prov_max

    def matches_any_template(self, norm_text: str) -> bool:
        return self.grammar_penalty(norm_text) == 0.0

    def is_unsupported_format(self, norm_text: str) -> bool:
        if not norm_text or self.matches_any_template(norm_text):
            return False
        return any(rx.match(norm_text) for rx in self.unsupported_regexes)

    def grammar_penalty(self, norm_text: str) -> float:
        """Soft penalty in [0.0, 1.0]: 0.0 when valid V1 template, higher for mismatches."""
        if not norm_text:
            return 1.0
        best_pen = 1.0
        for tpl in self.templates:
            slots = tpl.pattern_slots
            if len(norm_text) != len(slots):
                len_diff = abs(len(norm_text) - len(slots)) / max(len(slots), 1)
                best_pen = min(best_pen, min(1.0, 0.55 + 0.45 * len_diff))
                continue
            mismatches = sum(1 for ch, sl in zip(norm_text, slots) if not self._slot_matches(ch, sl))
            if not self._province_ok(norm_text):
                mismatches += 1
            pen = mismatches / len(slots)
            best_pen = min(best_pen, pen)
        return float(best_pen)

    def generate_slot_variants(self, norm_text: str) -> set[str]:
        """Generate 1-substitution confusion variants only where a template slot supports them."""
        variants: set[str] = set()
        if not norm_text:
            return variants
        variants.add(norm_text)
        slot_map = {"D": "digit_slot", "L": "letter_slot", "X": "alnum_slot"}
        for tpl in self.templates:
            if len(norm_text) != len(tpl.pattern_slots):
                continue
            for idx, (ch, slot) in enumerate(zip(norm_text, tpl.pattern_slots)):
                repl_table = self.confusion_pairs.get(slot_map.get(slot, ""), {})
                for cand_ch in repl_table.get(ch, []):
                    if self._slot_matches(cand_ch, slot):
                        variants.add(norm_text[:idx] + cand_ch + norm_text[idx + 1 :])
        return variants


@dataclass
class FusionAnalysis:
    """Pre-soft-gate candidate + exact fusion diagnostics shared by V1 and V2 WREG."""

    candidate_before_soft_gate: str | None
    best_loss: float | None
    weighted_edit_dist: float | None
    grammar_penalty: float
    decision_margin: float
    grammar_edits: int
    hard_reject_reason: str | None
    soft_decision: PlateDecision


def analyze_plate_observations(
    observations: list[dict[str, Any]],
    grammar: VNPlateGrammar | None = None,
    *,
    use_grammar: bool = True,
    lambda_grammar: float = 0.25,
    max_loss: float = 0.35,
    min_margin: float = 0.05,
    single_obs_min_weight: float = 0.45,
    min_consensus_for_unsupported: float = 0.5,
) -> FusionAnalysis:
    """Score fusion candidates and separate hard rejections from soft V1 acceptance thresholds."""
    ocr_calls = sum(int(ob.get("ocr_calls", 1)) for ob in observations)
    evidence_frames = [int(ob["frame_idx"]) for ob in observations if "frame_idx" in ob]

    if not observations:
        dec = PlateDecision(plate_status="unknown", ocr_calls=0)
        return FusionAnalysis(None, None, None, 1.0, 0.0, 0, "empty_observations", dec)

    if use_grammar:
        grammar = grammar or VNPlateGrammar.from_yaml()
    else:
        grammar = None

    weighted_obs: list[tuple[str, float, dict[str, Any]]] = []
    for ob in observations:
        norm = normalize_plate_text(str(ob.get("raw_text", "")))
        conf = min(1.0, max(0.0, float(ob.get("ocr_conf", 0.0))))
        qual = min(1.0, max(0.0, float(ob.get("quality_score", 0.0))))
        w = qual * conf
        if norm and w > 0.0:
            weighted_obs.append((norm, w, ob))

    total_w = sum(w for _, w, _ in weighted_obs)
    if not weighted_obs or total_w <= 0.0:
        dec = PlateDecision(
            plate_text=None,
            raw_consensus=None,
            plate_status="unknown",
            plate_confidence=0.0,
            ocr_calls=ocr_calls,
            evidence_frame_ids=evidence_frames,
            raw_observations=observations,
        )
        return FusionAnalysis(None, None, None, 1.0, 0.0, 0, "zero_evidence_weight", dec)

    candidates: set[str] = set()
    for norm, _w, _ob in weighted_obs:
        if grammar is not None:
            candidates.update(grammar.generate_slot_variants(norm))
        else:
            candidates.add(norm)

    scored: list[tuple[float, float, float, str]] = []
    for cand in candidates:
        weighted_dist = sum(
            w * (levenshtein_distance(cand, s_i) / max(len(cand), len(s_i), 1))
            for s_i, w, _ob in weighted_obs
        ) / total_w
        g_pen = grammar.grammar_penalty(cand) if grammar is not None else 0.0
        loss = weighted_dist + (lambda_grammar * g_pen if grammar is not None else 0.0)
        scored.append((loss, weighted_dist, g_pen, cand))

    scored.sort(key=lambda x: (x[0], x[2], x[1], x[3]))
    best_loss, best_wdist, best_gpen, best_cand = scored[0]
    margin = (scored[1][0] - best_loss) if len(scored) > 1 else 1.0

    # Raw majority/weighted consensus string before grammar-variant expansion
    raw_weights: dict[str, float] = {}
    for norm, w, _ob in weighted_obs:
        raw_weights[norm] = raw_weights.get(norm, 0.0) + w
    raw_top = max(raw_weights.items(), key=lambda kv: (kv[1], kv[0]))[0]
    grammar_edits = levenshtein_distance(best_cand, raw_top)

    support_w = sum(w for s_i, w, _ob in weighted_obs if s_i == best_cand)
    support_ratio = support_w / total_w
    mean_obs_weight = total_w / len(observations)

    if grammar is not None and (
        grammar.is_unsupported_format(best_cand)
        or (best_gpen > 0.0 and best_wdist <= 0.25 and support_ratio >= min_consensus_for_unsupported)
    ):
        dec = PlateDecision(
            plate_text=None,
            raw_consensus=best_cand,
            plate_status="unsupported_format",
            plate_confidence=round(float(max(0.0, 1.0 - best_wdist)), 4),
            decision_margin=round(float(margin), 4),
            ocr_calls=ocr_calls,
            evidence_frame_ids=evidence_frames,
            raw_observations=observations,
        )
        return FusionAnalysis(
            best_cand, best_loss, best_wdist, best_gpen, margin, grammar_edits, "unsupported_format", dec
        )

    soft_reject = False
    if len(weighted_obs) == 1:
        if weighted_obs[0][1] < single_obs_min_weight or (grammar is not None and best_gpen > 0.0) or best_loss > max_loss:
            soft_reject = True
    if best_loss > max_loss or (grammar is not None and best_gpen > 0.0) or (len(scored) > 1 and margin < min_margin) or mean_obs_weight <= 0.0:
        soft_reject = True

    if soft_reject:
        dec = PlateDecision(
            plate_text=None,
            raw_consensus=best_cand,
            plate_status="unknown",
            plate_confidence=round(float(max(0.0, 1.0 - best_loss)), 4),
            decision_margin=round(float(margin), 4),
            ocr_calls=ocr_calls,
            evidence_frame_ids=evidence_frames,
            raw_observations=observations,
        )
    else:
        dec = PlateDecision(
            plate_text=best_cand,
            raw_consensus=best_cand,
            plate_status="confirmed",
            plate_confidence=round(float(max(0.0, 1.0 - best_loss)), 4),
            decision_margin=round(float(margin), 4),
            ocr_calls=ocr_calls,
            evidence_frame_ids=evidence_frames,
            raw_observations=observations,
        )

    return FusionAnalysis(
        candidate_before_soft_gate=best_cand,
        best_loss=float(best_loss),
        weighted_edit_dist=float(best_wdist),
        grammar_penalty=float(best_gpen),
        decision_margin=float(margin),
        grammar_edits=int(grammar_edits),
        hard_reject_reason=None,
        soft_decision=dec,
    )


def fuse_plate_observations(
    observations: list[dict[str, Any]],
    grammar: VNPlateGrammar | None = None,
    *,
    use_grammar: bool = True,
    lambda_grammar: float = 0.25,
    max_loss: float = 0.35,
    min_margin: float = 0.05,
    single_obs_min_weight: float = 0.45,
    min_consensus_for_unsupported: float = 0.5,
) -> PlateDecision:
    """Fuse <=5 OCR observations using quality*conf weights, Levenshtein distance, and VN grammar."""
    analysis = analyze_plate_observations(
        observations,
        grammar=grammar,
        use_grammar=use_grammar,
        lambda_grammar=lambda_grammar,
        max_loss=max_loss,
        min_margin=min_margin,
        single_obs_min_weight=single_obs_min_weight,
        min_consensus_for_unsupported=min_consensus_for_unsupported,
    )
    return analysis.soft_decision


def baseline_best_frame(observations: list[dict[str, Any]]) -> PlateDecision:
    """Baseline: pick single highest (quality * conf) observation without fusion."""
    valid = [ob for ob in observations if normalize_plate_text(ob.get("raw_text", ""))]
    ocr_calls = sum(int(ob.get("ocr_calls", 1)) for ob in observations)
    frames = [int(ob["frame_idx"]) for ob in observations if "frame_idx" in ob]
    if not valid:
        return PlateDecision(plate_status="unknown", ocr_calls=ocr_calls, evidence_frame_ids=frames)
    best = max(valid, key=lambda o: float(o.get("quality_score", 0.0)) * float(o.get("ocr_conf", 0.0)))
    norm = normalize_plate_text(best["raw_text"])
    return PlateDecision(
        plate_text=norm,
        raw_consensus=norm,
        plate_status="confirmed",
        plate_confidence=float(best.get("ocr_conf", 0.0)),
        ocr_calls=ocr_calls,
        evidence_frame_ids=[int(best["frame_idx"])] if "frame_idx" in best else frames,
        raw_observations=observations,
    )


def baseline_majority_vote(observations: list[dict[str, Any]]) -> PlateDecision:
    """Baseline: unweighted majority vote across normalized OCR strings (reject ties)."""
    counts: dict[str, int] = {}
    ocr_calls = sum(int(ob.get("ocr_calls", 1)) for ob in observations)
    frames = [int(ob["frame_idx"]) for ob in observations if "frame_idx" in ob]
    for ob in observations:
        norm = normalize_plate_text(ob.get("raw_text", ""))
        if norm:
            counts[norm] = counts.get(norm, 0) + 1
    if not counts:
        return PlateDecision(plate_status="unknown", ocr_calls=ocr_calls, evidence_frame_ids=frames)
    ordered = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    if len(ordered) > 1 and ordered[0][1] == ordered[1][1]:
        return PlateDecision(
            plate_text=None,
            raw_consensus=ordered[0][0],
            plate_status="unknown",
            ocr_calls=ocr_calls,
            evidence_frame_ids=frames,
            raw_observations=observations,
        )
    winner = ordered[0][0]
    return PlateDecision(
        plate_text=winner,
        raw_consensus=winner,
        plate_status="confirmed",
        plate_confidence=ordered[0][1] / max(len(observations), 1),
        ocr_calls=ocr_calls,
        evidence_frame_ids=frames,
        raw_observations=observations,
    )


class PassPlateBuffer:
    """Bounded per-track ring buffer selecting <= max_ocr_calls crops across time bins."""

    def __init__(
        self,
        *,
        pre_window_s: float = 1.0,
        post_window_s: float = 0.5,
        max_buffer_size: int = 30,
        max_ocr_calls: int = 5,
    ):
        self.pre_window_s = float(pre_window_s)
        self.post_window_s = float(post_window_s)
        self.max_buffer_size = int(max_buffer_size)
        self.max_ocr_calls = int(max_ocr_calls)
        self._buffers: dict[str, list[PlateCandidate]] = {}

    def add_candidate(self, track_generation: str, candidate: PlateCandidate) -> None:
        buf = self._buffers.setdefault(track_generation, [])
        buf.append(candidate)
        if len(buf) > self.max_buffer_size:
            buf.pop(0)

    def clear_track(self, track_generation: str) -> None:
        self._buffers.pop(track_generation, None)

    def clear_all(self) -> None:
        self._buffers.clear()

    def select_for_pass(self, track_generation: str, crossing_t_s: float) -> list[PlateCandidate]:
        """Select at most 1 highest-quality crop per temporal bin across [t_cross-pre, t_cross+post]."""
        candidates = self._buffers.get(track_generation, [])
        if not candidates or self.max_ocr_calls <= 0:
            return []

        t_start = crossing_t_s - self.pre_window_s
        t_end = crossing_t_s + self.post_window_s
        in_window = [c for c in candidates if t_start <= c.t_source_s <= t_end and c.owner_reason != "ambiguous_owner"]
        if not in_window:
            return []

        span = max(t_end - t_start, 1e-6)
        n_bins = self.max_ocr_calls
        bins: dict[int, PlateCandidate] = {}
        for cand in in_window:
            rel = (cand.t_source_s - t_start) / span
            bin_idx = min(n_bins - 1, max(0, int(rel * n_bins)))
            prev = bins.get(bin_idx)
            if prev is None or cand.quality_score > prev.quality_score:
                bins[bin_idx] = cand

        selected = [bins[idx] for idx in sorted(bins.keys())]
        return selected[: self.max_ocr_calls]
