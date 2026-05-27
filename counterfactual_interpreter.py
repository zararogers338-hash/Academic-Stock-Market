# counterfactual_interpreter.py
# AI Interpretation and Synthesis Layer for Counterfactual Impact Engine
# =====================================================================
#
# PURPOSE
#   Interpret, contextualise, and summarise numerical counterfactual
#   results so that humans can understand *why* certain node removals
#   cause strong or weak system responses — without making value
#   judgments about the underlying research.
#
# DESIGN
#   Two-tier architecture:
#     Tier 1 — Rule-based analytical engine (always available, zero deps)
#     Tier 2 — Optional LLM enhancement via ai_engine.call_ai()
#
#   Tier 1 produces the full structured interpretation using heuristic
#   thresholds applied to the numerical outputs.  Tier 2 (when an LLM
#   backend is available) enriches the prose with more nuanced language,
#   but the *structure* and *constraint guardrails* are always enforced
#   by Tier 1.
#
# CONSTRAINTS (hard-coded, cannot be overridden)
#   - NEVER label papers as "good", "bad", or "valuable".
#   - NEVER recommend actions, policies, or interventions.
#   - ALWAYS state that interpretations are conditional on the model.
#   - Hypotheses are clearly labeled as interpretive, not causal proof.
# =====================================================================

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from counterfactual_engine import (
    CounterfactualResult,
    DependencyCentralityResult,
    ShockAbsorptionResult,
    NodeDelta,
    INDEX_COLS,
)

# ── Hard-coded constraint preamble ──────────────────────────────────────

_MODEL_CAVEAT = (
    "All interpretations below are conditional on the specific index "
    "formulae and weighting scheme defined in the model.  They reflect "
    "structural relationships within the simulation, not ground-truth "
    "properties of the research landscape.  No value judgment about any "
    "paper, author, or institution is intended or implied."
)

_MODEL_CAVEAT_ZH = (
    "以下所有解读均以模型中定义的指数公式和权重方案为前提条件。"
    "它们反映的是模拟中的结构性关系，而非研究领域的客观真实属性。"
    "不对任何论文、作者或机构作出价值判断。"
)


# ── Data classes for structured output ──────────────────────────────────

@dataclass
class StructuralImpactSummary:
    """Section 1: Which dimensions were most/least affected."""
    most_affected_dimensions: List[str]
    least_affected_dimensions: List[str]
    impact_scope: str          # "localized" | "moderate" | "systemic"
    impact_magnitude: str      # "negligible" | "minor" | "moderate" | "major" | "severe"
    narrative: str             # Human-readable paragraph


@dataclass
class DependencyClassification:
    """Section 2: Categorise the removed node(s)."""
    category: str              # "structurally_critical" | "conditionally_important" | "largely_substitutable"
    confidence: str            # "high" | "medium" | "low"
    rationale: str             # One-paragraph explanation
    supporting_evidence: List[str]


@dataclass
class MechanismHypothesis:
    """Section 3: One possible structural explanation."""
    hypothesis_id: str
    statement: str
    plausibility: str          # "high" | "medium" | "low"
    supporting_signals: List[str]
    caveat: str                # Always present


@dataclass
class SensitivityNote:
    """Section 4: One robustness/sensitivity observation."""
    aspect: str
    assessment: str            # "robust" | "moderately_sensitive" | "highly_sensitive"
    explanation: str


@dataclass
class InterpretationReport:
    """Complete structured output of the AI Interpretation Layer."""
    model_caveat: str
    structural_impact: StructuralImpactSummary
    dependency_classification: DependencyClassification
    mechanism_hypotheses: List[MechanismHypothesis]
    sensitivity_notes: List[SensitivityNote]
    # Optional LLM-enriched prose (None if Tier 2 not used)
    llm_enhanced_summary: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


# ── Tier 1: Rule-based analytical engine ────────────────────────────────

# Index groupings for dimensional analysis
_DIM_PRICE     = ["total", "NQ", "DJ"]
_DIM_RISK      = ["CPH"]
_DIM_VOLATILITY = ["AVI"]
_DIM_MOMENTUM  = ["AMI"]

_DIM_LABELS = {
    "total": "composite price", "NQ": "innovation vitality",
    "DJ": "research robustness", "CPH": "bubble/hype risk",
    "AVI": "volatility", "AMI": "momentum",
}

_DIMENSION_MAP: Dict[str, str] = {}
for _col in _DIM_PRICE:
    _DIMENSION_MAP[_col] = "price/level"
for _col in _DIM_RISK:
    _DIMENSION_MAP[_col] = "risk"
for _col in _DIM_VOLATILITY:
    _DIMENSION_MAP[_col] = "volatility"
for _col in _DIM_MOMENTUM:
    _DIMENSION_MAP[_col] = "momentum/stability"


def _abs_delta_magnitude(pct: float) -> str:
    """Classify absolute relative delta magnitude."""
    a = abs(pct)
    if a < 0.5:
        return "negligible"
    if a < 2.0:
        return "minor"
    if a < 5.0:
        return "moderate"
    if a < 15.0:
        return "major"
    return "severe"


def _scope_from_deltas(deltas: Dict[str, NodeDelta]) -> str:
    """Classify whether impact is localized, moderate, or systemic."""
    affected_dims = set()
    for col, nd in deltas.items():
        if abs(nd.relative_delta_pct) >= 1.0:
            affected_dims.add(_DIMENSION_MAP.get(col, "other"))
    n = len(affected_dims)
    if n <= 1:
        return "localized"
    if n <= 2:
        return "moderate"
    return "systemic"


def _classify_dependency(
    deltas: Dict[str, NodeDelta],
    centrality_score: Optional[float] = None,
    centrality_mean: Optional[float] = None,
    shock_absorption: Optional[ShockAbsorptionResult] = None,
) -> Tuple[str, str, List[str]]:
    """Return (category, confidence, evidence_list)."""
    evidence: List[str] = []

    # Heuristic: max absolute relative delta across all indices
    max_pct = max(abs(nd.relative_delta_pct) for nd in deltas.values())

    # Threshold-based classification
    if max_pct >= 5.0:
        cat = "structurally_critical"
        evidence.append(f"At least one index shifted by {max_pct:.2f}% upon removal.")
    elif max_pct >= 1.5:
        cat = "conditionally_important"
        evidence.append(f"Maximum index shift of {max_pct:.2f}% suggests conditional importance.")
    else:
        cat = "largely_substitutable"
        evidence.append(f"Maximum index shift of only {max_pct:.2f}%, indicating high redundancy.")

    # Centrality evidence (if available)
    if centrality_score is not None and centrality_mean is not None:
        ratio = centrality_score / (centrality_mean + 1e-12)
        if ratio > 2.0:
            evidence.append(
                f"Centrality score is {ratio:.1f}× the dataset mean, "
                f"reinforcing structural importance."
            )
            if cat == "largely_substitutable":
                cat = "conditionally_important"
        elif ratio < 0.5:
            evidence.append(
                f"Centrality score is only {ratio:.1f}× the dataset mean, "
                f"consistent with substitutability."
            )

    # Shock absorption evidence (if available)
    if shock_absorption is not None:
        if shock_absorption.stabilization_step <= 2:
            evidence.append("System stabilises within ≤2 steps, suggesting the shock is quickly absorbed.")
            if cat == "structurally_critical":
                cat = "conditionally_important"
        elif shock_absorption.stabilization_step >= 10:
            evidence.append(
                f"System requires {shock_absorption.stabilization_step} steps to stabilise, "
                f"indicating a persistent structural disruption."
            )

    # Confidence
    n_signals = len(evidence)
    if n_signals >= 3:
        conf = "high"
    elif n_signals >= 2:
        conf = "medium"
    else:
        conf = "low"

    return cat, conf, evidence


def _generate_hypotheses(
    deltas: Dict[str, NodeDelta],
    cascade_trace: Optional[List[Dict[str, float]]] = None,
    n_removed: int = 1,
    n_total: int = 1,
) -> List[MechanismHypothesis]:
    """Generate interpretive mechanism hypotheses."""
    hypotheses: List[MechanismHypothesis] = []
    caveat_base = (
        "This is an interpretive hypothesis based on observed numerical "
        "patterns, not a proven causal mechanism."
    )

    # --- H1: Scale / volume effect ---
    total_delta = deltas.get("total")
    nq_delta = deltas.get("NQ")
    dj_delta = deltas.get("DJ")

    if total_delta and abs(total_delta.relative_delta_pct) > 0.5:
        removal_fraction = n_removed / max(n_total, 1)
        if removal_fraction > 0.1:
            hypotheses.append(MechanismHypothesis(
                hypothesis_id="H-SCALE",
                statement=(
                    "The observed impact may partly reflect a scale/volume effect: "
                    f"removing {n_removed} of {n_total} nodes ({removal_fraction:.0%}) "
                    "mechanically reduces the data available for rolling and cumulative "
                    "calculations, which can amplify apparent index shifts."
                ),
                plausibility="high" if removal_fraction > 0.15 else "medium",
                supporting_signals=[
                    f"Removal fraction: {removal_fraction:.1%}",
                    f"Composite Δ: {total_delta.relative_delta_pct:+.2f}%",
                ],
                caveat=caveat_base,
            ))

    # --- H2: Innovation pathway concentration ---
    if nq_delta and abs(nq_delta.relative_delta_pct) > 2.0:
        direction = "decrease" if nq_delta.absolute_delta < 0 else "increase"
        hypotheses.append(MechanismHypothesis(
            hypothesis_id="H-INNOVATION-CONC",
            statement=(
                f"The NQ (innovation vitality) index showed a notable {direction} "
                f"of {nq_delta.relative_delta_pct:+.2f}%.  Within the model, this "
                "suggests the removed node(s) occupied a position where new-author "
                "inflow (EM metric) or citation momentum (CMR) was concentrated.  "
                "If the node contributed disproportionately to these sub-metrics, "
                "its absence shifts the innovation signal."
            ),
            plausibility="medium",
            supporting_signals=[
                f"NQ Δ: {nq_delta.relative_delta_pct:+.2f}%",
                f"NQ baseline: {nq_delta.baseline_value:.2f}",
            ],
            caveat=caveat_base,
        ))

    # --- H3: Robustness / longevity pathway ---
    if dj_delta and abs(dj_delta.relative_delta_pct) > 2.0:
        direction = "decrease" if dj_delta.absolute_delta < 0 else "increase"
        hypotheses.append(MechanismHypothesis(
            hypothesis_id="H-ROBUSTNESS-PATH",
            statement=(
                f"The DJ (research robustness) index shifted by "
                f"{dj_delta.relative_delta_pct:+.2f}%.  In the model, DJ depends "
                "on longevity (LP), citation equality (CEI), and lagged citation "
                "stability.  The removed node(s) may have anchored one of these "
                "sub-metrics, particularly if they represented a period of high "
                "citation equality or stable long-term output."
            ),
            plausibility="medium",
            supporting_signals=[
                f"DJ Δ: {dj_delta.relative_delta_pct:+.2f}%",
            ],
            caveat=caveat_base,
        ))

    # --- H4: Bubble/hype recalibration ---
    cph_delta = deltas.get("CPH")
    if cph_delta and abs(cph_delta.relative_delta_pct) > 2.0:
        direction = "rose" if cph_delta.absolute_delta > 0 else "fell"
        hypotheses.append(MechanismHypothesis(
            hypothesis_id="H-BUBBLE-RECALIB",
            statement=(
                f"The CPH (bubble/hype) index {direction} by "
                f"{cph_delta.relative_delta_pct:+.2f}%.  CPH is driven by the "
                "review-to-empirical ratio (HAF), citation concentration (Gini), "
                "and social hype overshoot.  The removed node(s) may have been a "
                "period of relatively balanced output that tempered the hype signal; "
                "its absence shifts the ratio."
            ),
            plausibility="medium",
            supporting_signals=[
                f"CPH Δ: {cph_delta.relative_delta_pct:+.2f}%",
            ],
            caveat=caveat_base,
        ))

    # --- H5: Cascade amplification ---
    if cascade_trace and len(cascade_trace) >= 3:
        step0_total = cascade_trace[0].get("total", 0)
        step_last_total = cascade_trace[-1].get("total", 0)
        drift = abs(step_last_total - step0_total)
        if drift > 0.1:
            hypotheses.append(MechanismHypothesis(
                hypothesis_id="H-CASCADE-AMP",
                statement=(
                    "The cascade simulation shows continued drift after the initial "
                    f"removal (total index moved an additional {drift:.3f} units over "
                    f"{len(cascade_trace)-1} propagation steps).  This suggests the "
                    "removed node's absence creates a secondary feedback: neighbouring "
                    "time-points adjust their relative positions in rolling calculations, "
                    "producing delayed (tertiary) effects."
                ),
                plausibility="low",
                supporting_signals=[
                    f"Cascade drift: {drift:.4f}",
                    f"Steps: {len(cascade_trace)}",
                ],
                caveat=(
                    caveat_base + "  The cascade model uses a simplified exponential-"
                    "decay perturbation and is particularly sensitive to assumptions."
                ),
            ))

    # --- H6: Redundancy / substitutability ---
    max_pct = max(abs(nd.relative_delta_pct) for nd in deltas.values())
    if max_pct < 1.0:
        hypotheses.append(MechanismHypothesis(
            hypothesis_id="H-REDUNDANCY",
            statement=(
                "All indices shifted by less than 1% upon removal, suggesting "
                "high structural redundancy.  The information contributed by the "
                "removed node(s) is largely replicated by neighbouring time-points, "
                "so the system is robust to their absence."
            ),
            plausibility="high",
            supporting_signals=[
                f"Max |Δ|: {max_pct:.2f}%",
            ],
            caveat=caveat_base,
        ))

    # Always ensure at least one hypothesis
    if not hypotheses:
        hypotheses.append(MechanismHypothesis(
            hypothesis_id="H-INDETERMINATE",
            statement=(
                "No strong structural signal was detected.  The impact pattern "
                "does not clearly match any single mechanism template.  Further "
                "investigation with alternative removal sets may clarify."
            ),
            plausibility="low",
            supporting_signals=[],
            caveat=caveat_base,
        ))

    return hypotheses


def _generate_sensitivity_notes(
    deltas: Dict[str, NodeDelta],
    n_removed: int,
    n_total: int,
    shock_absorption: Optional[ShockAbsorptionResult] = None,
    cascade_trace: Optional[List[Dict[str, float]]] = None,
) -> List[SensitivityNote]:
    """Assess which findings are robust vs. assumption-sensitive."""
    notes: List[SensitivityNote] = []

    # S1: Sample size
    if n_total < 10:
        notes.append(SensitivityNote(
            aspect="Small dataset",
            assessment="highly_sensitive",
            explanation=(
                f"The dataset contains only {n_total} time-points.  Removing even "
                "one node changes a large fraction of the data, making all deltas "
                "sensitive to individual observations.  Results should be treated as "
                "illustrative, not definitive."
            ),
        ))
    elif n_total < 30:
        notes.append(SensitivityNote(
            aspect="Moderate dataset size",
            assessment="moderately_sensitive",
            explanation=(
                f"With {n_total} time-points, single-node effects are non-trivial.  "
                "Composite and sub-index deltas are reasonably stable, but "
                "higher-order metrics (AVI, AMI) may fluctuate."
            ),
        ))
    else:
        notes.append(SensitivityNote(
            aspect="Dataset size",
            assessment="robust",
            explanation=(
                f"The dataset has {n_total} time-points.  Single-node removal "
                "represents a small fraction, so composite deltas are likely stable."
            ),
        ))

    # S2: Removal fraction
    frac = n_removed / max(n_total, 1)
    if frac > 0.2:
        notes.append(SensitivityNote(
            aspect="Large removal fraction",
            assessment="highly_sensitive",
            explanation=(
                f"{n_removed}/{n_total} = {frac:.0%} of nodes removed.  At this "
                "scale, the counterfactual is closer to a 'different dataset' than "
                "a 'targeted ablation'.  Interpret with caution."
            ),
        ))

    # S3: Volatility and momentum indices
    avi_delta = deltas.get("AVI")
    ami_delta = deltas.get("AMI")
    if avi_delta and abs(avi_delta.relative_delta_pct) > 5.0:
        notes.append(SensitivityNote(
            aspect="Volatility index (AVI) sensitivity",
            assessment="highly_sensitive",
            explanation=(
                "AVI is computed from inter-period index differences and is "
                "inherently sensitive to the removal of any single time-point.  "
                f"The observed {avi_delta.relative_delta_pct:+.2f}% shift likely "
                "overstates real structural importance."
            ),
        ))
    if ami_delta and abs(ami_delta.relative_delta_pct) > 5.0:
        notes.append(SensitivityNote(
            aspect="Momentum index (AMI) sensitivity",
            assessment="highly_sensitive",
            explanation=(
                "AMI is a lagged rate-of-change metric.  Removing a time-point "
                "shifts the reference window, creating mechanically large swings "
                f"({ami_delta.relative_delta_pct:+.2f}%).  This reflects index "
                "construction, not necessarily structural importance."
            ),
        ))

    # S4: Cascade model
    if cascade_trace and len(cascade_trace) > 1:
        notes.append(SensitivityNote(
            aspect="Cascade simulation fidelity",
            assessment="moderately_sensitive",
            explanation=(
                "The cascade model uses simplified exponential-decay perturbation.  "
                "Real-world propagation mechanisms are more complex.  Cascade "
                "results should be viewed as directional indicators, not precise "
                "forecasts of secondary effects."
            ),
        ))

    # S5: Weight sensitivity
    notes.append(SensitivityNote(
        aspect="Index weighting assumptions",
        assessment="moderately_sensitive",
        explanation=(
            "The composite index uses fixed weights (NQ: 0.40, DJ: 0.35, "
            "CPH: 0.25).  Different weight choices would change both baseline "
            "values and deltas.  The dependency classification is therefore "
            "partly a function of these weights."
        ),
    ))

    return notes


# ── Main interpretation function (Tier 1) ───────────────────────────────

def interpret_counterfactual(
    result: CounterfactualResult,
    centrality: Optional[DependencyCentralityResult] = None,
    lang: str = "en",
) -> InterpretationReport:
    """
    Generate a complete structured interpretation of a counterfactual
    result using the rule-based Tier 1 engine.

    Parameters
    ----------
    result : CounterfactualResult
        Output of ``CounterfactualEngine.remove_nodes()``.
    centrality : DependencyCentralityResult, optional
        Output of ``CounterfactualEngine.dependency_centrality()``.
        If provided, centrality scores are incorporated into the
        dependency classification.
    lang : str
        ``"en"`` or ``"zh"``.  Affects the model caveat text; all
        analytical prose is in English for consistency.

    Returns
    -------
    InterpretationReport
    """
    deltas = result.deltas
    n_removed = len(result.removed_indices)
    n_total = result.metadata.get("n_total_nodes", 1)

    # ── Section 1: Structural Impact Summary ─────────────────────
    sorted_by_impact = sorted(
        deltas.items(),
        key=lambda kv: abs(kv[1].relative_delta_pct),
        reverse=True,
    )
    most_affected = [
        f"{_DIM_LABELS.get(col, col)} ({nd.relative_delta_pct:+.2f}%)"
        for col, nd in sorted_by_impact
        if abs(nd.relative_delta_pct) >= 1.0
    ][:4]
    least_affected = [
        f"{_DIM_LABELS.get(col, col)} ({nd.relative_delta_pct:+.2f}%)"
        for col, nd in sorted_by_impact
        if abs(nd.relative_delta_pct) < 1.0
    ][:4]

    scope = _scope_from_deltas(deltas)
    magnitude = _abs_delta_magnitude(
        max(abs(nd.relative_delta_pct) for nd in deltas.values())
    )

    narrative_parts = []
    narrative_parts.append(
        f"Removing {n_removed} node(s) from a {n_total}-node time-series "
        f"produced a **{magnitude}**, **{scope}** impact."
    )
    if most_affected:
        narrative_parts.append(
            "The most affected dimensions were: " + "; ".join(most_affected) + "."
        )
    if least_affected:
        narrative_parts.append(
            "Relatively unaffected: " + "; ".join(least_affected) + "."
        )

    structural_impact = StructuralImpactSummary(
        most_affected_dimensions=most_affected,
        least_affected_dimensions=least_affected,
        impact_scope=scope,
        impact_magnitude=magnitude,
        narrative="  ".join(narrative_parts),
    )

    # ── Section 2: Dependency Classification ─────────────────────
    cent_score = None
    cent_mean = None
    if centrality is not None and result.removed_indices:
        # Use the first removed node's score as representative
        first_idx = result.removed_indices[0]
        cent_score = centrality.scores.get(first_idx)
        cent_mean = centrality.mean_score

    cat, conf, evidence = _classify_dependency(
        deltas,
        centrality_score=cent_score,
        centrality_mean=cent_mean,
        shock_absorption=result.shock_absorption,
    )

    category_descriptions = {
        "structurally_critical": (
            "The removed node(s) appear to be **structurally critical** within "
            "the model: their absence materially alters multiple system indices.  "
            "This is a descriptive classification reflecting positional importance "
            "in the time-series, not a statement of intellectual merit."
        ),
        "conditionally_important": (
            "The removed node(s) are **conditionally important**: their removal "
            "produces noticeable but bounded effects on some indices.  The system "
            "can partially compensate, but a measurable shift remains."
        ),
        "largely_substitutable": (
            "The removed node(s) are **largely substitutable**: the system "
            "absorbs their absence with minimal change.  Neighbouring time-points "
            "provide sufficient redundancy."
        ),
    }

    dependency_class = DependencyClassification(
        category=cat,
        confidence=conf,
        rationale=category_descriptions.get(cat, ""),
        supporting_evidence=evidence,
    )

    # ── Section 3: Mechanism Hypotheses ──────────────────────────
    hypotheses = _generate_hypotheses(
        deltas,
        cascade_trace=result.cascade_trace,
        n_removed=n_removed,
        n_total=n_total,
    )

    # ── Section 4: Sensitivity Notes ─────────────────────────────
    sensitivity = _generate_sensitivity_notes(
        deltas,
        n_removed=n_removed,
        n_total=n_total,
        shock_absorption=result.shock_absorption,
        cascade_trace=result.cascade_trace,
    )

    # ── Assemble report ──────────────────────────────────────────
    caveat = _MODEL_CAVEAT_ZH if lang == "zh" else _MODEL_CAVEAT

    return InterpretationReport(
        model_caveat=caveat,
        structural_impact=structural_impact,
        dependency_classification=dependency_class,
        mechanism_hypotheses=hypotheses,
        sensitivity_notes=sensitivity,
        llm_enhanced_summary=None,
        metadata={
            "tier": "rule_based",
            "lang": lang,
            "n_hypotheses": len(hypotheses),
            "n_sensitivity_notes": len(sensitivity),
        },
    )


# ── Tier 2: LLM-Enhanced Interpretation ─────────────────────────────────

def _build_llm_prompt(report: InterpretationReport, lang: str = "en") -> str:
    """
    Build a prompt that asks the LLM to produce a fluent, consolidated
    narrative from the rule-based report, while respecting all constraints.
    """
    constraint_block = (
        "STRICT CONSTRAINTS — you MUST follow these:\n"
        "1. Do NOT label any paper, author, or institution as 'good', 'bad', "
        "   'valuable', or 'worthless'.\n"
        "2. Do NOT recommend any action, policy, intervention, suppression, "
        "   or censorship.\n"
        "3. Explicitly state that all interpretations are conditional on the "
        "   model's index formulae and weighting assumptions.\n"
        "4. Label all mechanism hypotheses as 'interpretive', never as "
        "   'proven' or 'causal'.\n"
        "5. Use neutral, analytical language throughout.\n"
    )

    sections = []
    sections.append(f"MODEL CAVEAT:\n{report.model_caveat}\n")
    sections.append(f"STRUCTURAL IMPACT:\n{report.structural_impact.narrative}\n")
    sections.append(
        f"DEPENDENCY CLASSIFICATION: {report.dependency_classification.category} "
        f"(confidence: {report.dependency_classification.confidence})\n"
        f"{report.dependency_classification.rationale}\n"
        f"Evidence: {'; '.join(report.dependency_classification.supporting_evidence)}\n"
    )
    for h in report.mechanism_hypotheses:
        sections.append(
            f"HYPOTHESIS {h.hypothesis_id} (plausibility: {h.plausibility}):\n"
            f"{h.statement}\n"
            f"Caveat: {h.caveat}\n"
        )
    for s in report.sensitivity_notes:
        sections.append(
            f"SENSITIVITY — {s.aspect} ({s.assessment}):\n{s.explanation}\n"
        )

    data_block = "\n---\n".join(sections)

    if lang == "zh":
        task = (
            "请基于以下结构化分析数据，撰写一段连贯、专业的中文解读摘要。"
            "严格遵守约束条件，不得做出价值判断或政策建议。\n\n"
        )
    else:
        task = (
            "Based on the structured analysis data below, write a coherent, "
            "professional interpretive summary in English.  Strictly follow "
            "the constraints.  Do not add information not present in the data.\n\n"
        )

    return task + constraint_block + "\n" + data_block


def enhance_with_llm(
    report: InterpretationReport,
    ai_call_fn,
    ai_kwargs: Optional[Dict] = None,
    lang: str = "en",
) -> InterpretationReport:
    """
    Enhance an existing InterpretationReport with LLM-generated prose.

    Parameters
    ----------
    report : InterpretationReport
        The Tier 1 rule-based report.
    ai_call_fn : callable
        A function with signature ``(prompt: str, **kwargs) -> str``.
        Typically ``ai_engine.call_ai``.
    ai_kwargs : dict, optional
        Keyword arguments forwarded to ``ai_call_fn`` (e.g. mode,
        ollama_model, temperature).
    lang : str
        ``"en"`` or ``"zh"``.

    Returns
    -------
    InterpretationReport
        The same report with ``llm_enhanced_summary`` populated and
        metadata updated.
    """
    if ai_kwargs is None:
        ai_kwargs = {}

    prompt = _build_llm_prompt(report, lang=lang)

    try:
        response = ai_call_fn(prompt, **ai_kwargs)
        report.llm_enhanced_summary = response
        report.metadata["tier"] = "llm_enhanced"
        report.metadata["llm_prompt_length"] = len(prompt)
    except Exception as exc:
        report.llm_enhanced_summary = (
            f"[LLM enhancement unavailable: {exc}]  "
            "The rule-based interpretation above remains valid."
        )
        report.metadata["tier"] = "rule_based_llm_failed"

    return report


# ── Serialization ────────────────────────────────────────────────────────

def report_to_dict(report: InterpretationReport) -> dict:
    """Convert an InterpretationReport to a JSON-serialisable dict."""
    return {
        "model_caveat": report.model_caveat,
        "structural_impact": {
            "most_affected_dimensions": report.structural_impact.most_affected_dimensions,
            "least_affected_dimensions": report.structural_impact.least_affected_dimensions,
            "impact_scope": report.structural_impact.impact_scope,
            "impact_magnitude": report.structural_impact.impact_magnitude,
            "narrative": report.structural_impact.narrative,
        },
        "dependency_classification": {
            "category": report.dependency_classification.category,
            "confidence": report.dependency_classification.confidence,
            "rationale": report.dependency_classification.rationale,
            "supporting_evidence": report.dependency_classification.supporting_evidence,
        },
        "mechanism_hypotheses": [
            {
                "hypothesis_id": h.hypothesis_id,
                "statement": h.statement,
                "plausibility": h.plausibility,
                "supporting_signals": h.supporting_signals,
                "caveat": h.caveat,
            }
            for h in report.mechanism_hypotheses
        ],
        "sensitivity_notes": [
            {
                "aspect": s.aspect,
                "assessment": s.assessment,
                "explanation": s.explanation,
            }
            for s in report.sensitivity_notes
        ],
        "llm_enhanced_summary": report.llm_enhanced_summary,
        "metadata": report.metadata,
    }


def report_to_json(report: InterpretationReport, indent: int = 2) -> str:
    """Serialise an InterpretationReport to a JSON string."""
    return json.dumps(report_to_dict(report), indent=indent, ensure_ascii=False)


def report_to_markdown(report: InterpretationReport) -> str:
    """Render an InterpretationReport as a human-readable Markdown string."""
    lines: List[str] = []

    lines.append("# Counterfactual Interpretation Report\n")
    lines.append(f"> {report.model_caveat}\n")

    # Section 1
    lines.append("## 1. Structural Impact Summary\n")
    lines.append(report.structural_impact.narrative + "\n")

    # Section 2
    lines.append("## 2. Dependency Classification\n")
    lines.append(f"**Category:** `{report.dependency_classification.category}` "
                 f"(confidence: {report.dependency_classification.confidence})\n")
    lines.append(report.dependency_classification.rationale + "\n")
    if report.dependency_classification.supporting_evidence:
        lines.append("**Evidence:**\n")
        for ev in report.dependency_classification.supporting_evidence:
            lines.append(f"- {ev}")
        lines.append("")

    # Section 3
    lines.append("## 3. Mechanism Hypotheses\n")
    lines.append("*All hypotheses are interpretive, not causal proof.*\n")
    for h in report.mechanism_hypotheses:
        lines.append(f"### {h.hypothesis_id}  (plausibility: {h.plausibility})\n")
        lines.append(h.statement + "\n")
        if h.supporting_signals:
            lines.append("Signals: " + "; ".join(h.supporting_signals) + "\n")
        lines.append(f"*{h.caveat}*\n")

    # Section 4
    lines.append("## 4. Sensitivity Notes\n")
    for s in report.sensitivity_notes:
        emoji = {"robust": "🟢", "moderately_sensitive": "🟡", "highly_sensitive": "🔴"}.get(s.assessment, "⚪")
        lines.append(f"### {emoji} {s.aspect}  ({s.assessment})\n")
        lines.append(s.explanation + "\n")

    # LLM summary
    if report.llm_enhanced_summary:
        lines.append("## 5. AI-Enhanced Summary\n")
        lines.append(report.llm_enhanced_summary + "\n")

    return "\n".join(lines)
