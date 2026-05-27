# epistemic_types.py
# ====================================================================
# Canonical data structures for the Epistemic Integrity Layer.
# Every module in the upgrade MUST use these types for its outputs.
# All fields are explicit; nothing is hidden from downstream consumers.
# ====================================================================

from __future__ import annotations

import json
import hashlib
from dataclasses import dataclass, field, asdict
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class ConclusionLevel(Enum):
    """Strength of a conclusion. REFUSED is a valid output."""
    STRONG = "strong"
    MODERATE = "moderate"
    WEAK = "weak"
    REFUSED = "refused"


class RefusalReason(Enum):
    """Why the system chose not to answer."""
    INSUFFICIENT_DATA = "insufficient_data"
    UNCLEAR_CAUSALITY = "unclear_causality"
    EXCESSIVE_RISK = "excessive_risk"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    MODEL_DISAGREEMENT = "model_disagreement"
    ADVERSARIAL_OVERRIDE = "adversarial_override"


class EvidenceCategory(Enum):
    """Source of epistemic support."""
    DATA_SUPPORT = "data_support"
    MODEL_INFERENCE = "model_inference"
    SPECULATION = "speculation"


# ---------------------------------------------------------------------------
# §1  Unknowns Panel
# ---------------------------------------------------------------------------

@dataclass
class Unknown:
    """A single unknown / assumption / gap."""
    description: str
    category: str            # "assumption" | "data_gap" | "reversal_trigger"
    importance: float        # 0.0 – 1.0, higher = more critical
    related_variables: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class UnknownsReport:
    """
    Mandatory companion to every conclusion.
    Lists key assumptions, data gaps, and reversal triggers.
    """
    key_assumptions: List[Unknown] = field(default_factory=list)
    data_gaps: List[Unknown] = field(default_factory=list)
    reversal_triggers: List[Unknown] = field(default_factory=list)
    generated_at: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> dict:
        return {
            "key_assumptions": [u.to_dict() for u in self.key_assumptions],
            "data_gaps": [u.to_dict() for u in self.data_gaps],
            "reversal_triggers": [u.to_dict() for u in self.reversal_triggers],
            "generated_at": self.generated_at,
        }

    @property
    def total_count(self) -> int:
        return len(self.key_assumptions) + len(self.data_gaps) + len(self.reversal_triggers)


# ---------------------------------------------------------------------------
# §2  Evidence Strength
# ---------------------------------------------------------------------------

@dataclass
class EvidenceProfile:
    """
    Quantified breakdown: how much of a conclusion is backed by data,
    model inference, or pure speculation.
    The three ratios MUST sum to 1.0 (within floating-point tolerance).
    """
    data_support_ratio: float        # 0.0 – 1.0
    model_inference_ratio: float     # 0.0 – 1.0
    speculation_ratio: float         # 0.0 – 1.0

    sample_size: int = 0
    data_stability: float = 0.0      # 0.0 – 1.0
    data_consistency: float = 0.0    # 0.0 – 1.0
    model_consistency: float = 0.0   # 0.0 – 1.0
    confidence_interval_width: float = 0.0

    def __post_init__(self):
        total = self.data_support_ratio + self.model_inference_ratio + self.speculation_ratio
        if abs(total - 1.0) > 0.05:
            # Auto-normalise; log a warning
            if total > 0:
                self.data_support_ratio /= total
                self.model_inference_ratio /= total
                self.speculation_ratio /= total

    @property
    def dominant_source(self) -> EvidenceCategory:
        mapping = {
            self.data_support_ratio: EvidenceCategory.DATA_SUPPORT,
            self.model_inference_ratio: EvidenceCategory.MODEL_INFERENCE,
            self.speculation_ratio: EvidenceCategory.SPECULATION,
        }
        return mapping[max(mapping)]

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------------
# §3  Model Disagreement
# ---------------------------------------------------------------------------

@dataclass
class ModelOpinion:
    """A single model's view on a question."""
    model_name: str
    direction: str           # "bullish" | "bearish" | "neutral"
    strength: float          # 0.0 – 1.0
    raw_value: float = 0.0
    rationale: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ModelDisagreementReport:
    """
    Aggregated disagreement across multiple models / signal sources.
    When disagreement_index > threshold, strong conclusions are forbidden.
    """
    opinions: List[ModelOpinion] = field(default_factory=list)
    disagreement_index: float = 0.0       # 0.0 (unanimous) – 1.0 (max discord)
    consensus_direction: Optional[str] = None
    strong_conclusion_allowed: bool = True
    threshold: float = 0.6

    def to_dict(self) -> dict:
        return {
            "opinions": [o.to_dict() for o in self.opinions],
            "disagreement_index": self.disagreement_index,
            "consensus_direction": self.consensus_direction,
            "strong_conclusion_allowed": self.strong_conclusion_allowed,
            "threshold": self.threshold,
        }


# ---------------------------------------------------------------------------
# §7  Adversarial Summary
# ---------------------------------------------------------------------------

@dataclass
class AdversarialResult:
    """
    Output of the Adversarial-AI (devil's advocate) pass.
    Must be retained; never discarded.
    """
    counter_arguments: List[str] = field(default_factory=list)
    refuting_evidence: List[str] = field(default_factory=list)
    adversarial_strength: float = 0.0    # 0.0 – 1.0
    conclusion_downgraded: bool = False
    original_level: Optional[str] = None
    downgraded_level: Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------------
# §8  Refusal Report
# ---------------------------------------------------------------------------

@dataclass
class RefusalReport:
    """
    Structured explanation of why the system declined to answer.
    This IS a valid system output — it enters logs and exports.
    """
    reason: RefusalReason
    explanation: str
    missing_conditions: List[str] = field(default_factory=list)
    can_reevaluate_when: str = ""
    triggered_by: str = ""

    def to_dict(self) -> dict:
        d = asdict(self)
        d["reason"] = self.reason.value
        return d


# ---------------------------------------------------------------------------
# §9  Unified Analysis Result
# ---------------------------------------------------------------------------

@dataclass
class AnalysisResult:
    """
    The canonical output envelope.  Every analysis MUST fill this.
    """
    # Core conclusion
    conclusion_text: str
    conclusion_level: ConclusionLevel

    # Mandatory attachments
    evidence_profile: EvidenceProfile
    unknowns: UnknownsReport

    # Conditional attachments (always present as objects, may be empty)
    model_disagreement: Optional[ModelDisagreementReport] = None
    adversarial_summary: Optional[AdversarialResult] = None
    refusal_report: Optional[RefusalReport] = None

    # Metadata
    analysis_type: str = ""
    target_field: str = ""
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    trace_id: str = ""

    def __post_init__(self):
        if not self.trace_id:
            raw = f"{self.analysis_type}:{self.target_field}:{self.timestamp}"
            self.trace_id = hashlib.sha256(raw.encode()).hexdigest()[:16]

    def to_dict(self) -> dict:
        return {
            "conclusion_text": self.conclusion_text,
            "conclusion_level": self.conclusion_level.value,
            "evidence_profile": self.evidence_profile.to_dict(),
            "unknowns": self.unknowns.to_dict(),
            "model_disagreement": self.model_disagreement.to_dict() if self.model_disagreement else None,
            "adversarial_summary": self.adversarial_summary.to_dict() if self.adversarial_summary else None,
            "refusal_report": self.refusal_report.to_dict() if self.refusal_report else None,
            "analysis_type": self.analysis_type,
            "target_field": self.target_field,
            "timestamp": self.timestamp,
            "trace_id": self.trace_id,
        }

    def to_json(self, indent: int = 2) -> str:
        import numpy as np

        class _Encoder(json.JSONEncoder):
            def default(self, obj):
                if isinstance(obj, (np.bool_, np.integer)):
                    return int(obj)
                if isinstance(obj, np.floating):
                    return float(obj)
                if isinstance(obj, np.ndarray):
                    return obj.tolist()
                return super().default(obj)

        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent, cls=_Encoder)


# ---------------------------------------------------------------------------
# §4  Time-Rewind Blind Test
# ---------------------------------------------------------------------------

@dataclass
class BlindTestResult:
    """Result of a single time-rewind blind test."""
    cutoff_date: str
    predicted_direction: str        # "up" | "down" | "flat"
    actual_direction: str
    predicted_value: float
    actual_value: float
    absolute_error: float
    direction_correct: bool
    early_detection_score: float    # 0.0 – 1.0, ability to detect turning points
    method_used: str = ""
    evidence_profile: Optional[EvidenceProfile] = None

    def to_dict(self) -> dict:
        d = asdict(self)
        if self.evidence_profile:
            d["evidence_profile"] = self.evidence_profile.to_dict()
        return d


@dataclass
class BlindTestSuite:
    """Aggregate results from multiple blind tests."""
    results: List[BlindTestResult] = field(default_factory=list)
    overall_direction_accuracy: float = 0.0
    mean_absolute_error: float = 0.0
    turning_point_detection_rate: float = 0.0
    run_timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> dict:
        return {
            "results": [r.to_dict() for r in self.results],
            "overall_direction_accuracy": self.overall_direction_accuracy,
            "mean_absolute_error": self.mean_absolute_error,
            "turning_point_detection_rate": self.turning_point_detection_rate,
            "run_timestamp": self.run_timestamp,
        }


# ---------------------------------------------------------------------------
# §5  System Fragility
# ---------------------------------------------------------------------------

@dataclass
class FragilityNode:
    """Impact of removing a structural node."""
    node_id: str
    node_type: str               # "paper" | "institution" | "field" | "time_point"
    impact_on_volatility: float  # delta %
    impact_on_innovation: float  # delta %
    impact_on_health: float      # delta %
    composite_fragility: float   # 0.0 – 1.0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class FragilityMap:
    """Full fragility analysis output."""
    nodes: List[FragilityNode] = field(default_factory=list)
    most_fragile_node: Optional[str] = None
    system_antifragility_score: float = 0.0  # 0 = fragile, 1 = robust
    heatmap_data: Dict[str, List[float]] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "nodes": [n.to_dict() for n in self.nodes],
            "most_fragile_node": self.most_fragile_node,
            "system_antifragility_score": self.system_antifragility_score,
            "heatmap_data": self.heatmap_data,
        }


# ---------------------------------------------------------------------------
# §6  Metric Fatigue
# ---------------------------------------------------------------------------

@dataclass
class MetricFatigueAlert:
    """Warning that a metric is losing independent information value."""
    metric_pair: tuple             # (metric_a, metric_b)
    correlation: float             # current correlation
    baseline_correlation: float    # historical baseline
    correlation_change: float
    alert_type: str                # "redundancy" | "goodhart" | "collapse"
    severity: str                  # "low" | "medium" | "high" | "critical"
    description: str = ""

    def to_dict(self) -> dict:
        d = asdict(self)
        d["metric_pair"] = list(self.metric_pair)
        return d


@dataclass
class MetricFatigueReport:
    """Automatic scan for metric degradation."""
    alerts: List[MetricFatigueAlert] = field(default_factory=list)
    correlation_matrix_current: Dict[str, Dict[str, float]] = field(default_factory=dict)
    correlation_matrix_baseline: Dict[str, Dict[str, float]] = field(default_factory=dict)
    overall_redundancy_score: float = 0.0   # 0 = all independent, 1 = fully redundant
    goodhart_risk_score: float = 0.0
    scan_timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> dict:
        return {
            "alerts": [a.to_dict() for a in self.alerts],
            "correlation_matrix_current": self.correlation_matrix_current,
            "overall_redundancy_score": self.overall_redundancy_score,
            "goodhart_risk_score": self.goodhart_risk_score,
            "scan_timestamp": self.scan_timestamp,
        }


# =========================================================================
# §10–§16  System Health / Meta-Monitoring Layer
# =========================================================================
# These structures support the seven meta-monitoring capabilities:
#   §10 Bug Attribution Minimizer
#   §11 Decision Inertia Monitor
#   §12 Assumption Drift Tracker
#   §13 Silent Failure Detector
#   §14 Meta-Consistency Check
#   §15 Versioned Reasoning Snapshot
#   §16 "No New Feature Needed" Self-Check
# All modules are observational only — they never modify core logic.
# =========================================================================


# ---------------------------------------------------------------------------
# §10  Bug Attribution Minimizer
# ---------------------------------------------------------------------------

class AnomalySource(Enum):
    """Root cause category for a detected anomaly."""
    DATA_ANOMALY = "data_anomaly"
    MODEL_INSTABILITY = "model_instability"
    METRIC_CONFLICT = "metric_conflict"
    ASSUMPTION_FAILURE = "assumption_failure"


class FixUrgency(Enum):
    """Whether a detected anomaly must be fixed or can be tolerated."""
    MUST_FIX = "must_fix"
    TOLERABLE = "tolerable"
    MONITOR = "monitor"


@dataclass
class BugAttribution:
    """Single anomaly attribution entry."""
    description: str
    source: AnomalySource
    urgency: FixUrgency
    suggested_fix: str          # minimal repair path
    affected_modules: List[str] = field(default_factory=list)
    numeric_evidence: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["source"] = self.source.value
        d["urgency"] = self.urgency.value
        return d


@dataclass
class BugAttributionReport:
    """Aggregate anomaly scan output."""
    attributions: List[BugAttribution] = field(default_factory=list)
    scan_timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

    @property
    def must_fix_count(self) -> int:
        return sum(1 for a in self.attributions if a.urgency == FixUrgency.MUST_FIX)

    def to_dict(self) -> dict:
        return {
            "attributions": [a.to_dict() for a in self.attributions],
            "must_fix_count": self.must_fix_count,
            "scan_timestamp": self.scan_timestamp,
        }


# ---------------------------------------------------------------------------
# §11  Decision Inertia Monitor
# ---------------------------------------------------------------------------

@dataclass
class InertiaAlert:
    """A single instance of detected decision inertia."""
    description: str
    inertia_type: str           # "risk_level_stale" | "direction_locked" | "slow_reaction"
    cause: str                  # "data_stale" | "model_conservative" | "weight_structure"
    stale_periods: int = 0      # how many consecutive periods the output was unchanged
    severity: str = "low"       # "low" | "medium" | "high"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class InertiaReport:
    """Decision inertia scan results."""
    alerts: List[InertiaAlert] = field(default_factory=list)
    overall_inertia_score: float = 0.0  # 0 = responsive, 1 = fully inert
    scan_timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> dict:
        return {
            "alerts": [a.to_dict() for a in self.alerts],
            "overall_inertia_score": self.overall_inertia_score,
            "scan_timestamp": self.scan_timestamp,
        }


# ---------------------------------------------------------------------------
# §12  Assumption Drift Tracker
# ---------------------------------------------------------------------------

@dataclass
class AssumptionDrift:
    """Tracks how a single assumption has shifted over time."""
    assumption_description: str
    original_validity: float          # 0.0 – 1.0 when first established
    current_validity: float           # 0.0 – 1.0 now
    drift_magnitude: float            # |original - current|
    conclusion_still_holds: bool      # is the downstream conclusion still standing?
    implicit_failure: bool            # conclusion holds BUT assumption has eroded
    related_variables: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class AssumptionDriftReport:
    """Full assumption drift scan."""
    drifts: List[AssumptionDrift] = field(default_factory=list)
    implicit_failure_count: int = 0
    scan_timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> dict:
        return {
            "drifts": [d.to_dict() for d in self.drifts],
            "implicit_failure_count": self.implicit_failure_count,
            "scan_timestamp": self.scan_timestamp,
        }


# ---------------------------------------------------------------------------
# §13  Silent Failure Detector
# ---------------------------------------------------------------------------

@dataclass
class SilentFailureAlert:
    """Detected instance of a seemingly-normal but meaningless output."""
    description: str
    failure_type: str   # "explanation_repetition" | "neutral_drift" | "zero_information_gain"
    severity: str = "medium"
    evidence: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class SilentFailureReport:
    """Aggregate silent failure scan."""
    alerts: List[SilentFailureAlert] = field(default_factory=list)
    degraded: bool = False              # True if system is in degraded-output state
    scan_timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> dict:
        return {
            "alerts": [a.to_dict() for a in self.alerts],
            "degraded": self.degraded,
            "scan_timestamp": self.scan_timestamp,
        }


# ---------------------------------------------------------------------------
# §14  Meta-Consistency Check
# ---------------------------------------------------------------------------

@dataclass
class ConsistencyViolation:
    """A single cross-module consistency violation."""
    description: str
    module_a: str
    module_b: str
    violation_type: str     # "conclusion_evidence_mismatch" | "refusal_unknowns_mismatch"
                            # | "counterfactual_contradiction" | "structural_conflict"
    severity: str = "medium"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class MetaConsistencyReport:
    """Cross-module consistency audit."""
    violations: List[ConsistencyViolation] = field(default_factory=list)
    strong_conclusion_blocked: bool = False
    scan_timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> dict:
        return {
            "violations": [v.to_dict() for v in self.violations],
            "strong_conclusion_blocked": self.strong_conclusion_blocked,
            "scan_timestamp": self.scan_timestamp,
        }


# ---------------------------------------------------------------------------
# §15  Versioned Reasoning Snapshot
# ---------------------------------------------------------------------------

@dataclass
class ReasoningSnapshot:
    """
    Immutable snapshot of a single analysis run.
    For post-hoc audit and causal debugging — NOT used in real-time inference.
    """
    snapshot_id: str = ""
    trace_id: str = ""
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

    # Input state
    data_hash: str = ""                # SHA-256 of input df
    data_rows: int = 0
    data_columns: List[str] = field(default_factory=list)

    # Key intermediate judgments
    conclusion_level: str = ""
    evidence_summary: Dict[str, float] = field(default_factory=dict)
    disagreement_index: float = 0.0
    adversarial_strength: float = 0.0
    refusal_triggered: bool = False
    meta_consistency_violations: int = 0

    # Module versions (for reproducibility)
    system_version: str = "v5.1"

    def __post_init__(self):
        if not self.snapshot_id:
            raw = f"{self.trace_id}:{self.timestamp}:{self.data_hash}"
            self.snapshot_id = hashlib.sha256(raw.encode()).hexdigest()[:20]

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)


# ---------------------------------------------------------------------------
# §16  "No New Feature Needed" Self-Check
# ---------------------------------------------------------------------------

@dataclass
class SelfCheckItem:
    """Result of a single self-check question."""
    question: str
    answer: bool            # True = problem detected
    explanation: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class SelfCheckReport:
    """Pre-merge self-check audit."""
    items: List[SelfCheckItem] = field(default_factory=list)
    merge_allowed: bool = True
    scan_timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> dict:
        return {
            "items": [i.to_dict() for i in self.items],
            "merge_allowed": self.merge_allowed,
            "scan_timestamp": self.scan_timestamp,
        }


# ---------------------------------------------------------------------------
# §10-§16 Aggregated System Health Report
# ---------------------------------------------------------------------------

@dataclass
class SystemHealthReport:
    """
    Top-level container for all meta-monitoring outputs.
    All sub-reports are optional — modules can be individually disabled.
    """
    bug_attribution: Optional[BugAttributionReport] = None
    inertia: Optional[InertiaReport] = None
    assumption_drift: Optional[AssumptionDriftReport] = None
    silent_failure: Optional[SilentFailureReport] = None
    meta_consistency: Optional[MetaConsistencyReport] = None
    snapshot: Optional[ReasoningSnapshot] = None
    self_check: Optional[SelfCheckReport] = None
    generated_at: str = field(default_factory=lambda: datetime.now().isoformat())

    @property
    def total_issues(self) -> int:
        n = 0
        if self.bug_attribution:
            n += len(self.bug_attribution.attributions)
        if self.inertia:
            n += len(self.inertia.alerts)
        if self.assumption_drift:
            n += self.assumption_drift.implicit_failure_count
        if self.silent_failure:
            n += len(self.silent_failure.alerts)
        if self.meta_consistency:
            n += len(self.meta_consistency.violations)
        return n

    def to_dict(self) -> dict:
        return {
            "bug_attribution": self.bug_attribution.to_dict() if self.bug_attribution else None,
            "inertia": self.inertia.to_dict() if self.inertia else None,
            "assumption_drift": self.assumption_drift.to_dict() if self.assumption_drift else None,
            "silent_failure": self.silent_failure.to_dict() if self.silent_failure else None,
            "meta_consistency": self.meta_consistency.to_dict() if self.meta_consistency else None,
            "snapshot": self.snapshot.to_dict() if self.snapshot else None,
            "self_check": self.self_check.to_dict() if self.self_check else None,
            "total_issues": self.total_issues,
            "generated_at": self.generated_at,
        }
