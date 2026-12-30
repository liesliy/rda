"""Four-tier verdict classification rules (v0.9).

v0.9 changes (Phase 1):
  - CRITICAL_METRICS: add ``video_frame_integrity`` (was computed but not in the list).
  - REVIEW_METRICS renamed to DIAGNOSTIC_METRICS: these produce diagnostic
    findings but do NOT affect the episode verdict (PASS/EXCLUDE only).
  - Removed ``distribution`` and ``coverage`` from DIAGNOSTIC_METRICS — they
    are Dataset Profile metrics (dataset-level, not per-episode).
  - Added DATASET_PROFILE_METRICS constant.
  - classify_episode(): simplified — only CRITICAL metrics affect verdict.
    REVIEW verdict is now triggered only by conditional critical findings
    (e.g., joint_limit with uncertain limit_source).
  - compute_behavior_severity(): fixed distribution/coverage field mapping bug.
  - upgrade_verdict_by_behavior(): now opt-in (enabled=False by default).

v0.9.17 changes:
  - Added FROZEN_EPISODE_EMR_THRESHOLD and check_frozen_episode() to restore
    frozen episode detection (regression fix from v0.9.7).
  - Updated behavior severity brackets for action_discontinuity based on
    ArmnetBench calibration (Youden's J optimal threshold = 15.5 spikes).

Each episode is classified into one of three tiers based on metric results:

- **PASS**: All critical metrics pass; the episode is ready for training.
- **REVIEW**: Conditional critical findings detected (e.g., joint_limit with
  uncertain limits); human review is recommended.
- **EXCLUDE**: One or more critical metrics failed hard; the episode should be
  excluded from training.

Metric names follow the V0.9 Technical Specification.
"""
from __future__ import annotations

from enum import Enum
from typing import Dict, List, Optional, Sequence

from rda.metrics.base import MetricResult, MetricAvailability, Verifiability


class AuditVerdict(str, Enum):
    """Four-tier audit classification (REQ-15).

    ``UNVERIFIABLE`` was added because a binary pass/fail cannot express the
    most dangerous outcome in practice: *we did not look*. Previously a dataset
    whose videos were never downloaded produced ``PASS`` with exit 0, and a
    dataset missing two of three cameras produced ``EXCLUDE`` with exit 2 —
    both wrong, in opposite directions, from the same root cause.

    Priority when several signals fire: **EXCLUDE > UNVERIFIABLE > REVIEW >
    PASS**. UNVERIFIABLE ranks below EXCLUDE on purpose: a dataset that is
    demonstrably corrupt is worse than one whose corruption could not be
    checked.
    """

    PASS = "PASS"
    REVIEW = "REVIEW"
    EXCLUDE = "EXCLUDE"
    UNVERIFIABLE = "UNVERIFIABLE"

    def __str__(self) -> str:  # noqa: D401
        return self.value


# ---------------------------------------------------------------------------
# Integrity Gate — CRITICAL metrics
# ---------------------------------------------------------------------------
# These correspond to deterministic, unambiguous data corruption.
# A failure in any of these triggers EXCLUDE (or REVIEW for conditional
# cases like joint_limit with uncertain limit_source).
#
# v0.9 changes:
#   - Added: video_frame_integrity (was computed in codebase but missing
#     from this list — preflight.py noted this gap).
#   - Renamed: video_stream_sync → video_stream_presence (presence-only check)

CRITICAL_METRICS: List[str] = [
    "missing_dropout",          # Critical frame loss
    "invalid_values",           # NaN/Inf (data structurally broken)
    "schema_consistency",       # Shape/dtype mismatch across features
    "timestamp_validity",       # Non-monotonic or negative time deltas
    "joint_limit",              # Joints outside mechanical limits
    "video_freeze",             # Camera drop-out (identical frames while arm moves)
    "video_timestamp_alignment",# Video/parquet timeline span divergence
    "video_stream_presence",    # Multi-camera presence check (v0.9: split from video_stream_sync)
    "video_frame_integrity",    # MP4 frame count vs parquet mismatch (NEW in v0.9)
    "_loader_truncation_guard", # Synthetic L1 guard: partial parquet tail truncation / frame loss
]


def critical_with(extra: Sequence[str]) -> List[str]:
    """Return CRITICAL_METRICS extended with ``extra`` metric names.

    Used by ``--pii-strict`` to promote WARNING-level metrics into the
    acceptance gate **for that run only**. They are deliberately NOT added
    to :data:`CRITICAL_METRICS` itself: doing so would make the default
    verdict depend on a heuristic detector, so a false positive would
    silently EXCLUDE usable data. Promotion must be an explicit operator
    decision, recorded in the command that produced the report.
    """
    out = list(CRITICAL_METRICS)
    for n in extra:
        if n not in out:
            out.append(n)
    return out


# ---------------------------------------------------------------------------
# Trajectory Diagnostics — DIAGNOSTIC metrics
# ---------------------------------------------------------------------------
# These are statistical anomalies — unusual but not definitively broken.
# In v0.9 they produce diagnostic findings (measurement + finding text)
# but do NOT affect the episode verdict by default.
#
# v0.9 changes:
#   - Renamed from REVIEW_METRICS to DIAGNOSTIC_METRICS
#   - Removed distribution, coverage (moved to Dataset Profile — dataset-level)

DIAGNOSTIC_METRICS: List[str] = [
    "sensor_synchronization",   # Multi-sensor temporal offset
    "sampling_jitter",          # Irregular sampling intervals
    "velocity_acceleration",    # Kinematic anomalies (MAD z-score spikes)
    "action_discontinuity",     # Action trajectory discontinuities
    "idle_ratio",               # Low motion density
    "visual_quality",           # Blur/exposure/contrast issues
    "video_stream_span_consistency",    # Cross-camera span consistency (v0.9: split from video_stream_sync)
    "video_stream_temporal_offset",     # Frame-level pairwise temporal offset (v0.9: split from video_stream_sync)
    "video_stream_temporal_drift",      # Clock drift rate between cameras (v0.9: split from video_stream_sync)
    "channel_freeze",           # Relative single-channel freeze (non-veto OBSERVATION)
]

# Backward compatibility alias — deprecated, will be removed in v1.0
REVIEW_METRICS: List[str] = DIAGNOSTIC_METRICS


# ---------------------------------------------------------------------------
# Dataset Profile metrics (dataset-level, not per-episode verdict)
# ---------------------------------------------------------------------------
# These are computed at the dataset level and do NOT participate in
# per-episode verdict classification.

DATASET_PROFILE_METRICS: List[str] = [
    "distribution",             # Action/trajectory statistical distribution
    "coverage",                 # State-space occupancy analysis
    "temporal_structure",       # Temporal structure / idle structure (renamed from temporal_sufficiency)
]


# ---------------------------------------------------------------------------
# Frozen Episode Detection (v0.9.17 regression fix)
# ---------------------------------------------------------------------------
# In v0.5.4, idle_ratio was in REVIEW_METRICS and would escalate frozen
# episodes (effective_motion_ratio ≈ 0) to REVIEW. In v0.9, idle_ratio was
# moved to DIAGNOSTIC_METRICS, breaking this detection.
#
# Calibration data (ArmnetBench, 2499 episodes, SO-101):
#   - Blind test frozen episodes: EMR = 0% (injected, motion = 0)
#   - ArmnetBench minimum EMR: 0.023 (success), 0.026 (failure)
#   - Benchmark datasets minimum median EMR: ~5.3% (imperialcollege_sawyer)
#
# Threshold: EMR < 0.02 catches frozen episodes (EMR=0) with 0 false
# positives on both ArmnetBench (min=0.023) and all 14 benchmark datasets.
#
# Reference: scripts/calibrate_thresholds.py, ArmnetBench full calibration.

FROZEN_EPISODE_EMR_THRESHOLD: float = 0.02

# FEAT-20261206-01 (D-3): frozen detection is per EMR source.
#   - "action": 0.02, calibrated on **action** EMR (ArmnetBench; the
#     0.023 / 0.026 figures in the comment block above are calibration
#     *observations*, not thresholds). Unchanged from v0.12.3.
#   - "state": no calibration data exists for state-derived EMR
#     [TO-CONFIRM]. It must NOT reuse the action threshold 0.02, so state
#     sourced measurements do not participate in frozen detection until a
#     state-side threshold is calibrated.
FROZEN_EPISODE_EMR_THRESHOLDS: Dict[str, Optional[float]] = {
    "action": FROZEN_EPISODE_EMR_THRESHOLD,
    "state": None,  # [TO-CONFIRM] no calibration; state EMR must not reuse 0.02
}


def classify_episode(
    metric_results: Sequence[MetricResult],
    critical_metrics: Sequence[str] | None = None,
    diagnostic_metrics: Sequence[str] | None = None,
) -> AuditVerdict:
    """Classify an episode based on its metric results.

    v0.9: Diagnostic metrics no longer trigger REVIEW verdict.
    Only CRITICAL metrics can trigger EXCLUDE. REVIEW is now only
    triggered by conditional findings within critical metrics
    (e.g., joint_limit with uncertain limit_source).

    Args:
        metric_results: List of MetricResult from all computed metrics.
        critical_metrics: Metric names whose failure means EXCLUDE (or
            REVIEW if the metric's assessment status is "review").
            Defaults to :data:`CRITICAL_METRICS`.
        diagnostic_metrics: Kept for API backward compatibility. In v0.9,
            these metrics produce findings but do NOT affect the verdict.

    Returns:
        AuditVerdict: PASS, REVIEW, or EXCLUDE.
    """
    critical = set(critical_metrics) if critical_metrics is not None else set(CRITICAL_METRICS)

    # Collect critical metrics that have findings, and those that could not
    # be judged at all (REQ-15).
    failed_critical = set()
    review_only_metrics = set()
    unverifiable_critical = set()
    for r in metric_results:
        # REQ-15: verifiability is examined *before* availability. A metric whose
        # input is missing locally must not fall through to the generic "N/A → exempt"
        # branch — that exemption is precisely what turned "videos never downloaded"
        # into a silent PASS.
        if r.verifiability == Verifiability.NOT_APPLICABLE:
            continue  # genuinely meaningless for this kind of data — exempt
        if r.verifiability == Verifiability.UNVERIFIABLE:
            if r.name in critical:
                unverifiable_critical.add(r.name)
            continue  # "not judged" — neither passed nor failed
        if r.availability != MetricAvailability.AVAILABLE:
            continue  # N/A / error metrics don't affect verdict
        if not r.has_finding:
            continue  # metric found no issue
        if r.name not in critical:
            continue  # diagnostic/dataset metrics don't affect verdict
        failed_critical.add(r.name)
        # Some critical metrics can produce REVIEW instead of EXCLUDE
        # based on their assessment status (e.g., joint_limit with
        # uncertain limit_source)
        if r.assessment.get("status") == "review":
            review_only_metrics.add(r.name)

    # Priority: EXCLUDE > UNVERIFIABLE > REVIEW > PASS
    if failed_critical:
        # If ALL failed critical metrics are REVIEW-level (not hard EXCLUDE), return REVIEW
        if failed_critical == review_only_metrics:
            # Soft findings only — but if part of the data was never checked,
            # the honest answer is "incomplete", not "review".
            return AuditVerdict.UNVERIFIABLE if unverifiable_critical else AuditVerdict.REVIEW

        # Otherwise, at least one metric has a hard EXCLUDE finding
        return AuditVerdict.EXCLUDE

    if unverifiable_critical:
        # Nothing was found wrong, but something could not be checked.
        # Explicitly NOT a pass.
        return AuditVerdict.UNVERIFIABLE

    return AuditVerdict.PASS


def get_exclude_reasons(
    metric_results: Sequence[MetricResult],
    critical_metrics: Sequence[str] | None = None,
) -> List[str]:
    """Return human-readable reasons for EXCLUDE verdict triggers.

    For each critical metric that caused an EXCLUDE (i.e. has a finding
    and its assessment status is not "review"), returns a string like
    ``"video_stream_presence (L1): Camera stream(s) missing or unreadable"``.

    Only meaningful when the overall verdict is EXCLUDE. For PASS or REVIEW
    verdicts, this returns an empty list.

    Args:
        metric_results: List of MetricResult from all computed metrics.
        critical_metrics: Metric names considered critical. Defaults to
            :data:`CRITICAL_METRICS`.

    Returns:
        List of reason strings for each EXCLUDE-triggering metric.
    """
    critical = set(critical_metrics) if critical_metrics is not None else set(CRITICAL_METRICS)
    reasons: List[str] = []
    for r in metric_results:
        if r.availability != MetricAvailability.AVAILABLE:
            continue
        if not r.has_finding:
            continue
        if r.name not in critical:
            continue
        # REVIEW-level findings don't trigger EXCLUDE, skip them
        if r.assessment.get("status") == "review":
            continue
        # This metric caused an EXCLUDE — build a readable reason
        reason_text = r.assessment.get("reason", "") or r.message or r.name
        reasons.append(f"{r.name} (L1): {reason_text}")
    return reasons


def get_unverifiable_reasons(
    metric_results: Sequence[MetricResult],
    critical_metrics: Sequence[str] | None = None,
) -> List[str]:
    """Return human-readable reasons for UNVERIFIABLE verdicts (REQ-15).

    Lists the critical metrics that could not be judged because required input
    was absent locally, in the same ``"<name> (L1): <reason>"`` shape as
    :func:`get_exclude_reasons` so report and UI code can share the rendering.

    Only meaningful when the overall verdict is UNVERIFIABLE. Returns an empty
    list otherwise.

    Args:
        metric_results: List of MetricResult from all computed metrics.
        critical_metrics: Metric names considered critical. Defaults to
            :data:`CRITICAL_METRICS`.

    Returns:
        List of reason strings for each unverifiable critical metric.
    """
    critical = set(critical_metrics) if critical_metrics is not None else set(CRITICAL_METRICS)
    reasons: List[str] = []
    for r in metric_results:
        if r.verifiability != Verifiability.UNVERIFIABLE:
            continue
        if r.name not in critical:
            continue
        reason_text = r.assessment.get("reason", "") or r.message or r.name
        reasons.append(f"{r.name} (L1): {reason_text}")
    return reasons


def compute_behavior_severity(
    metric_results: Sequence[MetricResult],
) -> tuple[float, list[dict]]:
    """Compute behavioral severity score (0-100) from metric measurements.

    Even though behavioral/diagnostic metrics are observational (always pass),
    their raw measurements contain meaningful signals about data quality.
    This function aggregates those signals into a severity score AND
    generates findings for explainability.

    v0.9 fix: The ``distribution`` branch previously read ``occupancy_rate``
    from the ``distribution`` metric, but that field actually lives on the
    ``coverage`` metric. Now correctly reads from ``coverage``.

    Returns:
        Tuple of (severity_score, findings_list) where findings_list contains
        dicts with keys: metric, severity, reason, measurement_value

    Severity factors (each 0-40 points, capped at 100 total):
    - Low effective_motion_ratio (stuck/frozen indicator)
    - High action discontinuity spike count (jitter indicator)
    - Low state-space coverage / abnormal distribution
    """
    severity = 0.0
    findings = []

    for m in metric_results:
        if m.availability.value != "available":
            continue
        meas = m.measurement

        if m.name == "idle_ratio":
            eff = meas.get("effective_motion_ratio", 1.0)
            if eff < 0.1:
                severity += 40  # Frozen / severely stuck
                findings.append({
                    "metric": "idle_ratio",
                    "severity": 40,
                    "reason": f"Effective motion ratio {eff:.3f} < 0.1: frozen/severely stuck behavior detected",
                    "measurement_value": eff,
                })
            elif eff < 0.2:
                severity += 30  # Very low motion
                findings.append({
                    "metric": "idle_ratio",
                    "severity": 30,
                    "reason": f"Effective motion ratio {eff:.3f} < 0.2: very low motion, possible stuck pattern",
                    "measurement_value": eff,
                })
            elif eff < 0.3:
                severity += 20  # Low motion (Stuck-like)
                findings.append({
                    "metric": "idle_ratio",
                    "severity": 20,
                    "reason": f"Effective motion ratio {eff:.3f} < 0.3: low motion, stuck-like behavior",
                    "measurement_value": eff,
                })
            elif eff < 0.5:
                severity += 10  # Somewhat low
                findings.append({
                    "metric": "idle_ratio",
                    "severity": 10,
                    "reason": f"Effective motion ratio {eff:.3f} < 0.5: somewhat low motion",
                    "measurement_value": eff,
                })

        elif m.name == "action_discontinuity":
            spikes = meas.get("spike_count", 0)
            # v0.9.17: Thresholds calibrated on ArmnetBench (SO-101, 2499 eps).
            # Youden optimal spike_count = 15.5 (J=0.59, AUC=0.86).
            # Success: P75=13; Failure: median=27, P25=18, P75=37.
            if spikes > 37:
                severity += 30  # Extreme jitter (above failure P75)
                findings.append({
                    "metric": "action_discontinuity",
                    "severity": 30,
                    "reason": f"Spike count {spikes} > 37: extreme action discontinuity (above failure P75 in ArmnetBench calibration)",
                    "measurement_value": spikes,
                })
            elif spikes > 27:
                severity += 20  # High jitter (above failure median)
                findings.append({
                    "metric": "action_discontinuity",
                    "severity": 20,
                    "reason": f"Spike count {spikes} > 27: high action discontinuity (above failure median in ArmnetBench calibration)",
                    "measurement_value": spikes,
                })
            elif spikes > 16:
                severity += 10  # Moderate jitter (above Youden optimal threshold)
                findings.append({
                    "metric": "action_discontinuity",
                    "severity": 10,
                    "reason": f"Spike count {spikes} > 16: moderate action discontinuity (above Youden optimal threshold)",
                    "measurement_value": spikes,
                })

        elif m.name == "sampling_jitter":
            jr = meas.get("jitter_ratio", 0.0)
            if jr > 0.3:
                severity += 30
                findings.append({
                    "metric": "sampling_jitter",
                    "severity": 30,
                    "reason": f"Jitter ratio {jr:.2f} > 0.3: severe sampling irregularity",
                    "measurement_value": jr,
                })
            elif jr > 0.1:
                severity += 10
                findings.append({
                    "metric": "sampling_jitter",
                    "severity": 10,
                    "reason": f"Jitter ratio {jr:.2f} > 0.1: moderate sampling irregularity",
                    "measurement_value": jr,
                })

        # v0.9 fix: was reading occupancy_rate from 'distribution' metric,
        # but occupancy_rate is a field of the 'coverage' metric.
        elif m.name == "coverage":
            occ = meas.get("occupancy_rate", 1.0)
            if occ < 0.05:
                severity += 30  # Extremely low coverage
                findings.append({
                    "metric": "coverage",
                    "severity": 30,
                    "reason": f"Occupancy rate {occ:.3f} < 0.05: extremely low state-space coverage",
                    "measurement_value": occ,
                })
            elif occ < 0.1:
                severity += 20  # Very low coverage
                findings.append({
                    "metric": "coverage",
                    "severity": 20,
                    "reason": f"Occupancy rate {occ:.3f} < 0.1: very low state-space coverage",
                    "measurement_value": occ,
                })
            elif occ < 0.2:
                severity += 10  # Low coverage
                findings.append({
                    "metric": "coverage",
                    "severity": 10,
                    "reason": f"Occupancy rate {occ:.3f} < 0.2: low state-space coverage",
                    "measurement_value": occ,
                })

    return min(severity, 100.0), findings


def upgrade_verdict_by_behavior(
    verdict: AuditVerdict,
    metric_results: Sequence[MetricResult],
    enabled: bool = False,
) -> AuditVerdict:
    """Upgrade verdict if behavioral anomalies are detected.

    v0.9: This is now opt-in (enabled=False by default). In v0.8 it was
    always active, which caused confusion — diagnostic metrics were
    silently upgrading PASS to REVIEW. Now it's explicit.

    If the rule-based verdict is PASS but behavior severity >= 20,
    upgrade to REVIEW. Higher severity stays REVIEW (not EXCLUDE)
    because behavioral anomalies are soft signals, not hard corruption.

    Args:
        verdict: The current rule-based verdict.
        metric_results: All metric results for the episode.
        enabled: Whether to enable behavior-based verdict upgrade.
            Default False (v0.9 behavior).

    Returns:
        AuditVerdict: Possibly upgraded verdict.
    """
    if not enabled:
        return verdict

    if verdict != AuditVerdict.PASS:
        return verdict  # Already REVIEW or EXCLUDE, don't downgrade

    severity, _ = compute_behavior_severity(metric_results)
    if severity >= 20:
        return AuditVerdict.REVIEW

    return verdict


def check_frozen_episode(
    verdict: AuditVerdict,
    metric_results: Sequence[MetricResult],
    emr_threshold: Optional[float] = None,
) -> AuditVerdict:
    """Upgrade verdict to REVIEW if the episode appears frozen.

    v0.9.17 regression fix: In v0.5.4, idle_ratio findings would escalate
    frozen episodes (motion ≈ 0%) to REVIEW. In v0.9, idle_ratio became
    DIAGNOSTIC and lost its verdict influence. This function restores
    frozen episode detection as a targeted, always-on check.

    A "frozen" episode is one where effective_motion_ratio falls below the
    applicable threshold. FEAT-20261206-01 (D-3): the threshold is
    selected per EMR **source** via :data:`FROZEN_EPISODE_EMR_THRESHOLDS`,
    keyed on the idle_ratio measurement's ``motion_source``:

      - ``"action"`` (default when the key is absent, for backward
        compatibility with old reports and hand-constructed MetricResult):
        0.02, calibrated on ArmnetBench action EMR:
          - Blind test frozen episodes: EMR = 0%
          - ArmnetBench minimum real EMR: 0.023 (success), 0.026 (failure)
          - Benchmark datasets lowest median EMR: ~5.3% (imperialcollege_sawyer)
      - ``"state"``: no calibration data [TO-CONFIRM] — the entry is
        ``None`` and such measurements are skipped, never judged against
        the action threshold.

    Only upgrades PASS → REVIEW. Never downgrades or escalates to EXCLUDE.

    Args:
        verdict: Current rule-based verdict.
        metric_results: All metric results for the episode.
        emr_threshold: Optional explicit override. When ``None`` (default
            sentinel), the per-source lookup above applies. An explicit
            float overrides the table for every idle_ratio result.

    Returns:
        AuditVerdict: REVIEW if frozen and currently PASS, otherwise unchanged.
    """
    if verdict != AuditVerdict.PASS:
        return verdict  # Already REVIEW or EXCLUDE

    for m in metric_results:
        if m.name != "idle_ratio":
            continue
        if m.availability != MetricAvailability.AVAILABLE:
            continue
        emr = m.measurement.get("effective_motion_ratio")
        if emr is None:
            continue
        threshold = emr_threshold
        if threshold is None:
            # D-3: per-source lookup. Missing motion_source key → treated
            # as "action" (backward compatible with pre-separation data).
            source = m.measurement.get("motion_source", "action")
            threshold = FROZEN_EPISODE_EMR_THRESHOLDS.get(source)
        if threshold is None:
            continue  # source not calibrated (e.g. "state") — skip silently
        if float(emr) < float(threshold):
            return AuditVerdict.REVIEW

    return verdict
