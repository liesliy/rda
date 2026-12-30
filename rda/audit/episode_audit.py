"""Episode-level audit logic (v0.9).

The :class:`EpisodeAuditor` runs a set of metrics against a single episode
and produces an :class:`EpisodeAuditResult` with per-metric results and an
overall classification verdict.

v0.9 changes:
  - Diagnostic metrics (formerly REVIEW_METRICS) now produce findings
    attached to their MetricResult but do NOT trigger REVIEW verdict.
  - ``upgrade_verdict_by_behavior`` is now opt-in (disabled by default).
  - Diagnostic findings are attached to diagnostic metrics' MetricResult
    so they appear in reports without affecting the verdict.

P0-1: Reference Calibration Engine integration
-----------------------------------------------
When a :class:`~rda.calibration.BehavioralScorer` is provided (i.e. a
reference profile has been calibrated), each episode is also scored against
the reference distribution. Two integration points:

1. **Per-metric z-score / percentile**: Portable metrics get their
   ``z_score`` and ``percentile`` fields populated from the reference.
2. **Overall deviation score**: The result carries an aggregate
   ``deviation_score`` computed via PCA (or RMS fallback).

When no scorer is provided, the auditor falls back to the original
rule-based verdict — full backward compatibility.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from rda.audit.rules import (
    AuditVerdict,
    classify_episode,
    get_exclude_reasons,
    upgrade_verdict_by_behavior,
    check_frozen_episode,
    compute_behavior_severity,
    DIAGNOSTIC_METRICS,
)
from rda.io.schema import EpisodeData
from rda.metrics.base import MetricAvailability, MetricBase, MetricResult
from rda.audit.execution_tier import ExecutionTier, get_tier_config, filter_metrics_by_tier


# Mapping from portable metric name to the corresponding audit metric name
# (the one that computes it). Used to inject reference scores.
_PORTABLE_TO_METRIC: Dict[str, str] = {
    "duration_sec": "distribution",
    "spike_count": "action_discontinuity",
    "effective_motion_ratio": "idle_ratio",
}


def has_auditable_content(
    episode: EpisodeData,
    execution_tier: ExecutionTier | None = None,
) -> bool:
    """Return True when the episode carries something RDA will actually audit.

    v0.9.21 (P0-1). An episode can have frames while the loader resolved
    neither ``action`` columns, nor ``observation.*`` columns, nor any
    video stream. In that state most metrics return N/A, and
    :func:`~rda.audit.rules.classify_episode` — which deliberately skips
    non-available results — falls through to PASS. The audit silently did
    not happen, yet the CLI exits 0.

    The execution tier decides what *counts* as auditable, because it
    decides which metrics run at all:

    * ``NO_VIDEO`` — video metrics are skipped, so declared video features
      are **not** auditable. Without this rule, running ``--no-video`` on a
      video-only dataset (the documented workaround when videos are not
      downloaded) would silently audit nothing and still report PASS.
    * ``VIDEO_ONLY`` — only video metrics run, so robot features do not
      count; a dataset with no video streams audited nothing.
    * any other tier / ``None`` — both robot features and video features
      are auditable.

    Args:
        episode: The episode to inspect.
        execution_tier: Tier the audit is running under. ``None`` means
            "no tier filtering", i.e. all metrics run.

    Returns:
        True if at least one feature class that this tier will actually
        exercise was resolved by the loader.
    """
    if episode.num_frames <= 0:
        return False

    has_robot = bool(episode.action) or bool(episode.observation)
    has_video = bool((episode.meta or {}).get("video_features"))

    if execution_tier == ExecutionTier.VIDEO_ONLY:
        return has_video
    if execution_tier == ExecutionTier.NO_VIDEO:
        return has_robot
    return has_robot or has_video


@dataclass
class EpisodeAuditResult:
    """Result of auditing a single episode.

    Attributes:
        episode_index: Index of the audited episode.
        num_frames: Number of frames in the episode.
        metrics: Mapping from metric name to MetricResult.
        verdict: Final classification verdict (PASS / REVIEW / EXCLUDE).
        deviation_score: Primary deviation score relative to a reference
            profile (mirrors ``combined_score`` by default).
            ``None`` when no reference is available.
        deviation_method: How the deviation score was computed
            (``"pca"``, ``"rms"``, or ``None``).
        portable_score: Portable-only (Tier-1) deviation score.
            Cross-platform comparable.
        platform_score: Platform-specific deviation score. Only
            meaningful when the reference was calibrated on the same
            platform.
        combined_score: Combined deviation score (portable + platform).
            For same-platform deep dive.
        has_platform_metrics: Whether the reference profile contains
            platform-specific metrics (and therefore ``platform_score``
            is meaningful).
        exclude_reasons: Human-readable list of metrics and reasons
            that triggered the EXCLUDE verdict. Empty when verdict is
            PASS or REVIEW.
        has_auditable_content: Whether the loader resolved *anything*
            auditable for this episode (action / observation / video
            features). When False for every episode, the dataset-level
            report sets ``audit_effective = False`` and the CLI exits 3.
            Added in v0.9.21 (P0-1 / P0-2).
    """

    episode_index: int
    num_frames: int
    metrics: Dict[str, MetricResult] = field(default_factory=dict)
    verdict: AuditVerdict = AuditVerdict.PASS
    task_index: Optional[int] = None
    task_description: Optional[str] = None
    deviation_score: Optional[float] = None
    deviation_method: Optional[str] = None
    portable_score: Optional[float] = None
    platform_score: Optional[float] = None
    combined_score: Optional[float] = None
    has_platform_metrics: bool = False
    behavior_severity: float = 0.0
    exclude_reasons: List[str] = field(default_factory=list)
    has_auditable_content: bool = True


class EpisodeAuditor:
    """Runs a set of metrics against a single episode and classifies it.

    Args:
        metrics: List of metric instances to run. If ``None``, defaults
            to all registered metrics.
        scorer: Optional :class:`~rda.calibration.BehavioralScorer` for
            reference-based behavioral scoring. When provided, per-metric
            z-scores / percentiles and an overall deviation score are
            computed in addition to the rule-based verdict.
    """

    def __init__(
        self,
        metrics: Sequence[MetricBase] | None = None,
        scorer: object | None = None,
        execution_tier: object | None = None,
        metric_kwargs: Dict[str, Dict[str, Any]] | None = None,
        critical_metrics: Sequence[str] | None = None,
    ) -> None:
        """Initialize the episode auditor.

        Args:
            metrics: List of metric instances to run.
                If None, defaults to all registered metrics.
            scorer: Optional BehavioralScorer instance for reference-based
                deviation scoring. The type is ``object`` to avoid a
                hard import dependency on the calibration module.
            execution_tier: Execution tier for filtering metrics (v0.9.4).
                When provided, metrics are filtered according to the tier.
            metric_kwargs: Optional mapping from metric name to extra
                constructor keyword arguments. When a metric class is
                instantiated, any kwargs keyed by its ``name`` are passed
                through. This allows CLI-level options (e.g.
                ``freeze_motion_source`` for ``video_freeze``) to
                configure individual metrics without hard-coding them.
            critical_metrics: Optional override of the critical metric list
                used for verdict classification (v0.9.22). When None, the
                default :data:`~rda.audit.rules.CRITICAL_METRICS` applies.
                ``--pii-strict`` sets this to ``critical_with(["pii_scan"])``.
        """
        self.execution_tier = execution_tier
        self.critical_metrics = list(critical_metrics) if critical_metrics else None
        self._metric_kwargs = metric_kwargs or {}
        if metrics is None:
            from rda.metrics import ALL_METRICS

            metric_classes = list(ALL_METRICS)
        else:
            metric_classes = [type(m) for m in metrics]

        # Filter metrics by execution tier (D-17)
        if execution_tier is not None:
            all_names = {cls.name for cls in metric_classes}
            allowed_names = filter_metrics_by_tier(all_names, execution_tier)
            metric_classes = [cls for cls in metric_classes if cls.name in allowed_names]

        self.metrics: List[MetricBase] = [
            cls(**self._metric_kwargs.get(cls.name, {}))
            for cls in metric_classes
        ]
        self.scorer = scorer

    def audit(self, episode: EpisodeData) -> EpisodeAuditResult:
        """Run all metrics on an episode and return the audit result.

        Args:
            episode: The episode data to audit.

        Returns:
            EpisodeAuditResult with per-metric results, overall verdict,
            and (when a scorer is configured) reference-based deviation
            scores.
        """
        metric_results: Dict[str, MetricResult] = {}
        for metric in self.metrics:
            try:
                result = metric.compute(episode)
            except Exception as exc:
                # Single metric failure must not abort the entire audit.
                # Record as ERROR so it's visible in the report but doesn't
                # affect the verdict (skipped metrics are ignored by classify_episode).
                result = MetricResult.make_error(
                    name=metric.name,
                    reason=f"metric_computation_error: {type(exc).__name__}: {exc}",
                    message=f"Metric {metric.name} failed with {type(exc).__name__}; skipped.",
                )
            metric_results[result.name] = result

        # --- Reference-calibrated scoring (P0-1) ---
        deviation_score: Optional[float] = None
        deviation_method: Optional[str] = None
        portable_score: Optional[float] = None
        platform_score: Optional[float] = None
        combined_score: Optional[float] = None
        has_platform_metrics: bool = False

        if self.scorer is not None:
            behavior = self.scorer.score_episode(episode)
            deviation_score = behavior.deviation_score
            deviation_method = behavior.method
            portable_score = behavior.portable_score
            platform_score = behavior.platform_score
            combined_score = behavior.combined_score
            has_platform_metrics = behavior.has_platform_metrics

            # Inject z-score and percentile into corresponding metric results
            for portable_name, metric_name in _PORTABLE_TO_METRIC.items():
                if metric_name not in metric_results:
                    continue
                z = behavior.metric_scores.get(portable_name)
                if z is None:
                    continue
                # Approximate per-metric percentile from the profile
                pct = self._approx_percentile_for_metric(
                    portable_name, z
                )
                old = metric_results[metric_name]
                metric_results[metric_name] = old.with_reference_score(z, pct)

        # Partial parquet tail truncation (AC-5/AC-6) is a
        # real L1 integrity fault (declared frames > recovered frames), not
        # an "unsupported schema dialect" or "no auditable content". Inject
        # the guard only when a genuine prefix was recovered and audited;
        # total truncation (0 frames) is left to the zero-frame guard so
        # audit_effective=False / exit 3 still fires.
        trunc = (episode.meta or {}).get("loader_truncation")
        if (
            isinstance(trunc, dict)
            and episode.num_frames > 0
            and has_auditable_content(episode, self.execution_tier)
            and int(trunc.get("recovered_frames", episode.num_frames)) > 0
        ):
            reason_code = trunc.get("reason_code", "PARQUET_TAIL_TRUNCATION")
            declared = int(trunc.get("declared_frames", episode.num_frames))
            recovered = int(trunc.get("recovered_frames", episode.num_frames))
            lost = max(0, declared - recovered)
            trunc_msg = (
                f"{reason_code}: tail-truncated parquet "
                f"({trunc.get('source_file', 'data file')}) — declared "
                f"{declared} frame(s), recovered {recovered}, lost {lost} "
                f"frame(s); footer damaged="
                f"{bool(trunc.get('footer_damaged', True))}. "
                "The intact prefix was audited; this is real frame loss "
                "at the file tail."
            )
            metric_results["_loader_truncation_guard"] = MetricResult(
                name="_loader_truncation_guard",
                availability=MetricAvailability.AVAILABLE,
                measurement={
                    "declared_frames": declared,
                    "recovered_frames": recovered,
                    "lost_frames": lost,
                    "recovered_row_groups": int(trunc.get("recovered_row_groups", 0)),
                    "declared_row_groups": int(trunc.get("declared_row_groups", 0) or 0),
                },
                assessment={
                    "status": "exclude",
                    "severity": "high",
                    "reason_code": reason_code,
                    "reason": trunc_msg,
                },
                details=dict(trunc),
                message=trunc_msg,
                has_finding=True,
            )

        # v0.9: Rule-based verdict — only CRITICAL metrics affect verdict.
        # Diagnostic metrics produce findings but don't change the verdict.
        # v0.9.22: critical list is overridable (--pii-strict promotes
        # pii_scan into the gate for that run only).
        verdict = classify_episode(
            list(metric_results.values()),
            critical_metrics=self.critical_metrics,
        )

        # v0.9: Behavior-aware verdict upgrade is now opt-in (disabled by default).
        verdict = upgrade_verdict_by_behavior(verdict, list(metric_results.values()))

        # v0.9.17: Frozen episode detection (regression fix).
        # Always-on check: if effective_motion_ratio < threshold, upgrade to REVIEW.
        verdict = check_frozen_episode(verdict, list(metric_results.values()))

        # Compute exclude reasons: list which L1 metrics triggered EXCLUDE.
        all_results = list(metric_results.values())
        exclude_reasons = (
            get_exclude_reasons(all_results, critical_metrics=self.critical_metrics)
            if verdict == AuditVerdict.EXCLUDE else []
        )

        # Compute behavior severity and generate findings for explainability.
        # v0.9: Diagnostic findings are attached to diagnostic metrics' MetricResult
        # so they appear in reports, but they don't affect the verdict.
        behavior_severity, behavior_findings = compute_behavior_severity(list(metric_results.values()))

        # Attach behavioral findings to the corresponding metric results
        # so they appear in the audit report with explanations.
        # v0.9: Only attach to DIAGNOSTIC_METRICS (not to critical metrics).
        diagnostic_set = set(DIAGNOSTIC_METRICS)
        for finding in behavior_findings:
            metric_name = finding["metric"]
            if metric_name not in diagnostic_set:
                continue
            if metric_name not in metric_results:
                continue
            old_result = metric_results[metric_name]
            # Create a new MetricResult with has_finding=True and updated assessment.
            # Note: has_finding is set to True, but classify_episode ignores
            # diagnostic metrics, so this does NOT affect the verdict.
            new_assessment = {
                "status": "review",
                "severity": "medium" if finding["severity"] >= 20 else "low",
                "reason": finding["reason"],
            }
            metric_results[metric_name] = MetricResult(
                name=old_result.name,
                availability=old_result.availability,
                measurement=dict(old_result.measurement),
                assessment=new_assessment,
                details=dict(old_result.details),
                message=old_result.message,
                z_score=old_result.z_score,
                percentile=old_result.percentile,
                has_finding=True,
            )

        # --- P0 fix (v0.9.21): "nothing was audited" must never look like PASS ---
        # The 0-frame guard below catches episodes with no frames. This one
        # catches the opposite failure: frames exist, but the loader resolved
        # no action / observation / video features at all. Most metrics go
        # N/A and classify_episode() — which skips N/A by design — returns
        # PASS. The audit never happened, yet the report says PASS.
        auditable = has_auditable_content(episode, self.execution_tier)
        if episode.num_frames > 0 and not auditable:
            # The wording has to match what actually happened — a guard that
            # misstates its own trigger is worse than no guard at all.
            if self.execution_tier == ExecutionTier.NO_VIDEO:
                _why = (
                    "no action/observation features were resolved and video "
                    "metrics are disabled by --no-video; nothing was audited"
                )
            elif self.execution_tier == ExecutionTier.VIDEO_ONLY:
                _why = (
                    "no video features were resolved and --video-only skips "
                    "all non-video metrics; nothing was audited"
                )
            else:
                _why = (
                    "no action, observation or video features were resolved — "
                    "unsupported schema dialect, or the loader failed to map "
                    "the data"
                )
            verdict = AuditVerdict.EXCLUDE
            exclude_reasons = [
                f"zero_content_guard (L1): Episode has frames but {_why}."
            ]
            metric_results["_zero_content_guard"] = MetricResult(
                name="_zero_content_guard",
                availability=MetricAvailability.AVAILABLE,
                measurement={
                    "num_frames": episode.num_frames,
                    "n_action_keys": len(episode.action or {}),
                    "n_observation_keys": len(episode.observation or {}),
                    "n_video_features": len(
                        (episode.meta or {}).get("video_features") or {}
                    ),
                },
                assessment={
                    "status": "fail",
                    "severity": "high",
                    "reason": (
                        f"{_why.capitalize()}. Most metrics were not "
                        "computable — this verdict means 'not audited', "
                        "not 'clean'."
                    ),
                },
                details={
                    "guard": "zero_content_exclusion",
                    "execution_tier": (
                        self.execution_tier.value
                        if self.execution_tier is not None
                        else None
                    ),
                },
                message=(
                    "EXCLUDE: frames present but no auditable content resolved "
                    "— check schema / field naming dialect."
                ),
                has_finding=True,
            )

        # --- P0 fix (v0.4.12): 0-frame episodes must not PASS ---
        # If an episode has 0 frames (e.g. meta/data mapping mismatch),
        # the verdict is silently PASS because no metrics fire. Force EXCLUDE
        # so this failure mode is visible.
        if episode.num_frames == 0:
            auditable = False
            verdict = AuditVerdict.EXCLUDE
            exclude_reasons = ["zero_frame_guard (L1): Episode has 0 frames — data may be missing or misaligned."]
            # Add a synthetic finding so the report explains why
            metric_results["_zero_frame_guard"] = MetricResult(
                name="_zero_frame_guard",
                availability=MetricAvailability.AVAILABLE,
                measurement={"num_frames": 0},
                assessment={
                    "status": "fail",
                    "severity": "high",
                    "reason": "Episode has 0 frames — meta/data mapping mismatch or missing data file. Cannot evaluate quality.",
                },
                details={
                    "guard": "zero_frame_exclusion",
                    "loader_truncation": dict(trunc) if isinstance(trunc, dict) else None,
                },
                message="EXCLUDE: 0 frames read — data may be missing or misaligned.",
                has_finding=True,
            )

        return EpisodeAuditResult(
            episode_index=episode.episode_index,
            num_frames=episode.num_frames,
            metrics=metric_results,
            verdict=verdict,
            task_index=(episode.meta or {}).get("task_index"),
            task_description=(episode.meta or {}).get("task_description"),
            deviation_score=deviation_score,
            deviation_method=deviation_method,
            portable_score=portable_score,
            platform_score=platform_score,
            combined_score=combined_score,
            has_platform_metrics=has_platform_metrics,
            behavior_severity=behavior_severity,
            exclude_reasons=exclude_reasons,
            has_auditable_content=auditable,
        )

    def __call__(self, episode: EpisodeData) -> EpisodeAuditResult:
        """Convenience callable wrapper around :meth:`audit`."""
        return self.audit(episode)

    # --- Internal helpers ---

    def _approx_percentile_for_metric(
        self, portable_name: str, z_score: float
    ) -> float:
        """Approximate percentile rank for a single metric from its z-score.

        Uses the reference profile's percentiles via the scorer.
        Falls back to 0.5 if the scorer doesn't have a profile.
        """
        try:
            profile = self.scorer.reference  # type: ignore[union-attr]
        except AttributeError:
            return 0.5

        stats = profile.metrics.get(portable_name)
        if stats is None:
            return 0.5

        # Reverse the robust z formula to get raw value, then look up percentile
        if stats.mad == 0.0:
            return 0.5
        raw_value = stats.median + (z_score * stats.mad) / 0.6745
        return stats.percentile_rank(raw_value)
