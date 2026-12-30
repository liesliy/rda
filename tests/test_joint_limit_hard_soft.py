"""Joint-limit hard/soft separation (AC-1~AC-4).

Hard defects (out-of-limit frame, prolonged boundary stuck, excessive jump)
stay L1 EXCLUDE with ``JOINT_LIMIT_HARD_*`` reason codes and a dedicated
message template. Near-boundary soft observations that show sustained or
repeated obstruction are ``OBSERVATION`` evidence with
``JOINT_LIMIT_SOFT_APPROACH`` and never veto (verdict stays PASS).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rda.audit.dataset_audit import DatasetAuditor, DatasetInfo  # noqa: E402
from rda.audit.episode_audit import EpisodeAuditor  # noqa: E402
from rda.audit.rules import AuditVerdict, CRITICAL_METRICS  # noqa: E402
from rda.io.schema import EpisodeData  # noqa: E402
from rda.metrics.motion import JointLimitMetric  # noqa: E402
from rda.report.json_report import (  # noqa: E402
    _episode_result_to_dict,
    generate_dataset_report,
    generate_json_report,
    generate_episode_report,
)
from rda.report.summary import format_enhanced_summary_text  # noqa: E402

N_FRAMES = 120
FPS = 10
N_JOINTS = 6
LIMITS = [(-2.0, 2.0)] * N_JOINTS


def _active_base() -> np.ndarray:
    """Smooth active trajectory with healthy EMR (no frozen detection)."""
    t = np.linspace(0, 1, N_FRAMES)
    arr = np.stack(
        [0.3 * np.sin(2 * np.pi * 2.0 * t + j * 0.4) for j in range(N_JOINTS)],
        axis=1,
    )
    return arr.astype(np.float64)


def _episode(state: np.ndarray, action: np.ndarray | None = None, meta: dict | None = None):
    m = {"fps": FPS, "joint_limits": LIMITS}
    if meta:
        m.update(meta)
    return EpisodeData(
        episode_index=0,
        num_frames=len(state),
        timestamps=np.arange(len(state), dtype=np.float64) / FPS,
        observation={"state": state.copy()},
        action={"joint_pos": (state if action is None else action).copy()},
        meta=m,
    )


def _smooth_excursion(state: np.ndarray, joint: int, start: int, ramp: int,
                      hold: int, target: float, base: float | None = None) -> None:
    """Ramp *joint* smoothly from the current value to *target*, hold, ramp back.

    Keeps per-frame deltas below the default jump threshold so tests isolate
    the violation / boundary-stuck / approach criteria rather than tripping
    the jump guard. When ``base`` is None it starts from ``state[start-1]``.
    """
    n = len(state)
    if base is None:
        base = float(state[start - 1, joint]) if start > 0 else 0.0
    idx = list(range(start, min(start + ramp, n)))
    for k, i in enumerate(idx, start=1):
        state[i, joint] = base + (target - base) * k / ramp
    hold_end = min(start + ramp + hold, n)
    state[start + ramp:hold_end, joint] = target
    for k, i in enumerate(range(hold_end, min(hold_end + ramp, n)), start=1):
        state[i, joint] = target + (base - target) * k / ramp


def _dataset_result(ep: EpisodeData):
    info = DatasetInfo(
        path="synthetic://joint-limit",
        num_episodes=1,
        total_frames=ep.num_frames,
        modalities=["state"],
        action_keys=["joint_pos"],
        meta={"fps": FPS},
    )
    return DatasetAuditor().audit_dataset(info, iter([ep]))


# ---------------------------------------------------------------------------
# AC-1: hard defects remain EXCLUDE with distinct codes/templates
# ---------------------------------------------------------------------------


def test_ac1_violation_is_hard_exclude_with_distinct_reason():
    state = _active_base()
    _smooth_excursion(state, 3, 10, ramp=15, hold=3, target=2.5)
    ep = _episode(state)

    result = JointLimitMetric().compute(ep)
    assert result.assessment["status"] == "exclude"
    assert result.has_finding is True
    assert result.assessment.get("reason_code") == "JOINT_LIMIT_HARD_VIOLATION"
    assert result.message.startswith("Joint limit HARD FAIL:")
    assert "HARD" in result.assessment["reason"]
    assert "joint_limit" in CRITICAL_METRICS

    audit = EpisodeAuditor().audit(ep)
    assert audit.verdict == AuditVerdict.EXCLUDE
    assert any("joint_limit (L1)" in r for r in audit.exclude_reasons)
    ep_dict = _episode_result_to_dict(audit)
    assert ep_dict["metrics"]["joint_limit"]["evidence_level"] == "HARD_FAIL"


def test_ac1_boundary_stuck_is_hard_exclude_without_round_trip():
    state = _active_base()
    # margin 0.00025 < boundary_epsilon 0.001, 8 contiguous frames
    _smooth_excursion(state, 0, 10, ramp=12, hold=8, target=1.999)
    ep = _episode(state)

    result = JointLimitMetric().compute(ep)
    assert result.assessment["status"] == "exclude"
    assert result.assessment.get("reason_code") == "JOINT_LIMIT_HARD_BOUNDARY_STUCK"
    assert result.message.startswith("Joint limit HARD FAIL:")
    assert result.details["by_joint"]["joint_0"]["max_consecutive_at_boundary"] >= 3
    assert EpisodeAuditor().audit(ep).verdict == AuditVerdict.EXCLUDE


def test_ac1_round_trip_boundary_contacts_do_not_trigger_hard_stuck():
    state = _active_base()
    # Three brief boundary contacts separated by returns to the interior;
    # no run reaches consecutive_frames=3, so no hard stuck defect.
    for start in (10, 45, 80):
        _smooth_excursion(state, 0, start, ramp=10, hold=1, target=1.999)
    ep = _episode(state)

    result = JointLimitMetric().compute(ep)
    assert result.assessment["status"] != "exclude"
    assert result.has_finding is False
    assert result.details["by_joint"]["joint_0"]["max_consecutive_at_boundary"] < 3


def test_ac1_jump_over_multiplier_is_hard_exclude_with_measured_scale():
    state = np.zeros((N_FRAMES, N_JOINTS), dtype=np.float64)
    state[60, 2] = 0.5  # single-frame jump over velocity-derived max
    ep = _episode(state, meta={"velocity_limits": [0.3] * N_JOINTS})

    result = JointLimitMetric().compute(ep)
    assert result.assessment["status"] == "exclude"
    assert result.assessment.get("reason_code") == "JOINT_LIMIT_HARD_JUMP"
    assert result.message.startswith("Joint limit HARD FAIL:")
    assert result.details["jump_scale_source"] == "velocity_limits_measured"


# ---------------------------------------------------------------------------
# AC-2: soft observation is non-veto and machine-readable in JSON + text
# ---------------------------------------------------------------------------


def test_ac2_sustained_soft_observation_is_non_veto_and_distinct():
    state = _active_base()
    # Smooth ramp into the approach band (margin < 0.02 -> col > 1.92),
    # sustained 20-frame dwell well away from the hard boundary band.
    _smooth_excursion(state, 0, 10, ramp=12, hold=20, target=1.94)
    ep = _episode(state)

    metric_result = JointLimitMetric().compute(ep)
    assert metric_result.assessment["status"] == "pass"
    assert metric_result.has_finding is False
    assert metric_result.assessment.get("soft_observation_code") == "JOINT_LIMIT_SOFT_APPROACH"
    assert metric_result.message.startswith("Joint limit SOFT OBSERVATION (non-veto):")
    assert "HARD FAIL" not in metric_result.message
    assert metric_result.details["soft_observations"][0]["code"] == "JOINT_LIMIT_SOFT_APPROACH"

    audit = EpisodeAuditor().audit(ep)
    assert audit.verdict == AuditVerdict.PASS
    assert audit.metrics["joint_limit"].has_finding is False

    ds_result = _dataset_result(ep)
    report = generate_json_report(ds_result)
    assert report["report_schema_version"] == "1.5"
    assert report["episodes"][0]["metrics"]["joint_limit"]["evidence_level"] == "OBSERVATION"
    assert report["soft_observations"]
    assert report["soft_observations"][0]["code"] == "JOINT_LIMIT_SOFT_APPROACH"
    assert report["soft_observations"][0]["evidence_level"] == "OBSERVATION"

    prod = generate_episode_report(ds_result, 0)
    assert prod["evidence_by_metric"]["joint_limit"] == "OBSERVATION"
    assert "INT-05" not in prod["hard_fail_issues"]

    text = format_enhanced_summary_text(ds_result)
    assert "[OBSERVATION] JOINT_LIMIT_SOFT_APPROACH" in text
    assert "Observations (non-veto)" in text


def test_ac2_repeated_approach_runs_trigger_soft_without_hard_fail():
    state = _active_base()
    # 3 distinct approach runs separated by returns to the interior
    for start in (5, 45, 85):
        _smooth_excursion(state, 0, start, ramp=8, hold=2, target=1.94)
    ep = _episode(state)

    result = JointLimitMetric().compute(ep)
    assert result.assessment["status"] == "pass"
    assert result.has_finding is False
    assert result.details["qualifying_approach_runs"] >= 3
    assert result.details["soft_observations"][0]["code"] == "JOINT_LIMIT_SOFT_APPROACH"
    assert EpisodeAuditor().audit(ep).verdict == AuditVerdict.PASS


# ---------------------------------------------------------------------------
# AC-3: tightened trigger + configurable params + details echo
# ---------------------------------------------------------------------------


def test_ac3_isolated_and_short_grazes_do_not_trigger():
    # Single isolated frame in approach band (velocity limit generous so
    # only the soft criterion is under test)
    isolated = _active_base()
    isolated[60, 0] = 1.95
    r1 = JointLimitMetric().compute(
        _episode(isolated, meta={"velocity_limits": [10.0] * N_JOINTS})
    )
    assert r1.details["soft_observations"] == []
    assert r1.has_finding is False

    # Short smooth Gaussian graze (~5 frames within 2% band, golden scenario)
    graze = _active_base()
    for i in range(N_FRAMES):
        graze[i, 3] = 0.25 + 1.70 * np.exp(-0.5 * ((i - 60) / 15.0) ** 2)
    r2 = JointLimitMetric().compute(_episode(graze))
    assert r2.details["max_approach_run"] < r2.details["sustained_frames_used"]
    assert r2.details["qualifying_approach_runs"] < r2.details["repeat_runs_used"]
    assert r2.details["soft_observations"] == []
    assert EpisodeAuditor().audit(_episode(graze)).verdict == AuditVerdict.PASS


def test_ac3_custom_parameters_are_effective_and_echoed():
    state = _active_base()
    _smooth_excursion(state, 0, 10, ramp=10, hold=5, target=1.94)
    ep = _episode(state)

    default = JointLimitMetric().compute(ep)
    assert default.details["soft_observations"] == []

    custom = JointLimitMetric(
        sustained_frames=4,
        repeat_runs=2,
        min_run_frames=2,
        boundary_band_fraction=0.1,
    )
    result = custom.compute(ep)
    assert result.details["sustained_frames_used"] == 4
    assert result.details["sustained_frames_source"] == "init_arg"
    assert result.details["repeat_runs_used"] == 2
    assert result.details["repeat_runs_source"] == "init_arg"
    assert result.details["min_run_frames_used"] == 2
    assert result.details["boundary_band_fraction_used"] == 0.1
    assert result.details["boundary_epsilon_ratio_used"] == pytest.approx(0.002)
    assert result.details["soft_observations"][0]["code"] == "JOINT_LIMIT_SOFT_APPROACH"
    assert result.has_finding is False


# ---------------------------------------------------------------------------
# AC-4: four states, schema version, and dataset report unchanged
# ---------------------------------------------------------------------------


def test_ac4_four_states_and_schema_version_preserved():
    assert {v.value for v in AuditVerdict} == {"PASS", "REVIEW", "UNVERIFIABLE", "EXCLUDE"}
    from rda.conform.verdict import Verdict as ConformVerdict
    assert {v.value for v in ConformVerdict} == {
        "PASS", "FAIL", "NOT_APPLICABLE", "UNDETERMINED"
    }
    report = generate_json_report(_dataset_result(_episode(_active_base())))
    assert report["report_schema_version"] == "1.5"
    assert report["soft_observations"] == []
    assert report["loader_findings"] == []
