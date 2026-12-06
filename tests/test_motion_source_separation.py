"""FEAT-20261206-01 — action/state idle-rate separation (motion_source tiers).

Contract: agent-work/active/FEAT-20261206-01/CONTRACT.md.

Pins the four acceptance criteria plus the judgment-tier boundary:
  AC-1: action constant / state moving  → action_idle_ratio ≠ state_idle_ratio,
        motion_source explicitly "action".
  AC-2: state missing → state_idle_ratio is None (JSON null), never 0,
        details.state_idle_reason records why.
  AC-3: existing frozen-detection regression stays green — covered by
        tests/golden/, test_invariant_guards.py and
        test_v0917_frozen_and_calibration.py; here we pin the tier table
        itself (action = 0.02, state = None).
  AC-4: reverse mismatch (state constant / action moving), state-source
        measurements never trigger frozen upgrade (no state calibration),
        explicit emr_threshold still overrides, and legacy measurements
        without a motion_source key keep the exact v0.12.3 action behavior.

All episodes are hand-constructed NumPy arrays — every expected value is
exact, no statistical hand-waving.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rda.audit.dataset_audit import DatasetAuditResult  # noqa: E402
from rda.audit.episode_audit import EpisodeAuditResult  # noqa: E402
from rda.audit.rules import (  # noqa: E402
    AuditVerdict,
    FROZEN_EPISODE_EMR_THRESHOLD,
    FROZEN_EPISODE_EMR_THRESHOLDS,
    check_frozen_episode,
)
from rda.io.schema import DatasetInfo, EpisodeData  # noqa: E402
from rda.metrics.base import MetricAvailability, MetricResult  # noqa: E402
from rda.metrics.motion import IdleRatioMetric  # noqa: E402
from rda.report.aggregation import _aggregate_dataset_utility  # noqa: E402

N_FRAMES = 100
RNG = np.random.default_rng(20261206)


def _episode(action: np.ndarray, state: np.ndarray | None = None) -> EpisodeData:
    """Wrap action (+ optional observation.state) into a minimal EpisodeData."""
    return EpisodeData(
        episode_index=0,
        num_frames=N_FRAMES,
        timestamps=np.arange(N_FRAMES, dtype=np.float64) / 10.0,
        observation={"state": state} if state is not None else {},
        action={"joint_pos": action.astype(np.float64)},
    )


def _moving_random_walk(n: int = N_FRAMES, dim: int = 2) -> np.ndarray:
    """Smoothly moving trajectory (near-zero idle on both sources)."""
    return np.cumsum(RNG.normal(0.05, 0.01, size=(n, dim)), axis=0)


def _idle_observation(measurement: dict) -> MetricResult:
    """Hand-constructed idle_ratio observational result (v0917-test style)."""
    return MetricResult(
        name="idle_ratio",
        availability=MetricAvailability.AVAILABLE,
        measurement=measurement,
        assessment={"status": "pass", "severity": None, "reason": None},
    )


# --- AC-1: action constant, state moves -------------------------------------


def test_action_constant_state_moves_sources_diverge():
    """AC-1: frozen action + moving state must separate the two ratios,
    and the EMR source must be explicitly labeled as "action"."""
    action = np.zeros((N_FRAMES, 2))          # robot commands nothing
    state = _moving_random_walk()             # ... but the robot IS moving
    result = IdleRatioMetric().compute(_episode(action=action, state=state))
    m = result.measurement

    assert m["motion_source"] == "action"
    assert m["action_idle_ratio"] == pytest.approx(m["idle_ratio"])
    assert m["idle_ratio"] > 0.99                      # action fully idle
    assert m["state_idle_ratio"] is not None
    assert m["state_idle_ratio"] < 0.5                 # state clearly moving
    assert m["action_idle_ratio"] != m["state_idle_ratio"]
    assert m["state_effective_motion_ratio"] is not None
    assert m["state_effective_motion_ratio"] > 0.5
    # D-2: details mirror the state fields; no reason on success.
    assert result.details["state_idle_ratio"] == pytest.approx(m["state_idle_ratio"])
    assert "state_idle_reason" not in result.details
    # Existing action-side keys untouched.
    for key in ("idle_ratio", "effective_motion_ratio", "idle_steps",
                "total_steps", "active_frames", "score_compat"):
        assert key in m


def test_state_constant_action_moves_reverse_mismatch():
    """AC-4(a): moving action + constant state — the opposite divergence."""
    action = _moving_random_walk()
    state = np.tile(np.array([0.5, 0.3]), (N_FRAMES, 1))  # frozen state
    m = IdleRatioMetric().compute(_episode(action=action, state=state)).measurement

    assert m["action_idle_ratio"] < 0.1                # action moving
    assert m["state_idle_ratio"] is not None
    assert m["state_idle_ratio"] > 0.99                # state fully idle
    assert m["action_idle_ratio"] != m["state_idle_ratio"]
    assert m["state_effective_motion_ratio"] < 0.01


# --- AC-2: state missing → None, never 0 -------------------------------------


def test_state_missing_yields_none_not_zero():
    """AC-2: no observation.state → state_idle_ratio must be JSON null."""
    result = IdleRatioMetric().compute(_episode(action=_moving_random_walk()))
    m = result.measurement
    assert "state_idle_ratio" in m
    assert m["state_idle_ratio"] is None               # not 0
    assert m["state_effective_motion_ratio"] is None
    assert result.details["state_idle_reason"] == "state_array_missing"
    assert result.details["state_idle_ratio"] is None
    # Action side unaffected.
    assert m["motion_source"] == "action"
    assert m["action_idle_ratio"] == pytest.approx(m["idle_ratio"])


def test_non_finite_state_yields_none_without_exclude():
    """D-2: corrupted state is observed (None + reason), never an EXCLUDE
    from the observational path; action EXCLUDE behavior untouched."""
    action = _moving_random_walk()
    state = _moving_random_walk()
    state[17, 0] = np.nan
    state[42, 1] = np.inf
    result = IdleRatioMetric().compute(_episode(action=action, state=state))
    assert result.assessment["status"] == "pass"       # observational, no EXCLUDE
    assert result.measurement["state_idle_ratio"] is None
    assert result.details["state_idle_reason"] == "non_finite_state"


def test_too_few_state_frames_yields_none():
    """D-2: a single state frame cannot produce diffs → None + reason."""
    action = np.zeros((N_FRAMES, 2))
    state = np.zeros((1, 2))
    result = IdleRatioMetric().compute(_episode(action=action, state=state))
    assert result.measurement["state_idle_ratio"] is None
    assert result.details["state_idle_reason"] == "too_few_state_frames"


# --- AC-3: tier table itself -------------------------------------------------


def test_frozen_threshold_table_tiers():
    """AC-3: action keeps 0.02; state is None (never reuse 0.02)."""
    assert FROZEN_EPISODE_EMR_THRESHOLD == 0.02
    assert FROZEN_EPISODE_EMR_THRESHOLDS["action"] == FROZEN_EPISODE_EMR_THRESHOLD
    assert FROZEN_EPISODE_EMR_THRESHOLDS["state"] is None


# --- AC-4: frozen judgment per source ----------------------------------------


def test_state_source_emr_zero_does_not_trigger_frozen():
    """AC-4(b): motion_source="state" with EMR=0 must NOT upgrade — the
    state threshold is uncalibrated [TO-CONFIRM]."""
    results = [_idle_observation({
        "effective_motion_ratio": 0.0,
        "motion_source": "state",
        "state_idle_ratio": 1.0,
    })]
    assert check_frozen_episode(AuditVerdict.PASS, results) == AuditVerdict.PASS


def test_explicit_threshold_overrides_source_table():
    """AC-4(c): an explicit float emr_threshold overrides the table —
    even a state-source measurement is judged (calibration is the
    caller's responsibility once passed explicitly)."""
    results = [_idle_observation({
        "effective_motion_ratio": 0.0,
        "motion_source": "state",
    })]
    assert check_frozen_episode(AuditVerdict.PASS, results,
                                emr_threshold=0.15) == AuditVerdict.REVIEW


def test_legacy_measurement_without_motion_source_key_uses_action():
    """AC-4(d): old reports / hand-built MetricResults without a
    motion_source key must keep the exact v0.12.3 action behavior."""
    results = [_idle_observation({"effective_motion_ratio": 0.0})]
    assert check_frozen_episode(AuditVerdict.PASS, results) == AuditVerdict.REVIEW
    results = [_idle_observation({"effective_motion_ratio": 0.05})]
    assert check_frozen_episode(AuditVerdict.PASS, results) == AuditVerdict.PASS


def test_action_source_still_triggers_at_zero():
    """AC-3: explicitly labeled action measurements keep upgrading at
    EMR=0 (action behavior identical to v0.12.3)."""
    results = [_idle_observation({
        "effective_motion_ratio": 0.0,
        "motion_source": "action",
    })]
    assert check_frozen_episode(AuditVerdict.PASS, results) == AuditVerdict.REVIEW


# --- D-4: aggregation layer ---------------------------------------------------


def _idle_metric_result(measurement: dict) -> MetricResult:
    return _idle_observation(measurement)


def _dataset_with_idle_measurements(measurements: list) -> DatasetAuditResult:
    episodes = {
        idx: EpisodeAuditResult(episode_index=idx, num_frames=10,
                                metrics={"idle_ratio": _idle_metric_result(m)})
        for idx, m in enumerate(measurements)
    }
    return DatasetAuditResult(
        dataset_info=DatasetInfo(path="synthetic", num_episodes=len(episodes),
                                 total_frames=10 * len(episodes)),
        episodes=episodes,
    )


def test_aggregation_separates_action_and_state_idle():
    """D-4: idle_ratio summary carries action/state percentiles and counts;
    state-None episodes drop out of the state percentile set only."""
    ds = _dataset_with_idle_measurements([
        {   # episode 0: both sources available
            "idle_ratio": 0.9, "action_idle_ratio": 0.9,
            "effective_motion_ratio": 0.1, "motion_source": "action",
            "state_idle_ratio": 0.2, "state_effective_motion_ratio": 0.8,
        },
        {   # episode 1: state missing → None (must not join state stats)
            "idle_ratio": 0.5, "action_idle_ratio": 0.5,
            "effective_motion_ratio": 0.5, "motion_source": "action",
            "state_idle_ratio": None, "state_effective_motion_ratio": None,
        },
    ])
    agg = _aggregate_dataset_utility(ds)["idle_ratio"]

    # Legacy keys unchanged in shape and value.
    assert agg["available_episodes"] == 2
    assert agg["idle_ratio"]["median"] == pytest.approx(0.7)  # (0.9 + 0.5) / 2
    assert agg["effective_motion_ratio"]["median"] == pytest.approx(0.3)
    # New action/state fields.
    assert agg["action_idle_ratio"]["median"] == pytest.approx(0.7)
    assert agg["state_available_episodes"] == 1
    assert agg["state_idle_ratio"]["median"] == pytest.approx(0.2)
    assert agg["state_effective_motion_ratio"]["median"] == pytest.approx(0.8)


def test_aggregation_state_all_none_counts_zero():
    """D-4: when no episode has state, the state percentile set is empty
    and state_available_episodes is 0 — no misleading zeros in the set."""
    ds = _dataset_with_idle_measurements([
        {"idle_ratio": 0.4, "action_idle_ratio": 0.4,
         "effective_motion_ratio": 0.6, "motion_source": "action",
         "state_idle_ratio": None, "state_effective_motion_ratio": None},
    ])
    agg = _aggregate_dataset_utility(ds)["idle_ratio"]
    assert agg["available_episodes"] == 1
    assert agg["state_available_episodes"] == 0
    assert agg["state_idle_ratio"] == {"p5": 0.0, "median": 0.0, "p95": 0.0}


def test_measurement_survives_json_null_state(tmp_path):
    """AC-2 end-to-end: state_idle_ratio None must survive JSON round-trip
    as null, not 0 (report payload fidelity)."""
    import json

    result = IdleRatioMetric().compute(_episode(action=_moving_random_walk()))
    payload = json.loads(json.dumps(result.measurement))
    assert payload["state_idle_ratio"] is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
