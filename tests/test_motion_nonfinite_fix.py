"""FIX-20261126-02 — non-finite motion defence + bimodal-gap denominator fix.

Two real defects pinned here (both reproduced with the project interpreter,
not placeholder data):

A. ``_find_bimodal_gap`` built its histogram from ``finite_motion`` but used
   the raw ``motion.size`` as the ``frac``/``low_frac`` denominator, so NaN/Inf
   frames deflated every fraction and skewed valley detection (AC-1).

B. ``motion = np.linalg.norm(delta, axis=1)`` can overflow to ``inf`` even when
   every ``delta`` sample is finite (e.g. delta components = 1.5e308). That
   ``inf`` corrupted the threshold and, because ``inf < threshold`` is always
   False, was counted as active — inflating EMR. The delta-level finite checks
   in both callers are intentionally preserved (AC-2(b)).

All inputs below are real, deterministic, reproducible constructions from the
task contract's reproduction commands.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rda.io.schema import EpisodeData  # noqa: E402
from rda.metrics.base import MetricAvailability  # noqa: E402
from rda.metrics.motion import (  # noqa: E402
    IdleRatioMetric,
    _find_bimodal_gap,
    has_non_finite_motion,
    select_idle_threshold,
)
from rda.recommend.temporal_metrics import (  # noqa: E402
    compute_idle_mask,
    compute_temporal_sufficiency,
)


def _episode_from_action(action: np.ndarray) -> EpisodeData:
    """Wrap a (T, D) action array into a minimal EpisodeData."""
    t = action.shape[0]
    return EpisodeData(
        episode_index=0,
        num_frames=t,
        timestamps=np.arange(t, dtype=np.float64) / 10.0,
        observation={},
        action={"joint_pos": action.astype(np.float64)},
        meta={"fps": 10},
    )


def _episode_from_steps(steps: np.ndarray) -> EpisodeData:
    pos = np.concatenate([[0.0], np.cumsum(steps)]).reshape(-1, 1)
    n = pos.shape[0]
    return EpisodeData(
        episode_index=0, num_frames=n,
        timestamps=np.arange(n, dtype=np.float64) / 10.0,
        observation={"state": pos.copy()},
        action={"joint_pos": pos},
        meta={"fps": 10},
    )


def _overflow_action() -> np.ndarray:
    """Real construction: finite deltas whose L2 norm overflows to inf.

    A zig-zag action alternating 0 and 1.5e308 gives delta rows of +/-1.5e308
    (all finite), but ``np.linalg.norm`` squares them -> inf.
    """
    action = np.zeros((61, 2), dtype=np.float64)
    action[1::2] = 1.5e308
    return action


# ---------------------------------------------------------------------------
# AC-1 — denominator uses finite_motion.size
# ---------------------------------------------------------------------------

def test_bimodal_gap_contract_input_is_stable():
    """[0]*30+[nan]+[1]*29: gap is bin-edge based, unchanged by the fix.

    Pins that the denominator change does not perturb the fraction values on
    the contract's literal input (before == after == 0.0667 here); the gap is
    a histogram bin edge, which depends on max_motion/num_bins, not the count.
    """
    m = np.array([0.0] * 30 + [np.nan] + [1.0] * 29)
    assert m.size == 60
    assert int(np.isfinite(m).sum()) == 59
    assert _find_bimodal_gap(m) == pytest.approx(0.0666666666667)


def test_bimodal_gap_denominator_is_finite_population():
    """Boundary input where the raw-size denominator suppressed a real gap.

    [0]*30+[1.0]*2+[nan]*68 has 32 finite samples but raw size 100. With the
    old raw-size denominator, 2/100 == 0.02 is NOT > 0.02 so the valley never
    exits -> gap None. With the finite-size denominator, 2/32 > 0.02 and the
    genuine gap is returned. This is the observable difference the fix makes.
    """
    m = np.array([0.0] * 30 + [1.0] * 2 + [np.nan] * 68)
    assert m.size == 100
    assert int(np.isfinite(m).sum()) == 32
    gap = _find_bimodal_gap(m)
    assert gap is not None
    assert gap == pytest.approx(0.0666666666667)


def test_bimodal_gap_finite_input_unchanged():
    """Pure-finite control: finite_motion.size == motion.size, no change."""
    m = np.array([0.0] * 30 + [1.0] * 2)
    assert _find_bimodal_gap(m) == pytest.approx(0.0666666666667)


# ---------------------------------------------------------------------------
# AC-2(a) — motion-layer overflow defence
# ---------------------------------------------------------------------------

def test_delta_finite_but_motion_overflows_reproduction():
    """delta all-finite yet motion contains inf — the real precondition."""
    delta = np.full((60, 2), 1.5e308)
    assert bool(np.all(np.isfinite(delta))) is True
    with np.errstate(over="ignore"):
        motion = np.linalg.norm(delta, axis=1)
    assert bool(np.all(np.isfinite(motion))) is False


def test_has_non_finite_motion_predicate():
    with np.errstate(over="ignore"):
        motion = np.linalg.norm(np.full((60, 2), 1.5e308), axis=1)
    assert has_non_finite_motion(motion) is True
    assert has_non_finite_motion(np.array([0.0, 1.0, 2.0])) is False


def test_audit_norm_overflow_is_exclude_not_inflated_emr():
    """audit side rejects overflow motion — no inflated EMR is produced."""
    ep = _episode_from_action(_overflow_action())
    result = IdleRatioMetric().compute(ep)
    assert result.assessment["status"] == "exclude"
    assert "motion_overflow_non_finite" in result.assessment["reason"]
    # No measurement means no (inflated) EMR can be consumed downstream.
    assert "effective_motion_ratio" not in result.measurement


def test_recommend_norm_overflow_returns_none():
    """recommend side rejects overflow motion with a safe (None, reason)."""
    ep = _episode_from_action(_overflow_action())
    mask, info = compute_idle_mask(ep)
    assert mask is None
    assert info == {"reason": "non_finite_motion_after_norm"}
    assert compute_temporal_sufficiency(ep) is None


def test_shared_threshold_never_returns_inf_for_overflow_motion():
    """Even called directly, the shared selector filters non-finite motion."""
    with np.errstate(over="ignore"):
        motion = np.linalg.norm(np.full((60, 2), 1.5e308), axis=1)
    threshold, method = select_idle_threshold(motion)
    assert np.isfinite(threshold)
    assert method in {"bimodal_gap", "median_ratio", "floor"}


# ---------------------------------------------------------------------------
# AC-2(b) — existing delta-layer behaviour unchanged
# ---------------------------------------------------------------------------

def test_delta_nan_audit_still_exclude():
    action = np.zeros((50, 2))
    action[10, 0] = np.nan
    result = IdleRatioMetric().compute(_episode_from_action(action))
    assert result.availability == MetricAvailability.AVAILABLE
    assert result.assessment["status"] == "exclude"
    assert "non_finite_values_in_action" in result.assessment["reason"]


def test_delta_nan_recommend_still_none():
    action = np.zeros((50, 2))
    action[10, 0] = np.nan
    mask, info = compute_idle_mask(_episode_from_action(action))
    assert mask is None
    assert info == {"reason": "non_finite_values"}


# ---------------------------------------------------------------------------
# AC-3 — finite-input regression: three paths, threshold/method/EMR pinned
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "steps, method, threshold",
    [
        (np.concatenate([np.zeros(50), np.full(50, 0.02)]), "bimodal_gap", 0.00133333333333),
        (np.linspace(0.5, 0.6, 60), "median_ratio", 0.055),
        (np.zeros(60), "floor", 1e-6),
    ],
    ids=["bimodal_gap", "median_ratio", "floor"],
)
def test_finite_paths_threshold_method_emr_unchanged(steps, method, threshold):
    """Each finite path keeps exact threshold/method and audit==recommend EMR."""
    thr, got_method = select_idle_threshold(steps)
    assert got_method == method
    assert thr == pytest.approx(threshold)

    ep = _episode_from_steps(steps)
    audit = IdleRatioMetric().compute(ep).measurement
    rec = compute_temporal_sufficiency(ep)
    assert rec is not None
    assert rec.threshold_method == method
    assert rec.threshold == pytest.approx(threshold)
    assert audit["effective_motion_ratio"] == pytest.approx(1.0 - rec.idle_total_ratio)
