"""Regression tests for FIX-20261204-02 — VelocityMetric time-step handling.

Covers the three acceptance criteria that concern the metric directly:

* AC-1: acceleration is the velocity difference divided by the **same**
  time step used to build velocity (``acc = diff(vel) / dt[1:, None]``).
  With alternating ``dt`` the acceleration magnitudes scale inversely with
  ``dt``; the old implementation (pure second difference) fails this.
* AC-2: on a normal ``dt`` path the ``details`` / ``measurement`` field
  names, value types and key sets are unchanged.
* AC-3: missing / mismatched / non-positive / non-finite time steps produce
  N/A with an explicit reason and **no** fabricated acceleration numbers.

All expected values are recomputed independently from the constructed state
(no import of the metric's internal helpers), per the "no placeholder / no
memorised numbers" rule.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rda.io.schema import EpisodeData  # noqa: E402
from rda.metrics.base import MetricAvailability  # noqa: E402
from rda.metrics.motion import VelocityMetric  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _alternating_episode():
    """Build T=8 frames whose diff(vel) is one constant vector.

    ``dt`` alternates 0.05 / 0.20.  ``vel[i] = vel[0] + i*c`` is imposed by
    construction, so ``np.diff(vel) == c`` for every i and therefore
    ``acc[i] = c / dt[i+1]`` -- the acceleration norm alternates in a 4:1
    ratio (inverse of 0.20/0.05).
    """
    dt = np.array([0.05, 0.20, 0.05, 0.20, 0.05, 0.20, 0.05], dtype=np.float64)
    T = dt.size + 1  # 8 frames, 7 dt / vel rows, 6 acceleration rows
    c = np.array([1.0, -2.0, 0.5], dtype=np.float64)

    state = np.zeros((T, c.size), dtype=np.float64)
    vel0 = np.zeros(c.size, dtype=np.float64)
    for i in range(dt.size):
        vel_i = vel0 + i * c
        state[i + 1] = state[i] + dt[i] * vel_i

    ts = np.concatenate([[0.0], np.cumsum(dt)])
    ep = EpisodeData(
        episode_index=0,
        num_frames=T,
        timestamps=ts,
        observation={"state": state},
        action={},
        meta={"fps": 20, "source": "fix-20261204-02-ac1"},
    )
    return ep, dt, c


def _uniform_episode(dt_value, c):
    """Build an episode with constant dt and constant per-step velocity delta."""
    dt = np.full(7, dt_value, dtype=np.float64)
    T = dt.size + 1
    state = np.zeros((T, c.size), dtype=np.float64)
    for i in range(dt.size):
        vel_i = i * c
        state[i + 1] = state[i] + dt[i] * vel_i
    ts = np.concatenate([[0.0], np.cumsum(dt)])
    return EpisodeData(
        episode_index=0,
        num_frames=T,
        timestamps=ts,
        observation={"state": state},
        action={},
        meta={"fps": int(round(1.0 / dt_value)), "source": "fix-20261204-02-ac1-uniform"},
    )


def _finite_state(T=8):
    state = np.zeros((T, 3), dtype=np.float64)
    for i in range(1, T):
        state[i, 0] = 0.01 * i
    return state


# ---------------------------------------------------------------------------
# AC-1: acceleration normalized by the same dt as velocity
# ---------------------------------------------------------------------------

def test_ac1_alternating_dt_matches_independent_oracle():
    ep, dt, _c = _alternating_episode()
    result = VelocityMetric().compute(ep)
    assert result.availability == MetricAvailability.AVAILABLE

    state = ep.observation["state"]
    # Independent oracle (no metric helpers): acc = diff(diff(state)/dt)/dt[1:]
    vel = np.diff(state, axis=0) / dt[:, None]
    acc = np.diff(vel, axis=0) / dt[1:, None]
    acc_norm = np.linalg.norm(acc, axis=1)
    oracle_p50 = float(np.percentile(acc_norm, 50.0))
    oracle_p95 = float(np.percentile(acc_norm, 95.0))
    oracle_max = float(np.max(acc_norm))

    stats = result.details["acceleration_stats"]
    assert np.isclose(stats["median"], oracle_p50, rtol=1e-9, atol=0.0), (
        f"p50 mismatch: got {stats['median']!r}, oracle {oracle_p50!r}"
    )
    assert np.isclose(stats["max"], oracle_max, rtol=1e-9, atol=0.0), (
        f"max mismatch: got {stats['max']!r}, oracle {oracle_max!r}"
    )
    assert np.isclose(stats["p95"], oracle_p95, rtol=1e-9, atol=0.0)

    # dt alternates 0.20 / 0.05 from the second interval on: consecutive
    # acceleration norms alternate large:small = 4:1.
    assert np.allclose(acc_norm[1::2] / acc_norm[0::2], 4.0, rtol=1e-9), (
        f"expected 4:1 adjacent acceleration-norm ratio, got {acc_norm}"
    )


def test_ac1_same_velocity_delta_scales_inversely_with_dt():
    """Same per-step velocity delta c; dt=0.05 vs dt=0.20 -> 4x acceleration."""
    c = np.array([1.0, -2.0, 0.5], dtype=np.float64)
    fast = VelocityMetric().compute(_uniform_episode(0.05, c))
    slow = VelocityMetric().compute(_uniform_episode(0.20, c))
    assert fast.availability == MetricAvailability.AVAILABLE
    assert slow.availability == MetricAvailability.AVAILABLE

    fast_p50 = fast.details["acceleration_stats"]["median"]
    slow_p50 = slow.details["acceleration_stats"]["median"]
    assert np.isclose(fast_p50 / slow_p50, 4.0, rtol=1e-9), (
        f"expected acceleration ratio 4:1 for dt 0.05 vs 0.20, "
        f"got {fast_p50!r} / {slow_p50!r}"
    )


# ---------------------------------------------------------------------------
# AC-2: schema (keys + types) unchanged on a normal dt path
# ---------------------------------------------------------------------------

def test_ac2_normal_path_schema_unchanged():
    ep, _dt, _c = _alternating_episode()
    result = VelocityMetric().compute(ep)

    assert set(result.details.keys()) == {
        "velocity_stats", "acceleration_stats", "extreme_spike_count",
        "acceleration_scale", "acceleration_scale_source",
    }
    assert set(result.details["acceleration_stats"].keys()) == {
        "median", "p95", "p99", "max",
    }
    assert set(result.details["velocity_stats"].keys()) == {
        "median", "p95", "p99", "max", "mean",
    }
    assert set(result.measurement.keys()) == {
        "score_compat", "velocity_p50", "velocity_p95", "velocity_p99",
        "velocity_max", "acceleration_spikes", "acceleration_spike_rate",
    }
    assert isinstance(result.measurement["score_compat"], float)
    assert isinstance(result.measurement["acceleration_spikes"], int)
    assert isinstance(result.measurement["acceleration_spike_rate"], float)
    assert isinstance(result.details["acceleration_scale"], float)
    assert result.details["acceleration_scale_source"] in {
        "mad", "iqr_div_1p349", "nonmedian_direct", "constant",
    }


# ---------------------------------------------------------------------------
# AC-3: invalid time-step inputs -> N/A with explicit reason
# ---------------------------------------------------------------------------

T = 8
_TS_ZERO = np.array([0.0, 0.1, 0.1, 0.3, 0.4, 0.5, 0.6, 0.7], dtype=np.float64)
_TS_NEG = np.array([0.0, 0.1, 0.05, 0.2, 0.3, 0.4, 0.5, 0.6], dtype=np.float64)
_TS_NAN = np.array([0.0, 0.1, np.nan, 0.3, 0.4, 0.5, 0.6, 0.7], dtype=np.float64)
_TS_INF = np.array([0.0, 0.1, np.inf, 0.3, 0.4, 0.5, 0.6, 0.7], dtype=np.float64)


@pytest.mark.parametrize(
    "case, ts, reason",
    [
        ("ts_none", None, "timestamps_unavailable"),
        ("ts_size_mismatch", np.arange(T - 1, dtype=np.float64) * 0.1,
         "timestamps_unavailable"),
        ("dt_zero", _TS_ZERO, "non_positive_time_step"),
        ("dt_negative", _TS_NEG, "non_positive_time_step"),
        ("dt_nan", _TS_NAN, "non_positive_time_step"),
        ("dt_inf", _TS_INF, "non_positive_time_step"),
    ],
)
def test_ac3_invalid_time_step_returns_na(case, ts, reason):
    ep = EpisodeData(
        episode_index=0,
        num_frames=T,
        timestamps=ts,
        observation={"state": _finite_state(T)},
        action={},
        meta={"fps": 10, "source": f"fix-20261204-02-ac3-{case}"},
    )
    result = VelocityMetric().compute(ep)

    assert result.availability == MetricAvailability.NOT_AVAILABLE, case
    assert result.assessment["status"] == "na", case
    assert result.measurement == {}, case
    assert result.assessment["reason"] == reason, case

    # Early-return: no acceleration numbers derived from a time step.
    # acceleration_scale=0.0 is the unchanged template PLACEHOLDER, not a
    # measurement (acceleration_scale_source stays "not_computed").
    assert result.details["acceleration_stats"] == {}, case
    assert result.details["acceleration_scale"] == 0.0, case
    assert result.details["acceleration_scale_source"] == "not_computed", case
    assert result.details["velocity_stats"] == {}, case
