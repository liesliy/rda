"""MAD == 0 must not erase an isolated spike (INV-008 / D-003).

Two pinned vectors from the bug report:
  - [0,0,0,0,0,100,0,0,0] -> index 5 is a spike; scale source is traceable.
  - [5,5,5,5]             -> constant series; all zeros, no spikes.

The fallback scale is IQR/1.349 (a reference-based robust dispersion), and
when both MAD and IQR are 0 the non-median points are marked directly. No
fixed-sigma / absolute threshold and no `3 x MAD` fallback is reintroduced.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rda.io.schema import EpisodeData  # noqa: E402
from rda.metrics.motion import (  # noqa: E402
    ActionDiscontinuityMetric,
    VelocityMetric,
    _robust_zscore,
)

# Every label here names a reference-based dispersion or an explicit
# direct-marking rule — never a fixed absolute threshold.
_ALLOWED_SOURCES = {"mad", "iqr_div_1p349", "nonmedian_direct", "constant", "empty"}


def _episode(action=None, state=None):
    t = (action if action is not None else state).shape[0]
    obs = {} if state is None else {"state": np.asarray(state, dtype=np.float64)}
    act = {} if action is None else {"joint_pos": np.asarray(action, dtype=np.float64)}
    return EpisodeData(
        episode_index=0,
        num_frames=t,
        timestamps=np.arange(t, dtype=np.float64) / 10.0,
        observation=obs,
        action=act,
    )


def test_isolated_spike_zscore_exceeds_threshold():
    x = np.array([0, 0, 0, 0, 0, 100, 0, 0, 0], dtype=np.float64)
    z, scale, source = _robust_zscore(x)

    assert np.isinf(z[5]) or z[5] > ActionDiscontinuityMetric.spike_threshold
    assert np.all(z[:5] == 0.0) and np.all(z[6:] == 0.0)
    assert source == "nonmedian_direct"
    assert scale == 0.0


def test_isolated_spike_detect_spikes_and_traceable_source():
    x = np.array([0, 0, 0, 0, 0, 100, 0, 0, 0], dtype=np.float64)
    info = {}
    count, _, indices = ActionDiscontinuityMetric()._detect_spikes(x, scale_info=info)

    assert count == 1
    assert indices.tolist() == [5]
    assert info["source"] in _ALLOWED_SOURCES
    assert info["source"] == "nonmedian_direct"


def test_constant_series_is_all_zero_no_spikes():
    x = np.array([5, 5, 5, 5], dtype=np.float64)
    z, _, source = _robust_zscore(x)

    assert np.all(z == 0.0)
    assert source == "constant"
    assert ActionDiscontinuityMetric()._detect_spikes(x)[0] == 0


def test_iqr_fallback_is_used_when_mad_zero_but_iqr_positive():
    # 5 zeros + 4 ones: MAD == 0, IQR == 1 -> IQR-based scale, finite z.
    x = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1], dtype=np.float64)
    z, scale, source = _robust_zscore(x)

    assert source == "iqr_div_1p349"
    assert scale > 0.0
    assert np.all(np.isfinite(z))


def test_compute_records_scale_source_in_details():
    # delta2_norm = [0,0,0,0,0,0,100] -> MAD == 0, IQR == 0, one spike.
    action = np.zeros((9, 1), dtype=np.float64)
    action[8, 0] = 100.0
    result = ActionDiscontinuityMetric().compute(_episode(action=action))

    assert result.details["spike_count"] == 1
    assert result.details["spike_scale_source"] in _ALLOWED_SOURCES
    assert result.details["spike_scale_source"] == "nonmedian_direct"


def test_velocity_records_scale_source_in_details():
    state = np.zeros((9, 1), dtype=np.float64)
    state[8, 0] = 100.0
    result = VelocityMetric().compute(_episode(state=state))

    assert result.details["acceleration_scale_source"] in _ALLOWED_SOURCES
