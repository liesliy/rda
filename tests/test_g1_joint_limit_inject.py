"""Tests for benchmarks/g1_joint_limit_inject.py.

Covers:
- dimension-mapping guard (inject refuses on state-dim semantics mismatch);
- dense limit construction (sentinel on dims 0-6, official joints on 7-35);
- info.json injection with backup / dry-run / force semantics;
- end-to-end alignment with the joint_limit metric: a value that violates
  official joint k must be attributed to state dim k+7, and the 0-6
  sentinel dims must never produce violations for plausible root-pose
  values.
"""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "g1_joint_limit_inject",
    _REPO_ROOT / "benchmarks" / "g1_joint_limit_inject.py",
)
mod = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(mod)

from rda.io.schema import EpisodeData  # noqa: E402
from rda.metrics.motion import JointLimitMetric  # noqa: E402

N_JOINTS = len(mod.G1_29DOF_JOINT_LIMITS)
EXPECTED_DIM = 7 + N_JOINTS  # 36


def _synthetic_info(tmp_path: Path, state_dim: int = EXPECTED_DIM, key: str = "observation.state"):
    info = {
        "fps": 30,
        "features": {
            key: {"dtype": "FLOAT64", "shape": [state_dim]},
            "action.action": {"dtype": "FLOAT64", "shape": [29]},
        },
    }
    root = tmp_path / "ds"
    (root / "meta").mkdir(parents=True)
    (root / "meta" / "info.json").write_text(json.dumps(info), encoding="utf-8")
    return root, info


# ---------------------------------------------------------------- build_limits

def test_build_limits_dense_mapping():
    low, high, labels = mod.build_limits(EXPECTED_DIM)
    assert len(low) == len(high) == len(labels) == EXPECTED_DIM
    # dims 0-6: sentinel, not joints
    for i in range(7):
        assert low[i] == -mod.ROOT_SENTINEL and high[i] == mod.ROOT_SENTINEL
        assert labels[i].startswith("ROOT_")
    # dim 7 = official joint 0 = L_LEG_HIP_PITCH
    assert labels[7] == "L_LEG_HIP_PITCH"
    assert low[7] == -2.5307 and high[7] == 2.8798
    # dim 20 = official joint 13 = WAIST_ROLL (offset 7)
    assert labels[20] == "WAIST_ROLL"
    assert low[20] == -0.52 and high[20] == 0.52
    # dim 35 = official joint 28 = R_WRIST_YAW
    assert labels[35] == "R_WRIST_YAW"


@pytest.mark.parametrize("state_dim", [29, 30, 35, 37])
def test_build_limits_guard_dim_mismatch(state_dim):
    with pytest.raises(mod.InjectionConfigError, match="mismatches state dimension"):
        mod.build_limits(state_dim)


def test_build_limits_guard_invalid_range():
    bad = [("J", 1.0, -1.0)]
    with pytest.raises(mod.InjectionConfigError, match="low"):
        mod.build_limits(1, root_dims=0, joint_limits=bad)


# ----------------------------------------------------------- find_state_feature

def test_find_state_feature_unique():
    info = {"features": {
        "observation.state": {"dtype": "FLOAT64", "shape": [EXPECTED_DIM]},
        "observation.state.ee": {"dtype": "FLOAT64", "shape": [12]},
    }}
    key, shape = mod.find_state_feature(info, EXPECTED_DIM)
    assert key == "observation.state" and shape == [EXPECTED_DIM]


def test_find_state_feature_missing():
    with pytest.raises(mod.InjectionConfigError, match="no state feature"):
        mod.find_state_feature({"features": {"a": {"shape": [3]}}}, EXPECTED_DIM)


def test_find_state_feature_ambiguous():
    info = {"features": {
        "state.a": {"dtype": "FLOAT64", "shape": [EXPECTED_DIM]},
        "state.b": {"dtype": "FLOAT64", "shape": [EXPECTED_DIM]},
    }}
    with pytest.raises(mod.InjectionConfigError, match="ambiguous"):
        mod.find_state_feature(info, EXPECTED_DIM)


# --------------------------------------------------------------------- inject

def test_inject_writes_limits_and_backup(tmp_path):
    root, info = _synthetic_info(tmp_path)
    summary = mod.inject(str(root))
    assert summary["written"] is True
    on_disk = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))
    spec = on_disk["features"]["observation.state"]
    assert spec["joint_limits"]["low"][7] == -2.5307
    assert spec["joint_limits"]["high"][7] == 2.8798
    assert spec["joint_limits_meta"]["labels"][20] == "WAIST_ROLL"
    assert (root / "meta" / "info.json.pre-inject.bak").exists()
    # backup preserves the pre-injection content (no joint_limits)
    backup = json.loads((root / "meta" / "info.json.pre-inject.bak").read_text(encoding="utf-8"))
    assert "joint_limits" not in backup["features"]["observation.state"]


def test_inject_refuses_existing_without_force(tmp_path):
    root, _ = _synthetic_info(tmp_path)
    mod.inject(str(root))
    with pytest.raises(mod.InjectionConfigError, match="already carries joint_limits"):
        mod.inject(str(root))
    # --force succeeds
    summary = mod.inject(str(root), force=True)
    assert summary["written"] is True


def test_inject_dry_run_writes_nothing(tmp_path):
    root, info = _synthetic_info(tmp_path)
    summary = mod.inject(str(root), dry_run=True)
    assert summary["written"] is False
    on_disk = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))
    assert on_disk == info


def test_inject_guard_mismatch(tmp_path):
    root, _ = _synthetic_info(tmp_path, state_dim=30)
    # a 30-dim state feature cannot host the configured 7+29 span: the
    # injection refuses instead of silently misaligning
    with pytest.raises(mod.InjectionConfigError, match="no state feature"):
        mod.inject(str(root))


# ------------------------------------------------- end-to-end metric alignment

def _limits_meta(low, high, key="state.robot_q_current"):
    return {f"{key}.{i}": {"low": lo, "high": hi} for i, (lo, hi) in enumerate(zip(low, high))}


def test_metric_alignment_new_mapping():
    """A value violating official joint k must be attributed to state dim k+7."""
    n = 10
    # all-zero base keeps every non-target dim safely inside its limits
    # (knee lower bound -0.087 is the tightest: margin ratio 0.029 > 0.02)
    state = np.zeros((n, EXPECTED_DIM))
    # violate official joint 0 (L_LEG_HIP_PITCH, high=2.8798) at state dim 7
    state[3, 7] = 3.5
    # violate official joint 13 (WAIST_ROLL, [-0.52, 0.52]) at state dim 20
    state[5, 20] = -0.9
    # plausible root pose on dims 0-6 (quat |.|<=1, pos ~ meters) -> no violation
    state[:, 0] = 0.5
    state[:, 3] = 0.99

    low, high, labels = mod.build_limits(EXPECTED_DIM)
    ep = EpisodeData(
        episode_index=0,
        num_frames=n,
        timestamps=np.arange(n) / 30.0,
        observation={"state.robot_q_current": state},
        meta={"joint_limits": _limits_meta(low, high), "fps": 30},
    )
    result = JointLimitMetric().compute(ep)
    assert result.assessment["status"] == "exclude"
    by = result.details["by_joint"]
    assert "joint_7" in by and by["joint_7"]["violations"] == 1
    assert "joint_20" in by and by["joint_20"]["violations"] == 1
    # no sentinel-dim or unrelated-dim violations
    unexpected = [k for k in by if k not in ("joint_7", "joint_20")]
    assert not unexpected, unexpected


def test_metric_old_mapping_produced_different_attributions():
    """Documents the historical bug: applying official joint i to dim i
    misattributed violations (e.g. dim 13 judged as WAIST_ROLL)."""
    n = 10
    state = np.zeros((n, EXPECTED_DIM))
    state[:, 13] = -0.9  # violates WAIST_ROLL bounds [-0.52, 0.52] as a dim-13 limit
    state[:, 20] = -0.9  # under old mapping judged as L_WRIST_PITCH [-1.61, 1.61]: inside
    # old (wrong) injection: official joint i -> dim i, dims 29-35 padded ±pi
    old_low = [lo for _, lo, _ in mod.G1_29DOF_JOINT_LIMITS] + [-math.pi] * (EXPECTED_DIM - N_JOINTS)
    old_high = [hi for _, _, hi in mod.G1_29DOF_JOINT_LIMITS] + [math.pi] * (EXPECTED_DIM - N_JOINTS)
    ep_old = EpisodeData(
        episode_index=0,
        num_frames=n,
        timestamps=np.arange(n) / 30.0,
        observation={"state.robot_q_current": state},
        meta={"joint_limits": _limits_meta(old_low, old_high), "fps": 30},
    )
    res_old = JointLimitMetric().compute(ep_old)
    # misattributed: dim 13 judged as WAIST_ROLL, dim 20 judged as L_WRIST_PITCH
    assert "joint_13" in res_old.details["by_joint"]
    assert "joint_20" not in res_old.details["by_joint"]

    # new (correct) injection: dim 13 is official joint 6 (R_LEG_HIP_PITCH,
    # [-2.5307, 2.8798]) -> -0.9 is inside; dim 20 is WAIST_ROLL
    low, high, _ = mod.build_limits(EXPECTED_DIM)
    ep_new = EpisodeData(
        episode_index=0,
        num_frames=n,
        timestamps=np.arange(n) / 30.0,
        observation={"state.robot_q_current": state},
        meta={"joint_limits": _limits_meta(low, high), "fps": 30},
    )
    res_new = JointLimitMetric().compute(ep_new)
    by_new = res_new.details["by_joint"]
    assert "joint_13" not in by_new
    assert "joint_20" in by_new and by_new["joint_20"]["violations"] == n
