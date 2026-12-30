"""Relative single-channel freeze observation (``channel_freeze``).

The metric reports a *non-veto* soft observation when one state channel
stays flat for a sustained window while its peer channels keep moving and
the channel itself was active elsewhere in the episode. It never changes
the episode verdict (``has_finding=False``, ``assessment.status="pass"``),
never reports a channel that never moves in the episode (locked axis,
fixed gripper, unused sensor, constant zero), exempts holds that sit inside
the declared joint-limit near-boundary band, and returns N/A — never
EXCLUDE — when the state cannot support a relative check.
"""

from __future__ import annotations

import ast
import inspect
import re
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rda.audit.dataset_audit import DatasetAuditor, DatasetInfo  # noqa: E402
from rda.audit.episode_audit import EpisodeAuditor  # noqa: E402
from rda.audit.rules import (  # noqa: E402
    CRITICAL_METRICS,
    DIAGNOSTIC_METRICS,
    AuditVerdict,
)
from rda.io.schema import EpisodeData  # noqa: E402
from rda.metrics import ALL_METRICS  # noqa: E402
from rda.metrics.base import MetricAvailability  # noqa: E402
from rda.metrics.channel_freeze import ChannelFreezeMetric  # noqa: E402
from rda.metrics.motion import (  # noqa: E402
    IDLE_FALLBACK_RATIO,
    JointLimitMetric,
    select_idle_threshold,
)
from rda.report.json_report import (  # noqa: E402
    generate_dataset_report,
    generate_episode_report,
    generate_json_report,
)
from rda.report.summary import format_enhanced_summary_text  # noqa: E402

N_FRAMES = 120
FPS = 10
N_CHANNELS = 4
SUSTAINED = JointLimitMetric().sustained_frames  # 12 by default (3 * 4)


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------

def _moving_channels(n_frames: int, n_channels: int, seed: int = 7) -> np.ndarray:
    """Channels that change on *every* step (no flat step anywhere).

    Step magnitudes are drawn from a narrow band well above zero so the
    shared idle-threshold machinery (``select_idle_threshold``) sees a
    unimodal, fully populated histogram and keeps every step active.
    """
    rng = np.random.default_rng(seed)
    steps = 0.02 + 0.005 * rng.random(size=(n_frames - 1, n_channels))
    out = np.zeros((n_frames, n_channels))
    out[1:] = np.cumsum(steps, axis=0)
    return out


def _sinusoid_channels(n_frames: int, n_channels: int, seed: int = 42) -> np.ndarray:
    """Smooth sinusoid + small noise: the golden-set 'healthy' trajectory."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, n_frames)
    out = np.stack([0.3 * np.sin(2 * np.pi * t / 3.0 + j * 0.4) for j in range(n_channels)], axis=1)
    out += rng.normal(0, 0.005, size=out.shape)
    return out.astype(np.float64)


def _moves_then_holds(n_frames: int, hold_from: int, slope: float = 0.01) -> np.ndarray:
    """Ramp for ``t < hold_from`` then hold the last ramp value to the end."""
    x = slope * np.arange(n_frames, dtype=np.float64)
    x[hold_from:] = x[hold_from - 1]
    return x


def _episode(state: np.ndarray, meta: dict | None = None,
             observation: dict | None = None, action: dict | None = None) -> EpisodeData:
    m = {"fps": FPS}
    if meta:
        m.update(meta)
    n = len(state) if state is not None else len(next(iter(action.values())))
    return EpisodeData(
        episode_index=0,
        num_frames=n,
        timestamps=np.arange(n, dtype=np.float64) / FPS,
        observation={"state": state.copy()} if observation is None and state is not None
        else (observation or {}),
        action={"joint_pos": state.copy()} if action is None and state is not None else (action or {}),
        meta=m,
    )


def _freeze_episode(hold_from: int = 60, extra_meta: dict | None = None) -> EpisodeData:
    """Three always-moving peers + channel 3 that ramps then holds."""
    state = _moving_channels(N_FRAMES, N_CHANNELS)
    state[:, 3] = _moves_then_holds(N_FRAMES, hold_from)
    return _episode(state, extra_meta)


def _observations(result) -> list:
    return result.details["soft_observations"]


# ---------------------------------------------------------------------------
# AC-1: relative detection targets exactly the frozen channel
# ---------------------------------------------------------------------------

def test_ac1_relative_freeze_targets_exactly_the_flat_channel():
    hold_from = 60
    ep = _freeze_episode(hold_from=hold_from)
    result = ChannelFreezeMetric().compute(ep)

    assert result.availability == MetricAvailability.AVAILABLE
    assert result.assessment["status"] == "pass"
    assert result.has_finding is False

    obs = _observations(result)
    assert len(obs) == 1, obs
    assert obs[0]["code"] == "CHANNEL_FREEZE_RELATIVE"
    assert obs[0]["evidence_level"] == "OBSERVATION"
    assert obs[0]["severity"] == "observation"
    actual = obs[0]["actual"]
    assert actual["channel_index"] == 3
    # Frames 60..119 are the constant tail; step 59 (x59 -> x60) is the first
    # flat step, so the window spans frames 59..119 inclusive.
    assert actual["start_frame"] == hold_from - 1
    assert actual["end_frame"] == N_FRAMES - 1
    assert actual["run_length"] == N_FRAMES - hold_from
    assert actual["flat_value_min"] == actual["flat_value_max"]
    assert actual["peer_active_fraction"] == 1.0
    assert actual["peer_active_channels"] == 3
    assert actual["own_active_frames_outside"] == hold_from - 1
    assert actual["at_declared_limit"] is False
    assert result.assessment.get("soft_observation_code") == "CHANNEL_FREEZE_RELATIVE"
    assert "does not veto" in result.message
    assert result.message.startswith("Channel freeze SOFT OBSERVATION (non-veto):")


def test_ac1_threshold_is_per_channel_not_a_shared_value():
    """A slow-but-moving channel must not be flagged because fast peers
    exist: each channel is judged against its own theta_j."""
    state = _moving_channels(N_FRAMES, N_CHANNELS)
    slow = 0.0005 * np.arange(N_FRAMES)  # tiny but non-zero every step
    state[:, 3] = slow
    result = ChannelFreezeMetric().compute(_episode(state))
    assert _observations(result) == []
    thetas = {c["channel_index"]: c["theta"] for c in result.details["channel_thresholds"]}
    assert thetas[3] < thetas[0]


# ---------------------------------------------------------------------------
# AC-2 / AC-3 / AC-4: legitimate stillness never produces an observation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("locked_value", [0.7, 0.0])
def test_ac2_locked_channel_is_not_reported(locked_value):
    state = _moving_channels(N_FRAMES, N_CHANNELS)
    state[:, 2] = locked_value
    result = ChannelFreezeMetric().compute(_episode(state))
    assert _observations(result) == []
    assert result.has_finding is False
    assert result.details["never_active_channels"] == [2]
    assert result.measurement["observation_count"] == 0


def test_ac3_all_channels_constant_is_not_reported():
    state = np.full((N_FRAMES, N_CHANNELS), 0.123)
    result = ChannelFreezeMetric().compute(_episode(state))
    assert result.availability == MetricAvailability.AVAILABLE
    assert _observations(result) == []
    assert result.has_finding is False
    assert result.details["never_active_channels"] == list(range(N_CHANNELS))
    assert result.details["max_flat_run"] == N_FRAMES - 1


@pytest.mark.parametrize("builder", [_moving_channels, _sinusoid_channels])
def test_ac4_all_channels_moving_is_clean(builder):
    state = builder(N_FRAMES, N_CHANNELS)
    result = ChannelFreezeMetric().compute(_episode(state))
    assert _observations(result) == []
    assert result.details["at_limit_holds"] == []
    assert result.details["never_active_channels"] == []
    assert result.has_finding is False


def test_ac4_noisy_hold_is_not_a_flat_window():
    """Steps individually below theta_j but accumulating beyond one theta_j
    band over the window are motion/noise, not a frozen channel."""
    rng = np.random.default_rng(3)
    state = _moving_channels(N_FRAMES, N_CHANNELS)
    x = np.empty(N_FRAMES)
    x[:60] = 0.05 * np.arange(60)
    x[60:] = x[59] + rng.normal(0, 0.002, N_FRAMES - 60)
    state[:, 3] = x
    result = ChannelFreezeMetric().compute(_episode(state))
    own = {c["channel_index"]: c for c in result.details["channel_thresholds"]}[3]
    assert own["max_flat_run"] >= SUSTAINED  # per-step view alone would qualify
    assert result.details["windows_rejected_by_value_range"] >= 1
    assert _observations(result) == []


# ---------------------------------------------------------------------------
# AC-5: short flat segments do not trigger
# ---------------------------------------------------------------------------

def test_ac5_short_flat_segment_with_own_history_does_not_trigger():
    state = _moving_channels(N_FRAMES, N_CHANNELS)
    # channel 3 moves, holds for 10 frames (9 flat steps < sustained), moves again
    x = 0.01 * np.arange(N_FRAMES, dtype=np.float64)
    x[50:60] = x[49]
    x[60:] = x[59] + 0.01 * (np.arange(N_FRAMES - 60))
    state[:, 3] = x
    result = ChannelFreezeMetric().compute(_episode(state))
    assert _observations(result) == []
    assert result.details["max_flat_run"] < SUSTAINED
    own = {c["channel_index"]: c for c in result.details["channel_thresholds"]}[3]
    assert own["active_steps"] >= SUSTAINED  # own history exists, run is just too short


# ---------------------------------------------------------------------------
# AC-6: declared-limit hold exemption
# ---------------------------------------------------------------------------

def _at_limit_state() -> np.ndarray:
    state = _moving_channels(N_FRAMES, N_CHANNELS)
    # ramp to 0.9995 (inside [-1, 1], margin 0.00025 < boundary band 0.001), then hold
    ramp = np.linspace(0.0, 0.9995, 60)
    x = np.empty(N_FRAMES)
    x[:60] = ramp
    x[60:] = ramp[-1]
    state[:, 3] = x
    return state


def test_ac6a_declared_limit_hold_is_exempt_and_recorded():
    ep = _episode(_at_limit_state(), {"joint_limits": [(-1.0, 1.0)] * N_CHANNELS})
    result = ChannelFreezeMetric().compute(ep)
    assert _observations(result) == []
    assert result.details["limit_reference"] == "joint_limits_provided"
    holds = result.details["at_limit_holds"]
    assert len(holds) == 1
    assert holds[0]["channel_index"] == 3
    assert holds[0]["classification"] == "at_declared_limit_hold"
    assert holds[0]["at_declared_limit"] is True
    assert holds[0]["limit_declared_for_channel"] is True
    assert 0.0 <= holds[0]["margin_ratio"] < result.details["boundary_epsilon_ratio_used"]
    assert result.measurement["at_limit_hold_count"] == 1
    assert result.has_finding is False


def test_ac6b_without_declared_limits_the_same_hold_is_observed():
    ep = _episode(_at_limit_state())  # no joint_limits in meta
    result = ChannelFreezeMetric().compute(ep)
    obs = _observations(result)
    assert len(obs) == 1
    assert obs[0]["actual"]["channel_index"] == 3
    assert obs[0]["actual"]["limit_reference"] == "not_provided"
    assert obs[0]["actual"]["limit_declared_for_channel"] is False
    assert obs[0]["actual"]["at_declared_limit"] is False
    assert result.details["limit_reference"] == "not_provided"
    assert result.details["at_limit_holds"] == []


def test_ac6c_declared_limits_but_interior_hold_is_still_observed():
    state = _moving_channels(N_FRAMES, N_CHANNELS)
    ramp = np.linspace(0.0, 0.3, 60)  # far from either boundary
    x = np.empty(N_FRAMES)
    x[:60] = ramp
    x[60:] = ramp[-1]
    state[:, 3] = x
    ep = _episode(state, {"joint_limits": [(-1.0, 1.0)] * N_CHANNELS})
    result = ChannelFreezeMetric().compute(ep)
    obs = _observations(result)
    assert len(obs) == 1
    assert obs[0]["actual"]["limit_reference"] == "joint_limits_provided"
    assert obs[0]["actual"]["limit_declared_for_channel"] is True
    assert obs[0]["actual"]["at_declared_limit"] is False
    assert obs[0]["actual"]["margin_ratio"] == pytest.approx(0.35)


# ---------------------------------------------------------------------------
# AC-7: diagnostic placement, never veto, verdict stays PASS
# ---------------------------------------------------------------------------

def test_ac7_registered_as_diagnostic_and_never_critical():
    assert "channel_freeze" in DIAGNOSTIC_METRICS
    assert "channel_freeze" not in CRITICAL_METRICS
    assert "channel_freeze" in {cls.name for cls in ALL_METRICS}
    # runs under the default (no tier) auditor
    assert "channel_freeze" in EpisodeAuditor().audit(_freeze_episode()).metrics


@pytest.mark.parametrize(
    "episode",
    [
        _freeze_episode(),
        _freeze_episode(extra_meta={"joint_limits": [(-1.0, 1.0)] * 4}),
        _episode(np.full((N_FRAMES, N_CHANNELS), 0.0)),
        _episode(_moving_channels(N_FRAMES, N_CHANNELS)),
        _episode(np.full((N_FRAMES, 1), 1.0)),
        _episode(_moving_channels(10, N_CHANNELS)),
        _episode(np.array([[0.0, 1.0], [np.nan, 1.0], [1.0, 1.0]])),
        _episode(None, observation={}, action={"joint_pos": _moving_channels(N_FRAMES, 2)}),
    ],
)
def test_ac7_status_is_never_exclude_or_review(episode):
    result = ChannelFreezeMetric().compute(episode)
    assert result.assessment["status"] not in ("exclude", "review")
    assert result.has_finding is False
    assert result.assessment["status"] in ("pass", "na")


def test_ac7_frozen_channel_episode_audits_to_pass():
    audit = EpisodeAuditor().audit(_freeze_episode())
    assert audit.verdict == AuditVerdict.PASS
    cf = audit.metrics["channel_freeze"]
    assert cf.has_finding is False
    assert cf.assessment["status"] == "pass"
    assert len(cf.details["soft_observations"]) == 1
    assert "channel_freeze" not in {n for n, m in audit.metrics.items() if m.has_finding}


def test_ac7_purely_observational_under_behavior_upgrade_opt_in():
    """Even with the opt-in behavior upgrade the observation stays PASS."""
    from rda.audit.rules import compute_behavior_severity, upgrade_verdict_by_behavior

    audit = EpisodeAuditor().audit(_freeze_episode())
    results = list(audit.metrics.values())
    without = [m for m in results if m.name != "channel_freeze"]
    assert upgrade_verdict_by_behavior(audit.verdict, results, enabled=True) == \
        upgrade_verdict_by_behavior(audit.verdict, without, enabled=True)
    assert "channel_freeze" not in {f["metric"] for f in compute_behavior_severity(results)[1]}


# ---------------------------------------------------------------------------
# AC-9: threshold traceability
# ---------------------------------------------------------------------------

def test_ac9_theta_equals_select_idle_threshold_on_same_series():
    ep = _freeze_episode()
    result = ChannelFreezeMetric().compute(ep)
    state = ep.observation["state"]
    for entry in result.details["channel_thresholds"]:
        j = entry["channel_index"]
        theta, method = select_idle_threshold(
            np.abs(np.diff(state[:, j])),
            fallback_ratio=IDLE_FALLBACK_RATIO,
        )
        assert entry["theta"] == theta
        assert entry["theta_method"] == method
        assert entry["theta_method"] in ("bimodal_gap", "median_ratio", "floor")


def test_ac9_details_echo_every_parameter_with_source():
    result = ChannelFreezeMetric().compute(_freeze_episode())
    details = result.details
    used = sorted(k for k in details if k.endswith("_used"))
    assert used, "no *_used keys"
    for key in used:
        assert f"{key[:-5]}_source" in details, f"missing source for {key}"
        assert details[f"{key[:-5]}_source"], f"empty source for {key}"
    expected = {
        "sustained_frames_used", "peer_active_fraction_min_used",
        "peer_min_active_channels_used", "own_history_min_active_steps_used",
        "idle_fallback_ratio_used", "abs_threshold_floor_used", "num_bins_used",
        "min_low_cluster_fraction_used", "approach_threshold_used",
        "boundary_band_fraction_used", "boundary_epsilon_ratio_used",
    }
    assert expected <= set(used)
    assert details["sustained_frames_used"] == SUSTAINED
    assert details["sustained_frames_source"].startswith("derived_from_joint_limit_soft")
    assert details["own_history_min_active_steps_used"] == SUSTAINED
    assert details["boundary_epsilon_ratio_used"] == pytest.approx(
        details["approach_threshold_used"] * details["boundary_band_fraction_used"]
    )
    assert details["soft_reason_code"] == "CHANNEL_FREEZE_RELATIVE"
    assert "dead sensor" in details["non_veto_note"]
    assert "does not veto" in details["non_veto_note"]


def test_ac9_parameters_are_configurable_and_echoed():
    ep = _freeze_episode()
    custom = ChannelFreezeMetric(
        sustained_frames=5, peer_active_fraction_min=0.2, peer_min_active_channels=2,
        own_history_min_active_steps=3, idle_fallback_ratio=0.2,
    )
    d = custom.compute(ep).details
    assert d["sustained_frames_used"] == 5
    assert d["peer_active_fraction_min_used"] == 0.2
    assert d["peer_min_active_channels_used"] == 2
    assert d["own_history_min_active_steps_used"] == 3
    assert d["idle_fallback_ratio_used"] == 0.2
    # a stricter peer-channel gate (2 moving peers required, only... all 3 move) still fires
    assert len(d["soft_observations"]) == 1
    strict = ChannelFreezeMetric(peer_min_active_channels=4).compute(ep).details
    assert strict["soft_observations"] == []
    # own-history gate: channel moved for only 2 active steps before holding
    state = _moving_channels(N_FRAMES, N_CHANNELS)
    x = np.empty(N_FRAMES)
    x[:3] = [0.0, 0.01, 0.02]
    x[3:] = 0.02
    state[:, 3] = x
    assert len(ChannelFreezeMetric(own_history_min_active_steps=2).compute(_episode(state)).details["soft_observations"]) == 1
    assert ChannelFreezeMetric(own_history_min_active_steps=3).compute(_episode(state)).details["soft_observations"] == []


# ---------------------------------------------------------------------------
# AC-9 / N-1: *_source labels are truthful when a derived/definitional default
# is overridden through __init__ (JointLimitMetric "init_arg" convention)
# ---------------------------------------------------------------------------

DERIVED_DEFAULT_SOURCES = {
    "sustained_frames_source": "derived_from_joint_limit_soft_sustained_frames(consecutive_frames*4)",
    "peer_active_fraction_min_source": "majority_of_window_steps(definitional_default)",
    "peer_min_active_channels_source": "minimal_relative_criterion_at_least_one_peer",
    "own_history_min_active_steps_source": "derived_from_sustained_frames",
}


def test_ac9_default_config_keeps_derived_source_labels():
    d = ChannelFreezeMetric().compute(_freeze_episode()).details
    for key, label in DERIVED_DEFAULT_SOURCES.items():
        assert d[key] == label, key
    assert "init_arg" not in {d[k] for k in DERIVED_DEFAULT_SOURCES}


def test_ac9_overridden_params_are_labelled_init_arg():
    d = ChannelFreezeMetric(
        sustained_frames=5, peer_active_fraction_min=0.2,
        peer_min_active_channels=2, own_history_min_active_steps=3,
    ).compute(_freeze_episode()).details
    assert d["sustained_frames_used"] == 5
    assert d["peer_active_fraction_min_used"] == 0.2
    assert d["peer_min_active_channels_used"] == 2
    assert d["own_history_min_active_steps_used"] == 3
    for key in DERIVED_DEFAULT_SOURCES:
        assert d[key] == "init_arg", f"{key} still claims {d[key]!r}"
    # parameters that were NOT overridden keep their own labels
    assert d["idle_fallback_ratio_source"] == "init_or_default_IDLE_FALLBACK_RATIO"
    assert d["boundary_epsilon_ratio_source"] == "approach_threshold*boundary_band_fraction"


def test_ac9_own_history_stays_derived_when_only_sustained_frames_is_overridden():
    """own_history_min_active_steps still follows sustained_frames when the
    caller overrides only the latter, so its derived label remains true."""
    d = ChannelFreezeMetric(sustained_frames=5).compute(_freeze_episode()).details
    assert d["sustained_frames_source"] == "init_arg"
    assert d["own_history_min_active_steps_used"] == 5
    assert d["own_history_min_active_steps_source"] == "derived_from_sustained_frames"
    assert d["peer_active_fraction_min_source"] == DERIVED_DEFAULT_SOURCES["peer_active_fraction_min_source"]
    assert d["peer_min_active_channels_source"] == DERIVED_DEFAULT_SOURCES["peer_min_active_channels_source"]


@pytest.mark.parametrize("kwargs, overridden", [
    ({"sustained_frames": 5}, ["sustained_frames_source"]),
    ({"peer_active_fraction_min": 0.2}, ["peer_active_fraction_min_source"]),
    ({"peer_min_active_channels": 2}, ["peer_min_active_channels_source"]),
    ({"own_history_min_active_steps": 3}, ["own_history_min_active_steps_source"]),
])
def test_ac9_each_override_switches_only_its_own_label(kwargs, overridden):
    d = ChannelFreezeMetric(**kwargs).compute(_freeze_episode()).details
    for key, default_label in DERIVED_DEFAULT_SOURCES.items():
        expected = "init_arg" if key in overridden else default_label
        assert d[key] == expected, key


def test_ac9_no_module_level_absolute_threshold_constants():
    source = inspect.getsource(sys.modules["rda.metrics.channel_freeze"])
    tree = ast.parse(source)
    numeric_constants = []
    for node in tree.body:
        targets = []
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets = [node.target]
        for tgt in targets:
            if isinstance(tgt, ast.Name) and isinstance(node.value, ast.Constant) \
                    and isinstance(node.value.value, (int, float)):
                numeric_constants.append(tgt.id)
    assert numeric_constants == [], numeric_constants


# ---------------------------------------------------------------------------
# AC-10: N/A discipline
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "episode, reason",
    [
        (_episode(None, observation={}, action={"joint_pos": _moving_channels(N_FRAMES, 2)}),
         "state_array_missing"),
        (_episode(np.array([[0.0, 1.0], [np.nan, 1.0], [1.0, 1.0]] * 10)), "non_finite_state"),
        (_episode(np.array([[np.inf, 1.0], [0.0, 1.0]] * 10)), "non_finite_state"),
        (_episode(np.ones((N_FRAMES, 1))), "single_channel_no_peers"),
        (_episode(_moving_channels(SUSTAINED, N_CHANNELS)), "too_few_state_frames"),
    ],
)
def test_ac10_unusable_inputs_are_na_never_exclude(episode, reason):
    result = ChannelFreezeMetric().compute(episode)
    assert result.availability == MetricAvailability.NOT_AVAILABLE
    assert result.assessment["reason"] == reason
    assert result.assessment["status"] == "na"
    assert result.has_finding is False
    assert result.details["soft_observations"] == []
    assert result.message
    # verdict untouched through the full auditor
    audit = EpisodeAuditor(metrics=[ChannelFreezeMetric()]).audit(episode)
    assert audit.verdict == AuditVerdict.PASS


# ---------------------------------------------------------------------------
# AC-11: report consistency (JSON + text)
# ---------------------------------------------------------------------------

def _dataset_result(ep: EpisodeData):
    info = DatasetInfo(
        path="synthetic://channel-freeze",
        num_episodes=1,
        total_frames=ep.num_frames,
        modalities=["state"],
        action_keys=["joint_pos"],
        meta={"fps": FPS},
    )
    return DatasetAuditor().audit_dataset(info, iter([ep]))


def test_ac11_observation_reaches_json_and_text_reports():
    ep = _freeze_episode()
    ds_result = _dataset_result(ep)
    verdict = ds_result.episodes[0].verdict
    assert verdict == AuditVerdict.PASS

    report = generate_json_report(ds_result)
    assert report["report_schema_version"] == "1.5"
    top = [o for o in report["soft_observations"] if o["metric"] == "channel_freeze"]
    assert len(top) == 1
    assert top[0]["code"] == "CHANNEL_FREEZE_RELATIVE"
    assert top[0]["evidence_level"] == "OBSERVATION"
    assert top[0]["episode_index"] == 0
    assert top[0]["actual"]["channel_index"] == 3
    assert top[0]["actual"]["start_frame"] == 59
    assert top[0]["actual"]["end_frame"] == N_FRAMES - 1

    ep_dict = report["episodes"][0]
    assert ep_dict["verdict"] == verdict.value == "PASS"
    per_ep = [o for o in ep_dict["soft_observations"] if o["metric"] == "channel_freeze"]
    assert len(per_ep) == 1 and per_ep[0]["actual"]["channel_index"] == 3
    assert ep_dict["metrics"]["channel_freeze"]["evidence_level"] == "OBSERVATION"
    assert ep_dict["metrics"]["channel_freeze"]["has_finding"] is False

    text = format_enhanced_summary_text(ds_result)
    assert "Observations (non-veto)" in text
    assert "[OBSERVATION] CHANNEL_FREEZE_RELATIVE (episode #0)" in text
    # text and JSON agree on the episode verdict: 1 PASS, 0 EXCLUDE / REVIEW
    assert re.search(r"PASS:\s+1 \(100\.0%\)", text)
    assert re.search(r"REVIEW:\s+0 \( 0\.0%\)", text)
    assert re.search(r"EXCLUDE:\s+0 \( 0\.0%\)", text)

    dataset_report = generate_dataset_report(ds_result)
    assert dataset_report["behavior_summary"]["pass"] == 1
    assert dataset_report["behavior_summary"]["exclude"] == 0
    assert dataset_report["behavior_summary"]["review"] == 0
    episode_report = generate_episode_report(ds_result, 0)
    assert episode_report["evidence_by_metric"]["channel_freeze"] == "OBSERVATION"
    assert "channel_freeze" not in episode_report["hard_fail_issues"]


def test_ac11_clean_episode_has_empty_observation_channels():
    ds_result = _dataset_result(_episode(_moving_channels(N_FRAMES, N_CHANNELS)))
    report = generate_json_report(ds_result)
    assert report["report_schema_version"] == "1.5"
    assert report["soft_observations"] == []
    assert report["episodes"][0]["soft_observations"] == []
    assert "Observations (non-veto)" not in format_enhanced_summary_text(ds_result)


# ---------------------------------------------------------------------------
# AC-11 / N-2: every observation message states that a dead sensor cannot be
# distinguished from a legitimate hold (contract §8), in JSON and in text
# ---------------------------------------------------------------------------

INDISTINGUISHABLE = "cannot be distinguished"


def _two_channel_freeze_episode() -> EpisodeData:
    """Channels 2 and 3 ramp then hold at different points; 0 and 1 keep moving."""
    state = _moving_channels(N_FRAMES, N_CHANNELS)
    state[:, 2] = _moves_then_holds(N_FRAMES, 40)
    state[:, 3] = _moves_then_holds(N_FRAMES, 70, slope=0.02)
    return _episode(state)


def test_ac11_every_observation_message_states_indistinguishability():
    ep = _two_channel_freeze_episode()
    result = ChannelFreezeMetric().compute(ep)
    obs = _observations(result)
    assert [o["actual"]["channel_index"] for o in obs] == [2, 3]
    for o in obs:
        assert INDISTINGUISHABLE in o["message"]
        assert "does not veto" in o["message"]
        assert "non-veto observation" in o["message"]
        assert o["evidence_level"] == "OBSERVATION"
    # observation-only change: metric stays a non-veto pass
    assert result.has_finding is False
    assert result.assessment["status"] == "pass"
    assert INDISTINGUISHABLE in result.details["non_veto_note"]
    assert INDISTINGUISHABLE in result.message


def test_ac11_indistinguishability_note_reaches_json_and_text_channels():
    ds_result = _dataset_result(_two_channel_freeze_episode())
    report = generate_json_report(ds_result)
    per_ep = [o for o in report["episodes"][0]["soft_observations"]
              if o["metric"] == "channel_freeze"]
    top = [o for o in report["soft_observations"] if o["metric"] == "channel_freeze"]
    assert len(per_ep) == len(top) == 2
    for o in per_ep + top:
        assert INDISTINGUISHABLE in o["message"]
        assert o["evidence_level"] == "OBSERVATION"
    metric = report["episodes"][0]["metrics"]["channel_freeze"]
    assert metric["has_finding"] is False
    assert metric["assessment"]["status"] == "pass"

    text = format_enhanced_summary_text(ds_result)
    assert "Observations (non-veto)" in text
    text_lines = [ln for ln in text.splitlines() if "CHANNEL_FREEZE_RELATIVE" in ln]
    assert len(text_lines) == 2, text_lines
    for ln in text_lines:
        assert INDISTINGUISHABLE in ln, ln
        assert "[OBSERVATION]" in ln
    # verdict untouched and shown as PASS in the text channel
    assert re.search(r"PASS:\s+1 \(100\.0%\)", text)


def test_ac11_clean_episode_text_has_no_indistinguishability_note():
    ds_result = _dataset_result(_episode(_moving_channels(N_FRAMES, N_CHANNELS)))
    text = format_enhanced_summary_text(ds_result)
    assert "CHANNEL_FREEZE_RELATIVE" not in text
    assert INDISTINGUISHABLE not in text
