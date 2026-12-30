"""Channel-freeze relative observation: one channel flat while its peers move.

The whole-episode frozen check (``idle_ratio`` + ``check_frozen_episode``)
looks at the *aggregate* motion of an episode. A single joint or sensor
channel that stops updating while every other channel keeps moving leaves
that aggregate largely untouched, so it is invisible to the whole-episode
check. :class:`ChannelFreezeMetric` closes that gap with a *relative*
criterion and reports the outcome as a non-veto soft observation
(``evidence_level="OBSERVATION"``, ``has_finding=False``). It never changes
the episode verdict: within a single episode a dead sensor is
indistinguishable from a legitimate hold (e.g. a closed gripper), and there
is no calibrated data to promote this signal to REVIEW or EXCLUDE.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from rda.io.schema import EpisodeData
from rda.metrics.base import MetricBase, MetricResult
from rda.metrics.motion import (
    IDLE_FALLBACK_RATIO,
    JointLimitMetric,
    _resolve_state_array,
    select_idle_threshold,
)


def _contiguous_runs(mask: np.ndarray) -> List[Tuple[int, int]]:
    """Return every maximal ``True`` run of a boolean array as ``(start, end)``.

    ``end`` is exclusive. An all-``True`` array yields ``[(0, n)]``; an
    all-``False`` array yields ``[]``.
    """
    if mask.size == 0:
        return []
    m = mask.astype(np.int8)
    padded = np.concatenate([[0], m, [0]])
    changes = np.diff(padded)
    starts = np.where(changes == 1)[0]
    ends = np.where(changes == -1)[0]
    return [(int(s), int(e)) for s, e in zip(starts, ends)]


class ChannelFreezeMetric(MetricBase):
    """Relative single-channel freeze observation (non-veto).

    A window ``W`` of channel ``j`` is reported as a soft observation only
    when **all four** conditions hold (design-sourced, not benchmark-tuned):

    1. **Channel flat** — every step ``t`` in ``W`` satisfies
       ``|x_j[t+1] - x_j[t]| < theta_j``, where ``theta_j`` is produced by the
       existing :func:`~rda.metrics.motion.select_idle_threshold` applied to
       channel ``j``'s own step series, with the same parameters as
       ``IdleRatioMetric`` (``idle_fallback_ratio`` / ``abs_threshold_floor``
       / ``num_bins`` / ``min_low_cluster_fraction``). No new fixed absolute
       threshold is introduced; the per-channel method (``bimodal_gap`` /
       ``median_ratio`` / ``floor``) is echoed in ``details``. A run of
       individually small steps only counts as a flat window when the values
       across the whole window also stay within one ``theta_j`` band
       (``max - min < theta_j``), so accumulated motion or step noise never
       passes as "frozen".
    2. **Peers moving** — let a peer ``k`` be *active* at step ``t`` when
       ``|dx_k[t]| >= theta_k``. A step of ``W`` counts as "peer moving"
       when at least one peer is active. The share of such steps must be a
       majority (``peer_active_fraction_min``, default ``0.5`` — a
       definitional constant in the same sense as the joint-limit
       minimal non-isolated run length, not a benchmark-tuned value: "the
       peers kept moving" means they moved during most of the window, and
       a window inside a whole-arm pause therefore never qualifies), and
       at least ``peer_min_active_channels`` peers (default 1 — the
       minimal relative criterion; fewer than two channels is N/A for
       exactly this reason) must be active somewhere in ``W``.
    3. **Own motion history** — channel ``j`` must have been active for at
       least ``own_history_min_active_steps`` steps outside ``W`` (default
       ``sustained_frames``: a channel has to show a moving history at least
       one sustained dwell long before a later flat run can be called a
       freeze). A channel that never moves in the episode — a locked axis, a
       fixed gripper, an unused sensor, constant zero or constant non-zero —
       therefore never produces an observation, nor does a channel whose
       whole motion history is shorter than one dwell (e.g. a gripper that
       closes once and then holds).
    4. **Sustained** — ``len(W) >= sustained_frames`` (default
       ``JointLimitMetric().sustained_frames``, i.e. ``consecutive_frames *
       4``: the same dwell the joint-limit soft observation requires, four
       times the hard boundary-stuck dwell, so a natural pause is not
       reported as a freeze).

    **Declared-limit hold exemption.** When ``episode.meta["joint_limits"]``
    declares limits for channel ``j`` and the flat values of ``W`` lie
    inside the limits but within the joint-limit near-boundary band
    (``boundary_epsilon_ratio = approach_threshold *
    boundary_band_fraction``), the run is recorded under
    ``details["at_limit_holds"]`` instead of being reported as a freeze.

    **N/A discipline.** Missing state, non-finite state, fewer than two
    channels (no peers) or too few frames yield ``NOT_AVAILABLE`` with an
    explicit reason. Data corruption is the L1 ``invalid_values`` gate's
    job; this metric never returns EXCLUDE or REVIEW.

    Configurable parameters
    -----------------------
    Every parameter is echoed in ``details`` as ``<name>_used`` plus a
    ``<name>_source`` label. A parameter with a derived or definitional
    default (``sustained_frames``, ``peer_active_fraction_min``,
    ``peer_min_active_channels``, ``own_history_min_active_steps``) is
    labelled ``"init_arg"`` when its value was supplied through ``__init__``
    (same convention as ``JointLimitMetric.sustained_frames_source``) and
    keeps its ``derived_from_...`` / definitional label otherwise.

    sustained_frames : int | None = None
        Minimum flat-run length (steps). Defaults to
        ``JointLimitMetric().sustained_frames``.
    peer_active_fraction_min : float | None = None
        Minimum share of steps in ``W`` with at least one active peer.
        Defaults to ``0.5`` (majority of the window).
    peer_min_active_channels : int = 1
        Minimum number of peers active somewhere inside ``W``.
    own_history_min_active_steps : int | None = None
        Minimum number of active steps of channel ``j`` outside ``W``.
        Defaults to ``sustained_frames``.
    idle_fallback_ratio, abs_threshold_floor, num_bins, min_low_cluster_fraction
        Forwarded unchanged to :func:`select_idle_threshold` (same defaults
        as ``IdleRatioMetric``).
    approach_threshold, boundary_band_fraction : float | None = None
        Near-boundary band for the declared-limit exemption. Default to the
        ``JointLimitMetric`` values.
    """

    name = "channel_freeze"
    description = (
        "Relative channel-freeze observation: one state channel flat for a "
        "sustained window while peer channels keep moving and the channel "
        "was active elsewhere in the episode (non-veto OBSERVATION)."
    )

    SOFT_REASON_CODE = "CHANNEL_FREEZE_RELATIVE"

    PEER_ACTIVE_FRACTION_MAJORITY: float = 0.5
    """Default ``peer_active_fraction_min``: peers must move during a
    majority of the window's steps (definitional, not benchmark-tuned)."""

    LIMIT_REFERENCE_PROVIDED = "joint_limits_provided"
    LIMIT_REFERENCE_NOT_PROVIDED = "not_provided"

    INDISTINGUISHABLE_NOTE = (
        "Within a single episode a dead sensor cannot be distinguished "
        "from a legitimate hold (e.g. a closed gripper); this "
        "observation does not veto."
    )
    """Appended to every soft observation message so the JSON per-episode
    ``soft_observations[].message`` and the text ``Observations (non-veto)``
    line both state that the observation cannot tell the two cases apart."""

    SOURCE_INIT_ARG = "init_arg"
    """``*_source`` label for a derived/definitional parameter whose value was
    passed through ``__init__`` instead of being derived (same convention as
    ``JointLimitMetric.sustained_frames_source``)."""

    def __init__(
        self,
        sustained_frames: int | None = None,
        peer_active_fraction_min: float | None = None,
        peer_min_active_channels: int = 1,
        own_history_min_active_steps: int | None = None,
        idle_fallback_ratio: float = IDLE_FALLBACK_RATIO,
        abs_threshold_floor: float = 1e-6,
        num_bins: int = 30,
        min_low_cluster_fraction: float = 0.1,
        approach_threshold: float | None = None,
        boundary_band_fraction: float | None = None,
    ) -> None:
        joint_limit_defaults = JointLimitMetric()
        # Which derived/definitional parameters were supplied by the caller;
        # the matching *_source label switches to "init_arg" for those.
        self._sustained_frames_from_init = sustained_frames is not None
        self._peer_active_fraction_min_from_init = peer_active_fraction_min is not None
        self._peer_min_active_channels_from_init = (
            peer_min_active_channels != 1
        )
        self._own_history_min_active_steps_from_init = (
            own_history_min_active_steps is not None
        )
        self.sustained_frames = (
            int(joint_limit_defaults.sustained_frames)
            if sustained_frames is None
            else int(sustained_frames)
        )
        self.peer_active_fraction_min = (
            self.PEER_ACTIVE_FRACTION_MAJORITY
            if peer_active_fraction_min is None
            else float(peer_active_fraction_min)
        )
        self.peer_min_active_channels = int(peer_min_active_channels)
        self.own_history_min_active_steps = (
            self.sustained_frames
            if own_history_min_active_steps is None
            else int(own_history_min_active_steps)
        )
        self.idle_fallback_ratio = float(idle_fallback_ratio)
        self.abs_threshold_floor = float(abs_threshold_floor)
        self.num_bins = int(num_bins)
        self.min_low_cluster_fraction = float(min_low_cluster_fraction)
        self.approach_threshold = (
            float(joint_limit_defaults.approach_threshold)
            if approach_threshold is None
            else float(approach_threshold)
        )
        self.boundary_band_fraction = (
            float(joint_limit_defaults.boundary_band_fraction)
            if boundary_band_fraction is None
            else float(boundary_band_fraction)
        )

    # ----- helpers --------------------------------------------------------

    @staticmethod
    def _limit_for_channel(
        limits: Dict[str, Tuple[float, float]], j: int
    ) -> Optional[Tuple[float, float]]:
        """Resolve the declared ``(low, high)`` for state channel ``j``.

        Mirrors the lookup used by :class:`JointLimitMetric`: dotted keys
        (``observation.state.<j>`` / ``state.<j>``) first, then the plain
        index, then positional order.
        """
        keys = list(limits.keys())
        if keys and all("." in k for k in keys):
            for prefix in ("observation.state", "state"):
                dotted = f"{prefix}.{j}"
                if dotted in limits:
                    return limits[dotted]
        if str(j) in limits:
            return limits[str(j)]
        if j < len(keys):
            return limits[keys[j]]
        return None

    def _base_details(self) -> Dict[str, Any]:
        boundary_epsilon = self.approach_threshold * self.boundary_band_fraction
        return {
            "soft_observations": [],
            "at_limit_holds": [],
            "channel_thresholds": [],
            "never_active_channels": [],
            "channels_checked": 0,
            "max_flat_run": 0,
            "sustained_frames_used": self.sustained_frames,
            "sustained_frames_source": (
                self.SOURCE_INIT_ARG if self._sustained_frames_from_init
                else "derived_from_joint_limit_soft_sustained_frames(consecutive_frames*4)"
            ),
            "peer_active_fraction_min_used": self.peer_active_fraction_min,
            "peer_active_fraction_min_source": (
                self.SOURCE_INIT_ARG if self._peer_active_fraction_min_from_init
                else "majority_of_window_steps(definitional_default)"
            ),
            "peer_min_active_channels_used": self.peer_min_active_channels,
            "peer_min_active_channels_source": (
                self.SOURCE_INIT_ARG if self._peer_min_active_channels_from_init
                else "minimal_relative_criterion_at_least_one_peer"
            ),
            "own_history_min_active_steps_used": self.own_history_min_active_steps,
            "own_history_min_active_steps_source": (
                self.SOURCE_INIT_ARG if self._own_history_min_active_steps_from_init
                else "derived_from_sustained_frames"
            ),
            "idle_fallback_ratio_used": self.idle_fallback_ratio,
            "idle_fallback_ratio_source": "init_or_default_IDLE_FALLBACK_RATIO",
            "abs_threshold_floor_used": self.abs_threshold_floor,
            "abs_threshold_floor_source": "init_or_default_idle_threshold_floor",
            "num_bins_used": self.num_bins,
            "num_bins_source": "init_or_default_idle_threshold_histogram",
            "min_low_cluster_fraction_used": self.min_low_cluster_fraction,
            "min_low_cluster_fraction_source": "init_or_default_idle_threshold_low_cluster",
            "approach_threshold_used": self.approach_threshold,
            "approach_threshold_source": "init_or_default_D14",
            "boundary_band_fraction_used": self.boundary_band_fraction,
            "boundary_band_fraction_source": "init_or_default_fraction_of_approach_threshold",
            "boundary_epsilon_ratio_used": round(boundary_epsilon, 8),
            "boundary_epsilon_ratio_source": "approach_threshold*boundary_band_fraction",
            "soft_trigger_criterion": (
                "relative_channel_freeze"
                "(flat_run>=sustained_frames AND window_value_range<theta "
                "AND peer_active_fraction>=min "
                "AND peer_active_channels>=min AND own_active_steps_outside>=min); "
                "declared-limit hold inside boundary band is exempt"
            ),
            "soft_reason_code": self.SOFT_REASON_CODE,
            "non_veto_note": self.INDISTINGUISHABLE_NOTE,
        }

    # ----- main compute ---------------------------------------------------

    def compute(self, episode: EpisodeData) -> MetricResult:
        details = self._base_details()
        raw_limits = episode.meta.get("joint_limits") if episode.meta else None
        limits = JointLimitMetric._normalize_joint_limits(raw_limits)
        details["limit_reference"] = (
            self.LIMIT_REFERENCE_PROVIDED if limits else self.LIMIT_REFERENCE_NOT_PROVIDED
        )

        state = _resolve_state_array(episode)
        if state is None:
            return MetricResult.make_na(
                name=self.name,
                reason="state_array_missing",
                message="observation.state (or state.*) not available; skipping check.",
                details=details,
            )
        state = np.asarray(state, dtype=np.float64)
        if state.ndim == 1:
            state = state.reshape(-1, 1)

        if not np.all(np.isfinite(state)):
            return MetricResult.make_na(
                name=self.name,
                reason="non_finite_state",
                message="observation.state contains NaN/Inf; skipping check.",
                details=details,
            )

        n_frames, n_channels = state.shape
        details["channels_checked"] = n_channels
        if n_channels < 2:
            return MetricResult.make_na(
                name=self.name,
                reason="single_channel_no_peers",
                message="Fewer than 2 state channels; no peer reference for a relative check.",
                details=details,
            )

        steps = np.abs(np.diff(state, axis=0))
        details["min_steps_required"] = self.sustained_frames + 1
        if steps.shape[0] < self.sustained_frames + 1:
            return MetricResult.make_na(
                name=self.name,
                reason="too_few_state_frames",
                message=(
                    f"Fewer than {self.sustained_frames + 1} state steps — cannot host "
                    "both a sustained flat run and an own-history active step."
                ),
                details=details,
            )
        if not np.all(np.isfinite(steps)):
            return MetricResult.make_na(
                name=self.name,
                reason="non_finite_state",
                message="State step series overflowed to NaN/Inf; skipping check.",
                details=details,
            )

        # Per-channel idle threshold, reusing the shared selection machinery.
        thetas = np.zeros(n_channels, dtype=np.float64)
        methods: List[str] = []
        for j in range(n_channels):
            theta, method = select_idle_threshold(
                steps[:, j],
                fallback_ratio=self.idle_fallback_ratio,
                abs_threshold_floor=self.abs_threshold_floor,
                num_bins=self.num_bins,
                min_low_cluster_fraction=self.min_low_cluster_fraction,
            )
            thetas[j] = theta
            methods.append(method)

        active = steps >= thetas[None, :]  # False == flat step
        active_counts = active.sum(axis=0)
        flat = ~active

        boundary_epsilon = self.approach_threshold * self.boundary_band_fraction
        observations: List[Dict[str, Any]] = []
        at_limit_holds: List[Dict[str, Any]] = []
        channel_thresholds: List[Dict[str, Any]] = []
        max_flat_run = 0
        value_range_rejects = 0

        for j in range(n_channels):
            runs = _contiguous_runs(flat[:, j])
            longest = max((e - s for s, e in runs), default=0)
            max_flat_run = max(max_flat_run, longest)
            channel_thresholds.append({
                "channel_index": j,
                "theta": float(thetas[j]),
                "theta_method": methods[j],
                "active_steps": int(active_counts[j]),
                "max_flat_run": int(longest),
            })
            if active_counts[j] == 0:
                details["never_active_channels"].append(j)
                continue
            if longest < self.sustained_frames:
                continue

            limit = self._limit_for_channel(limits, j) if limits else None
            peers = [k for k in range(n_channels) if k != j]
            peer_active = active[:, peers]
            for start, end in runs:
                run_length = end - start
                if run_length < self.sustained_frames:
                    continue

                # (2) peers moving
                window_peer_active = peer_active[start:end]
                peer_active_fraction = float(np.mean(window_peer_active.any(axis=1)))
                peer_active_channels = int(
                    np.count_nonzero(window_peer_active.any(axis=0))
                )
                if peer_active_fraction < self.peer_active_fraction_min:
                    continue
                if peer_active_channels < self.peer_min_active_channels:
                    continue

                # (3) own motion history outside W (W itself is flat)
                own_active_outside = int(active_counts[j])
                if own_active_outside < self.own_history_min_active_steps:
                    continue

                window_values = state[start:end + 1, j]
                v_min = float(np.min(window_values))
                v_max = float(np.max(window_values))
                # Window integrity: a run of individually small steps can still
                # add up to real motion (or be pure noise). The whole window
                # must stay within ONE idle-threshold band of itself, otherwise
                # it is not "flat" — same theta_j, no additional constant.
                value_range = v_max - v_min
                if value_range >= thetas[j]:
                    value_range_rejects += 1
                    continue
                at_declared_limit = False
                margin_ratio: Optional[float] = None
                if limit is not None:
                    low, high = float(limit[0]), float(limit[1])
                    joint_range = high - low
                    if joint_range > 0:
                        margin_ratio = float(min(v_min - low, high - v_max) / joint_range)
                        at_declared_limit = (
                            0.0 <= margin_ratio < boundary_epsilon
                        )

                record = {
                    "channel_index": j,
                    "start_step": start,
                    "end_step": end,
                    "start_frame": start,
                    "end_frame": end,
                    "run_length": int(run_length),
                    "flat_value_min": v_min,
                    "flat_value_max": v_max,
                    "flat_value_range": float(value_range),
                    "flat_value_range_limit": float(thetas[j]),
                    "theta": float(thetas[j]),
                    "theta_method": methods[j],
                    "peer_active_fraction": round(peer_active_fraction, 6),
                    "peer_active_channels": peer_active_channels,
                    "peer_channels": len(peers),
                    "own_active_frames_outside": own_active_outside,
                    "limit_reference": details["limit_reference"],
                    "limit_declared_for_channel": limit is not None,
                    "at_declared_limit": at_declared_limit,
                    "margin_ratio": (
                        round(margin_ratio, 8) if margin_ratio is not None else None
                    ),
                }

                # Declared-limit hold: exempt from the freeze observation.
                if at_declared_limit:
                    record["classification"] = "at_declared_limit_hold"
                    at_limit_holds.append(record)
                    continue

                record["classification"] = "channel_freeze_relative"
                observations.append({
                    "code": self.SOFT_REASON_CODE,
                    "evidence_level": "OBSERVATION",
                    "severity": "observation",
                    "message": (
                        f"Channel {j} stayed flat for {run_length} step(s) "
                        f"(frames {start}-{end}) while peers kept moving "
                        f"(peer_active_fraction={peer_active_fraction:.2f}); "
                        f"non-veto observation. {self.INDISTINGUISHABLE_NOTE}"
                    ),
                    "criterion": details["soft_trigger_criterion"],
                    "actual": record,
                })

        details["soft_observations"] = observations
        details["at_limit_holds"] = at_limit_holds
        details["channel_thresholds"] = channel_thresholds
        details["max_flat_run"] = int(max_flat_run)
        details["windows_rejected_by_value_range"] = int(value_range_rejects)

        measurement = {
            "score_compat": 1.0,
            "observation_count": len(observations),
            "at_limit_hold_count": len(at_limit_holds),
            "channels_checked": n_channels,
            "never_active_channels": len(details["never_active_channels"]),
            "max_flat_run": int(max_flat_run),
        }

        if observations:
            affected = sorted({o["actual"]["channel_index"] for o in observations})
            msg = (
                f"Channel freeze SOFT OBSERVATION (non-veto): {len(observations)} "
                f"window(s) on channel(s) {affected} stayed flat for >= "
                f"{self.sustained_frames} step(s) while peer channels kept "
                f"moving. {self.INDISTINGUISHABLE_NOTE}"
            )
            result = MetricResult.make_pass(
                name=self.name,
                measurement=measurement,
                message=msg,
                details=details,
            )
            result.assessment["soft_observation_code"] = self.SOFT_REASON_CODE
            return result

        msg = (
            f"No relative channel freeze: no state channel stayed flat for >= "
            f"{self.sustained_frames} step(s) while peers moved "
            f"({n_channels} channels checked, "
            f"{len(details['never_active_channels'])} never active, "
            f"{len(at_limit_holds)} declared-limit hold(s))."
        )
        return MetricResult.make_pass(
            name=self.name,
            measurement=measurement,
            message=msg,
            details=details,
        )
