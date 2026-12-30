"""Motion metrics: JointLimitMetric, VelocityMetric, ActionDiscontinuityMetric, IdleRatioMetric.

These metrics answer the motion half of Q2: "Are the robot data's
time and motion sane?" — focusing on joint limits, action
smoothness, and idle/effective-motion ratio.
"""
from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from rda.io.schema import EpisodeData
from rda.metrics.base import MetricBase, MetricResult, MetricAvailability


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------

def _resolve_state_array(episode: EpisodeData) -> Optional[np.ndarray]:
    """Resolve the best state array from observation, supporting both
    flat and hierarchical LeRobot field naming conventions.

    Resolution order:
      1. Flat ``"state"`` key  (backward-compatible with standard datasets)
      2. Hierarchical ``"state.*"`` keys — prefer known comprehensive
         sub-state names (``robot_q_current``), then the highest-dimension
         array (most complete joint representation), then first available.

    Args:
        episode: The episode whose observation dict is inspected.

    Returns:
        The best matching state ndarray, or ``None``.
    """
    obs = episode.observation
    if not obs:
        return None

    # 1. Flat "state" key — backward-compatible
    if "state" in obs:
        val = obs["state"]
        if isinstance(val, np.ndarray) and val.ndim >= 2:
            return val

    # 2. Hierarchical "state.*" keys (LeRobot v3.0+ convention)
    state_keys = [k for k in obs if k.startswith("state.")]
    if not state_keys:
        return None

    # Prefer known comprehensive sub-state names
    for preferred in ("state.robot_q_current", "state.qpos", "state.joint_pos"):
        if preferred in obs:
            val = obs[preferred]
            if isinstance(val, np.ndarray) and val.ndim >= 2:
                return val

    # Pick the highest-dimension 2-D array (most complete joint state)
    best: Optional[np.ndarray] = None
    best_cols = 0
    for key in state_keys:
        val = obs[key]
        if isinstance(val, np.ndarray) and val.ndim >= 2:
            cols = val.shape[1] if val.ndim >= 2 else 1
            if cols > best_cols:
                best = val
                best_cols = cols
    if best is not None:
        return best

    # Last resort: return first state.* value
    first = obs[state_keys[0]]
    if isinstance(first, np.ndarray):
        return first
    return None


def _primary_action_array(episode: EpisodeData) -> Optional[np.ndarray]:
    """Find the primary action array from an episode.

    Looks for well-known action keys (``joint_pos``, ``position``,
    ``action``, ``actions``, ``end_pose``, ``start_pos``) first, then
    falls back to the highest-dimensional 2-D floating-point action
    array (most complete control signal), then to any action array at all.

    Args:
        episode: The episode to search for an action array in.

    Returns:
        The primary action ndarray, or ``None`` if no action data exists.
    """
    if not episode.action:
        return None
    for preferred in ("joint_pos", "position", "action", "actions", "end_pose", "start_pos", "gripper_width"):
        if preferred in episode.action:
            arr = episode.action[preferred]
            if isinstance(arr, np.ndarray) and arr.ndim >= 1:
                return arr
    # Fallback: pick the highest-dimension 2-D float array.
    # For multi-action datasets (e.g. G1_WBT with ee_action, hand_cmd,
    # robot_q_desired), this selects the most complete control signal.
    best_arr: Optional[np.ndarray] = None
    best_cols = 0
    for arr in episode.action.values():
        if not isinstance(arr, np.ndarray):
            continue
        if arr.ndim >= 2 and np.issubdtype(arr.dtype, np.floating):
            cols = arr.shape[1] if arr.ndim >= 2 else 1
            if cols > best_cols:
                best_arr = arr
                best_cols = cols
    if best_arr is not None:
        return best_arr
    # Last resort: any action array
    first_arr: Optional[np.ndarray] = None
    for arr in episode.action.values():
        if not isinstance(arr, np.ndarray):
            continue
        if first_arr is None:
            first_arr = arr
        if arr.ndim >= 2:
            return arr
    return first_arr


def _percentiles(values: np.ndarray, ps: Tuple[float, ...] = (50.0, 95.0, 99.0)) -> Dict[str, float]:
    """Compute named percentile statistics from a 1-D array.

    Percentile 50 is named ``"median"``; others are named ``"p{int(p)}"``.

    Args:
        values: 1-D array of numeric values.
        ps: Tuple of percentile levels (0–100).

    Returns:
        Dict mapping percentile name to float value.
    """
    if values.size == 0:
        out: Dict[str, float] = {}
        for p in ps:
            key = "median" if p == 50.0 else f"p{int(p) if p == int(p) else p}"
            out[key] = 0.0
        return out
    result: Dict[str, float] = {}
    for p in ps:
        key = "median" if p == 50.0 else f"p{int(p) if p == int(p) else p}"
        result[key] = float(np.percentile(values, p))
    return result


def _mad(values: np.ndarray) -> float:
    """Compute the Median Absolute Deviation (MAD) of a 1-D array.

    MAD is a robust measure of statistical dispersion, less sensitive
    to outliers than standard deviation.

    Args:
        values: 1-D array of numeric values.

    Returns:
        The MAD value as a float. Returns 0.0 for empty arrays.
    """
    if values.size == 0:
        return 0.0
    med = float(np.median(values))
    return float(np.median(np.abs(values - med)))


# Robust scale constants — both are reference-based dispersion measures, so
# they comply with INV-008 / D-003 (no un-sourced fixed sigma threshold).
#   0.6745 = normal MAD  -> sigma consistency constant (Iglewicz & Hoaglin 1993)
#   1.349  = normal IQR  -> sigma consistency constant (same robust-scale family)
_MAD_TO_SIGMA = 0.6745
_IQR_TO_SIGMA = 1.349


def _robust_zscore(values: np.ndarray) -> Tuple[np.ndarray, float, str]:
    """Robust z-scores with a traceable scale fallback when MAD == 0.

    Scale selection order (INV-008 / D-003, no fixed absolute thresholds):
      1. ``mad``              — MAD > 0; original behaviour, unchanged.
      2. ``iqr_div_1p349``    — MAD == 0 but IQR > 0; IQR is another
                                reference-based robust dispersion measure.
      3. ``nonmedian_direct`` — both robust scales are 0 yet some values
                                differ from the median; those points are
                                marked as spikes directly (z = +inf).
      4. ``constant``         — every value equals the median: all zeros.

    Returns:
        ``(z_scores, scale_value, scale_source)``. ``scale_value`` is the raw
        robust dispersion actually used (MAD or IQR); ``scale_source`` is one
        of the labels above so callers can record provenance in details.
    """
    if values.size == 0:
        return np.array([], dtype=np.float64), 0.0, "empty"

    med = float(np.median(values))
    mad = float(np.median(np.abs(values - med)))

    if mad > 0.0:
        z = _MAD_TO_SIGMA * (values - med) / mad
        return z, mad, "mad"

    q1, q3 = np.percentile(values, (25.0, 75.0))
    iqr = float(q3 - q1)
    if iqr > 0.0:
        z = (values - med) / (iqr / _IQR_TO_SIGMA)
        return z, iqr, "iqr_div_1p349"

    # Both robust scales are 0. Mark genuine non-median points directly.
    # The tolerance is a floating-point *equality* guard (e.g. accumulated
    # error from repeated 0.1 additions), NOT a spike-detection threshold:
    # INV-008 forbids un-sourced fixed sigma/absolute thresholds. It scales
    # with the series' own dynamic range, so a 1e-15 rounding artifact is
    # treated as equal to the median while a real outlier is not.
    deviations = np.abs(values - med)
    dyn_range = float(np.max(deviations)) if deviations.size else 0.0
    tol = dyn_range * np.finfo(np.float64).eps * 64.0
    nonmedian = deviations > tol
    if np.any(nonmedian):
        z = np.where(nonmedian, np.inf, 0.0)
        return z, 0.0, "nonmedian_direct"

    return np.zeros_like(values, dtype=np.float64), 0.0, "constant"


# ---------------------------------------------------------------------------
# Metric 07 — Joint Limit Violation
# ---------------------------------------------------------------------------

class JointLimitMetric(MetricBase):
    """Hard/soft separated joint-limit check (D-14).

    Classification
    --------------
    EXCLUDE (hard defect, ``has_finding=True``):
        any frame exceeds a declared limit (``margin_ratio < 0``), OR
        ``>= consecutive_frames`` consecutive frames glued to a boundary
        with no round-trip departure, OR an inter-frame jump exceeding
        ``jump_multiplier`` x theoretical max increment.
        Hard reasons carry ``JOINT_LIMIT_HARD_*`` codes and a dedicated
        ``Joint limit HARD FAIL:`` message template.
    PASS with soft observation (``has_finding=False``, non-veto):
        near-boundary frames (0 <= ``margin_ratio`` < ``approach_threshold``)
        that show *sustained* or *repeated* obstruction. Emitted as an
        ``OBSERVATION`` evidence item with ``JOINT_LIMIT_SOFT_APPROACH``
        and a dedicated ``Joint limit SOFT OBSERVATION (non-veto):``
        message template. It never escalates the episode verdict.
    PASS (clean):
        no hard defect and no sustained/repeated near-boundary obstruction.

    Soft trigger rationale (design-sourced, not benchmark-tuned)
    -----------------------------------------------------------
    RDA design principle (FAQ Q7: pure observational signals default to
    pass and never veto; prefer missing a mild anomaly over false-positive
    noise; INV-007 / INV-008) requires that a momentary graze of the
    existing D-14 ``approach_threshold`` band must not be reported as an
    alarm. A soft observation is raised only when *one* of:

    * sustained dwell: longest contiguous approach run >=
      ``sustained_frames`` (derived from ``consecutive_frames * 4`` — a
      soft self-reported signal must dwell markedly longer than a hard
      boundary-stuck defect);
    * repeated obstruction: >= ``repeat_runs`` distinct approach runs
      (each separated by a return to the interior and each >=
      ``min_run_frames`` frames, so isolated single frames never count),
      with ``repeat_runs`` derived from ``consecutive_frames`` and
      ``min_run_frames = 2`` (minimal non-isolated run definition).

    Every threshold and derived value is configurable via ``__init__`` and
    echoed in ``MetricResult.details`` with its source (INV-005/008).

    Configurable parameters
    -----------------------
    approach_threshold : float = 0.02
        Fraction of full range considered "approaching" (existing D-14).
    consecutive_frames : int = 3
        Minimum consecutive frames at boundary for a hard stuck defect.
    jump_multiplier : float = 2.0
        Jump / theoretical-max-increment ratio above which -> EXCLUDE.
    sustained_frames : int | None = None
        Contiguous approach-run length triggering soft observation.
        Defaults to ``consecutive_frames * 4``.
    repeat_runs : int | None = None
        Number of distinct qualifying approach runs triggering soft
        observation. Defaults to ``consecutive_frames``.
    min_run_frames : int = 2
        Minimum length for an approach run to count as "repeated"
        (excludes isolated single frames).
    boundary_band_fraction : float = 0.05
        Fraction of ``approach_threshold`` defining the near-boundary
        "stuck" band, replacing the old hard-coded 0.001 ratio.
    """

    name = "joint_limit"
    description = "Hard/soft separated joint-limit check: hard EXCLUDE vs. non-veto OBSERVATION."

    SOFT_REASON_CODE = "JOINT_LIMIT_SOFT_APPROACH"
    HARD_VIOLATION_CODE = "JOINT_LIMIT_HARD_VIOLATION"
    HARD_STUCK_CODE = "JOINT_LIMIT_HARD_BOUNDARY_STUCK"
    HARD_JUMP_CODE = "JOINT_LIMIT_HARD_JUMP"

    def __init__(
        self,
        approach_threshold: float = 0.02,
        consecutive_frames: int = 3,
        jump_multiplier: float = 2.0,
        sustained_frames: int | None = None,
        repeat_runs: int | None = None,
        min_run_frames: int = 2,
        boundary_band_fraction: float = 0.05,
    ) -> None:
        self.approach_threshold = approach_threshold
        self.consecutive_frames = consecutive_frames
        self.jump_multiplier = jump_multiplier
        self.boundary_band_fraction = boundary_band_fraction
        self.sustained_frames = (
            int(consecutive_frames * 4) if sustained_frames is None else int(sustained_frames)
        )
        self.repeat_runs = (
            int(consecutive_frames) if repeat_runs is None else int(repeat_runs)
        )
        self.min_run_frames = int(min_run_frames)

    # ----- helpers --------------------------------------------------------

    @staticmethod
    def _max_consecutive_run(mask: np.ndarray) -> int:
        """Return length of the longest True-run in a boolean array."""
        runs = JointLimitMetric._contiguous_run_lengths(mask)
        return max(runs) if runs else 0

    @staticmethod
    def _contiguous_run_lengths(mask: np.ndarray) -> List[int]:
        """Return the length of every maximal contiguous True-run."""
        if mask.size == 0:
            return []
        changes = np.diff(mask.astype(np.int8))
        starts = np.where(changes == 1)[0] + 1
        ends = np.where(changes == -1)[0] + 1
        if mask[0]:
            starts = np.concatenate([[0], starts])
        if mask[-1]:
            ends = np.concatenate([ends, [len(mask)]])
        n = min(len(starts), len(ends))
        if n == 0:
            return [int(mask.size)] if bool(np.all(mask)) else []
        return [int(e - s) for s, e in zip(starts[:n], ends[:n])]

    # ----- normalization --------------------------------------------------

    @staticmethod
    def _normalize_joint_limits(limits):
        """Normalize joint_limits from various formats to {key: (low, high)}."""
        if limits is None:
            return None
        # Format 1: dict values
        if isinstance(limits, dict):
            result = {}
            for k, v in limits.items():
                if isinstance(v, dict) and "low" in v and "high" in v:
                    result[k] = (v["low"], v["high"])
                elif isinstance(v, (list, tuple)) and len(v) >= 2:
                    result[k] = (v[0], v[1])
                else:
                    continue
            return result if result else None
        # Format 2: list of (low, high) tuples
        if isinstance(limits, list):
            result = {}
            for i, item in enumerate(limits):
                if isinstance(item, (list, tuple)) and len(item) >= 2:
                    result[str(i)] = (item[0], item[1])
            return result if result else None
        return None

    # ----- main compute ---------------------------------------------------

    def compute(self, episode: EpisodeData) -> MetricResult:
        boundary_epsilon = self.approach_threshold * self.boundary_band_fraction
        details: Dict[str, Any] = {
            "violations": 0,
            "approaching": 0,
            "by_joint": {},
            "joints_checked": 0,
            "approach_threshold_used": self.approach_threshold,
            "approach_threshold_source": "init_or_default_D14",
            "consecutive_frames_used": self.consecutive_frames,
            "consecutive_frames_source": "init_or_default_D14",
            "jump_multiplier_used": self.jump_multiplier,
            "jump_multiplier_source": "init_or_default_D14",
            "sustained_frames_used": self.sustained_frames,
            "sustained_frames_source": (
                "init_arg" if self.sustained_frames != self.consecutive_frames * 4
                else "derived_from_consecutive_frames*4"
            ),
            "repeat_runs_used": self.repeat_runs,
            "repeat_runs_source": (
                "init_arg" if self.repeat_runs != self.consecutive_frames
                else "derived_from_consecutive_frames"
            ),
            "min_run_frames_used": self.min_run_frames,
            "min_run_frames_source": "init_or_default_non_isolated_run",
            "boundary_band_fraction_used": self.boundary_band_fraction,
            "boundary_band_fraction_source": "init_or_default_fraction_of_approach_threshold",
            "boundary_epsilon_ratio_used": round(boundary_epsilon, 8),
            "boundary_epsilon_ratio_source": "approach_threshold*boundary_band_fraction",
            "soft_trigger_criterion": (
                "sustained_or_repeated_approach_runs"
                "(max_run>=sustained_frames OR qualifying_runs>=repeat_runs)"
            ),
            "soft_reason_code": self.SOFT_REASON_CODE,
            "hard_reason_codes": [
                self.HARD_VIOLATION_CODE,
                self.HARD_STUCK_CODE,
                self.HARD_JUMP_CODE,
            ],
            "soft_observations": [],
            "min_margin_ratio": 1.0,
            "max_jump_ratio": 0.0,
        }

        raw_limits = episode.meta.get("joint_limits")
        limits = self._normalize_joint_limits(raw_limits)
        if limits is None:
            return MetricResult.make_na(
                name=self.name,
                reason="joint_limits_not_provided",
                message="Joint limits not provided; skipping check.",
                details=details,
            )

        state_arr = _resolve_state_array(episode)
        if state_arr is None:
            return MetricResult.make_na(
                name=self.name,
                reason="observation_state_missing",
                message="observation.state (or state.*) not available; skipping check.",
                details=details,
            )

        n_frames, n_joints_state = state_arr.shape
        n_joints_limits = len(limits)
        n_checked = min(n_joints_state, n_joints_limits)
        details["joints_checked"] = n_checked

        if n_checked == 0:
            return MetricResult.make_na(
                name=self.name,
                reason="no_matching_joint_dimensions",
                message="No matching joint dimensions; skipping check.",
                details=details,
            )

        # Velocity limits for jump detection (optional metadata)
        velocity_limits = episode.meta.get("velocity_limits")

        total_violations = 0
        total_approaching = 0
        by_joint: Dict[str, Any] = {}
        global_min_margin = 1.0
        global_max_jump_ratio = 0.0
        global_max_approach_run = 0
        global_qualifying_approach_runs = 0

        # Build lookup: try "observation.state.{j}" or fallback to str(j)
        _limit_keys = list(limits.keys())
        _use_dotted = all('.' in k for k in _limit_keys)

        for j in range(n_checked):
            if _use_dotted:
                # Try common prefixes for this joint index
                _found = False
                for prefix in ("observation.state", "state"):
                    _k = f"{prefix}.{j}"
                    if _k in limits:
                        low, high = limits[_k]
                        _found = True
                        break
                if not _found:
                    # Fallback: try plain index or first available by position
                    if str(j) in limits:
                        low, high = limits[str(j)]
                    elif j < len(_limit_keys):
                        low, high = limits[_limit_keys[j]]
                    else:
                        continue
            else:
                if str(j) in limits:
                    low, high = limits[str(j)]
                elif j < len(_limit_keys):
                    low, high = limits[_limit_keys[j]]
                else:
                    continue
            joint_range = high - low
            if joint_range <= 0:
                continue

            col = state_arr[:, j].astype(np.float64)

            # margin_ratio: distance to nearest boundary as fraction of range
            #   > 0 means inside, < 0 means outside, 0 means exactly at boundary
            margin_low = (col - low) / joint_range
            margin_high = (high - col) / joint_range
            margin_ratio = np.minimum(margin_low, margin_high)

            frame_min_margin = float(np.min(margin_ratio))
            if frame_min_margin < global_min_margin:
                global_min_margin = frame_min_margin

            # --- hard violation: any frame beyond limit ---
            violation_mask = margin_ratio < 0.0
            violation_count = int(violation_mask.sum())

            # --- approach band: in-limit but within configured fraction ---
            approaching_mask = (margin_ratio >= 0.0) & (margin_ratio < self.approach_threshold)
            approaching_count = int(approaching_mask.sum())
            approach_runs = self._contiguous_run_lengths(approaching_mask)
            max_approach_run = max(approach_runs) if approach_runs else 0
            qualifying_runs = sum(1 for r in approach_runs if r >= self.min_run_frames)

            # --- hard stuck: consecutive frames glued to boundary (no departure) ---
            at_boundary = (margin_ratio >= 0.0) & (margin_ratio < boundary_epsilon)
            boundary_runs = self._contiguous_run_lengths(at_boundary)
            max_consec = max(boundary_runs) if boundary_runs else 0

            # --- inter-frame jump detection ---
            max_jump_ratio_j = 0.0
            if n_frames > 1:
                diffs = np.abs(np.diff(col))
                max_jump = float(np.max(diffs))
                # Theoretical max increment from velocity_limits or fallback
                if velocity_limits is not None and j < len(velocity_limits):
                    v_limit = float(velocity_limits[j])
                    fps = float(episode.meta.get("fps", 10.0))
                    dt = 1.0 / fps if fps > 0 else 0.1
                    max_theoretical_jump = v_limit * dt
                    jump_scale_source = "velocity_limits_measured"
                else:
                    # Fallback: assume max velocity = joint_range per second
                    fps = float(episode.meta.get("fps", 10.0))
                    dt = 1.0 / fps if fps > 0 else 0.1
                    max_theoretical_jump = joint_range * dt
                    jump_scale_source = "assumed_joint_range_per_second"
                if "jump_scale_source" not in details:
                    details["jump_scale_source"] = jump_scale_source
                if max_theoretical_jump > 0:
                    max_jump_ratio_j = max_jump / max_theoretical_jump
                if max_jump_ratio_j > global_max_jump_ratio:
                    global_max_jump_ratio = max_jump_ratio_j

            # Per-joint record (only if noteworthy)
            if (violation_count > 0 or approaching_count > 0
                    or max_consec >= self.consecutive_frames
                    or max_approach_run >= self.sustained_frames
                    or qualifying_runs >= self.repeat_runs):
                by_joint[f"joint_{j}"] = {
                    "violations": violation_count,
                    "approaching": approaching_count,
                    "approach_runs": approach_runs,
                    "max_approach_run": max_approach_run,
                    "qualifying_approach_runs": qualifying_runs,
                    "max_consecutive_at_boundary": max_consec,
                    "boundary_round_trips": len(boundary_runs),
                    "max_jump_ratio": round(max_jump_ratio_j, 4),
                    "min_margin": round(frame_min_margin, 6),
                }

            total_violations += violation_count
            total_approaching += approaching_count
            global_max_approach_run = max(global_max_approach_run, max_approach_run)
            global_qualifying_approach_runs = max(
                global_qualifying_approach_runs, qualifying_runs
            )

        details["violations"] = total_violations
        details["approaching"] = total_approaching
        details["by_joint"] = by_joint
        details["min_margin_ratio"] = round(global_min_margin, 6)
        details["max_jump_ratio"] = round(global_max_jump_ratio, 4)
        details["max_approach_run"] = global_max_approach_run
        details["qualifying_approach_runs"] = global_qualifying_approach_runs
        details.setdefault("jump_scale_source", "not_evaluated_single_frame")

        measurement = {
            "score_compat": 1.0 if total_violations == 0 else 0.0,
            "violations": total_violations,
            "approaching": total_approaching,
            "joints_checked": n_checked,
            "min_margin_ratio": round(global_min_margin, 6),
            "max_jump_ratio": round(global_max_jump_ratio, 4),
            "max_approach_run": global_max_approach_run,
            "qualifying_approach_runs": global_qualifying_approach_runs,
        }

        # === HARD EXCLUDE: violations / boundary-stuck / excessive jump ===
        hard_codes: List[str] = []
        hard_parts: List[str] = []
        if total_violations > 0:
            hard_codes.append(self.HARD_VIOLATION_CODE)
            hard_parts.append(f"{total_violations} frame(s) exceeding joint limits")
        has_consecutive = any(
            v.get("max_consecutive_at_boundary", 0) >= self.consecutive_frames
            for v in by_joint.values()
        )
        if has_consecutive:
            hard_codes.append(self.HARD_STUCK_CODE)
            hard_parts.append(
                f"{self.consecutive_frames}+ consecutive frames glued to "
                f"boundary with no departure"
            )
        if global_max_jump_ratio > self.jump_multiplier:
            hard_codes.append(self.HARD_JUMP_CODE)
            hard_parts.append(
                f"max inter-frame jump {global_max_jump_ratio:.1f}x "
                f"theoretical max (jump_multiplier={self.jump_multiplier})"
            )
        if hard_codes:
            hard_reason_code = ";".join(hard_codes)
            hard_msg = (
                "Joint limit HARD FAIL: " + "; ".join(hard_parts) + "."
            )
            measurement["score_compat"] = 0.0
            details["hard_reason_code"] = hard_reason_code
            result = MetricResult.make_exclude(
                name=self.name,
                reason=hard_msg,
                message=hard_msg,
                details=details,
            )
            result.assessment["reason_code"] = hard_reason_code
            result.assessment["evidence_level"] = "HARD_FAIL"
            return result

        details["hard_reason_code"] = None

        # === SOFT OBSERVATION (non-veto): sustained or repeated approach ===
        sustained_hit = global_max_approach_run >= self.sustained_frames
        repeated_hit = global_qualifying_approach_runs >= self.repeat_runs
        if sustained_hit or repeated_hit:
            hit_criteria = []
            if sustained_hit:
                hit_criteria.append(
                    f"sustained approach run {global_max_approach_run} >= "
                    f"{self.sustained_frames} frames"
                )
            if repeated_hit:
                hit_criteria.append(
                    f"{global_qualifying_approach_runs} >= {self.repeat_runs} "
                    f"qualifying approach runs (>= {self.min_run_frames} frames each)"
                )
            soft_msg = (
                "Joint limit SOFT OBSERVATION (non-veto): "
                + "; ".join(hit_criteria)
                + " within "
                + f"{self.approach_threshold * 100:.1f}% of limit boundary; "
                "no hard violation detected."
            )
            observation = {
                "code": self.SOFT_REASON_CODE,
                "evidence_level": "OBSERVATION",
                "severity": "observation",
                "message": soft_msg,
                "criterion": details["soft_trigger_criterion"],
                "actual": {
                    "max_approach_run": global_max_approach_run,
                    "qualifying_approach_runs": global_qualifying_approach_runs,
                    "sustained_frames_used": self.sustained_frames,
                    "repeat_runs_used": self.repeat_runs,
                    "min_run_frames_used": self.min_run_frames,
                    "approach_threshold_used": self.approach_threshold,
                },
            }
            details["soft_observations"] = [observation]
            measurement["soft_approach"] = 1
            result = MetricResult.make_pass(
                name=self.name,
                measurement=measurement,
                message=soft_msg,
                details=details,
            )
            result.assessment["soft_observation_code"] = self.SOFT_REASON_CODE
            return result

        # === PASS: clean ===
        msg = (
            f"No joint-limit violations or sustained/repeated boundary "
            f"approaches across {n_checked} joint(s)."
        )
        measurement["soft_approach"] = 0
        return MetricResult.make_pass(
            name=self.name,
            measurement=measurement,
            message=msg,
            details=details,
        )


# ---------------------------------------------------------------------------
# Metric 09 — Action Discontinuity / Jerk (Hero Metric #2)
# ---------------------------------------------------------------------------

class ActionDiscontinuityMetric(MetricBase):
    """Detect abrupt jumps in action trajectories.
    
    P1 CHANGE: Pure observational metric — always passes.
    Reports spike_count, rates, per-joint breakdown as measurement.
    """

    name = "action_discontinuity"
    description = "Detect abrupt jumps / discontinuities in action trajectories using MAD-based outlier detection."

    # MAD z-score threshold for spike detection (per-timestep).
    # NOT the same as spike_count classification threshold.
    # Calibrated: Youden optimal spike_count=15.5 on ArmnetBench (ROC-AUC=0.86).
    # See docs/provenance/action_discontinuity/algorithm.md for details.
    spike_threshold: float = 5.0

    def __init__(self, spike_threshold: float = 5.0, top_k_joints: int = 0) -> None:
        self.spike_threshold = float(spike_threshold)
        self.top_k_joints = int(top_k_joints)

    def _mad_zscore(self, values: np.ndarray) -> np.ndarray:
        """Backward-compatible entry point; scale policy lives in ``_robust_zscore``."""
        z, _, _ = _robust_zscore(values)
        return z

    def _detect_spikes(
        self,
        series: np.ndarray,
        scale_info: Optional[Dict[str, Any]] = None,
    ) -> Tuple[int, float, np.ndarray]:
        if series.size == 0:
            if scale_info is not None:
                scale_info.update({"scale": 0.0, "source": "empty"})
            return 0, 0.0, np.array([], dtype=np.int64)
        z, scale, source = _robust_zscore(series)
        if scale_info is not None:
            scale_info.update({"scale": float(scale), "source": source})
        spike_mask = np.abs(z) > self.spike_threshold
        indices = np.where(spike_mask)[0]
        return int(indices.size), float(np.max(series)), indices

    def compute(self, episode: EpisodeData) -> MetricResult:
        action = _primary_action_array(episode)
        details: Dict[str, Any] = {
            "action_shape": None,
            "spike_count": 0,
            "max_delta": 0.0,
            "max_second_delta": 0.0,
            "spike_indices": [],
            "spike_scale": 0.0,
            "spike_scale_source": "not_computed",
            "delta_stats": {},
            "delta2_stats": {},
            "by_joint": {},
        }

        if action is None or action.size == 0:
            return MetricResult.make_na(
                name=self.name,
                reason="action_array_missing",
                message="No action array available; skipping.",
                details=details,
            )

        if action.ndim == 1:
            action = action.reshape(-1, 1)
        action = action.astype(np.float64)

        # Guard against NaN/Inf
        if not np.all(np.isfinite(action)):
            nan_count = int(~np.isfinite(action).any(axis=1).sum())
            return MetricResult.make_exclude(
                name=self.name,
                reason=f"non_finite_values_in_action ({nan_count} frames contain NaN/Inf)",
                message=f"Action data contains {nan_count} frames with NaN/Inf values; data is corrupted.",
                details={"nan_frames": nan_count, "total_frames": action.shape[0]},
            )

        T, D = action.shape
        details["action_shape"] = [T, D]

        if T < 3:
            return MetricResult.make_na(
                name=self.name,
                reason="too_few_frames",
                message="Fewer than 3 frames — cannot detect discontinuities.",
                details=details,
            )

        # First difference
        delta = np.diff(action, axis=0)
        delta_norm = np.linalg.norm(delta, axis=1)

        # Second difference
        delta2 = np.diff(delta, axis=0)
        delta2_norm = np.linalg.norm(delta2, axis=1)

        # Spike detection on second diff (jerk proxy)
        spike_scale_info: Dict[str, Any] = {}
        spike_count, max_delta2, spike_idx = self._detect_spikes(
            delta2_norm, scale_info=spike_scale_info
        )
        details["spike_count"] = spike_count
        details["spike_scale"] = float(spike_scale_info.get("scale", 0.0))
        details["spike_scale_source"] = spike_scale_info.get("source", "unknown")
        details["max_delta"] = float(np.max(delta_norm)) if delta_norm.size else 0.0
        details["max_second_delta"] = float(max_delta2)
        details["spike_indices"] = spike_idx.tolist()

        # Statistics
        delta_stats = _percentiles(delta_norm, (50.0, 95.0, 99.0))
        delta_stats["max"] = float(np.max(delta_norm)) if delta_norm.size else 0.0
        delta_stats["mean"] = float(np.mean(delta_norm)) if delta_norm.size else 0.0
        details["delta_stats"] = delta_stats

        delta2_stats = _percentiles(delta2_norm, (50.0, 95.0, 99.0))
        delta2_stats["max"] = float(max_delta2)
        delta2_stats["mean"] = float(np.mean(delta2_norm)) if delta2_norm.size else 0.0
        details["delta2_stats"] = delta2_stats

        # Per-joint breakdown
        by_joint: Dict[str, Dict[str, Any]] = {}
        for j in range(D):
            j_delta2 = delta2[:, j] if D > 1 else delta2.ravel()
            j_spikes, j_max, _ = self._detect_spikes(np.abs(j_delta2))
            if j_spikes > 0:
                by_joint[f"joint_{j}"] = {"spike_count": j_spikes, "max_second_delta": j_max}
        details["by_joint"] = by_joint

        # T-13: Build top-level by_joint for measurement (sorted, optionally truncated)
        sorted_by_joint = dict(
            sorted(by_joint.items(), key=lambda x: x[1].get("spike_count", 0), reverse=True)
        )
        if self.top_k_joints > 0:
            sorted_by_joint = dict(list(sorted_by_joint.items())[:self.top_k_joints])

        # --- OBSERVATIONAL: always pass, report as measurement ---
        n_steps = max(delta2_norm.size, 1)
        spike_ratio = spike_count / n_steps
        affected_joints = len(by_joint)

        msg = (
            f"Action discontinuity: {spike_count} spike(s) "
            f"({spike_ratio:.2%} of steps, {affected_joints} joint(s) affected); "
            f"median Δa = {delta_stats['median']:.4f}, "
            f"median Δ²a = {delta2_stats['median']:.4f}."
        )

        return MetricResult.make_pass(
            name=self.name,
            measurement={
                "score_compat": 1.0,
                "spike_count": spike_count,
                "spike_rate": spike_ratio,
                "p95_delta": delta_stats.get("p95", 0.0),
                "p99_delta": delta_stats.get("p99", 0.0),
                "max_delta": details["max_delta"],
                "max_second_delta": float(max_delta2),
                "affected_joints": affected_joints,
                "total_joints": D,
                "by_joint": sorted_by_joint,
            },
            message=msg,
            details=details,
            baseline={
                "method": "MAD_zscore",
                "scope": "episode",
                "threshold": self.spike_threshold,
                "reference_population": int(delta2_norm.size),
            },
        )


# ---------------------------------------------------------------------------
# Metric 10 — Idle / Effective-motion Ratio
# ---------------------------------------------------------------------------

IDLE_FALLBACK_RATIO: float = 0.10
"""Fallback idle threshold as a fraction of the episode's median step motion.

Used only when no bimodal gap is found (v0.12.3). See
``docs/provenance/idle_ratio/algorithm.md``.
"""


def _find_bimodal_gap(motion: np.ndarray,
                      num_bins: int = 30,
                      min_low_cluster_fraction: float = 0.1,
                      abs_threshold_floor: float = 1e-6) -> Optional[float]:
    """Return the bimodal-gap threshold, or None when no gap is detected.

    A gap is a sparse histogram bin (``< 1 %`` of frames) that falls after
    a non-trivial low cluster (``>= min_low_cluster_fraction``) and before
    motion picks back up — i.e. evidence of a *static mode* separated from
    a moving mode.
    """
    if motion.size < 10:
        return None
    # Guard against NaN/Inf — filter to finite values only
    finite_mask = np.isfinite(motion)
    finite_motion = motion[finite_mask]
    if finite_motion.size < 10:
        return None
    max_motion = float(np.max(finite_motion))
    if max_motion <= abs_threshold_floor:
        return None
    hist, bin_edges = np.histogram(finite_motion, bins=num_bins, range=(0.0, max_motion))
    # FIX-20261126-02 (AC-1): the histogram counts ``finite_motion``, so the
    # denominator must be that same finite population. Using the raw
    # ``motion.size`` (which still includes NaN/Inf) systematically deflated
    # frac/low_frac and skewed bimodal-valley detection.
    total = finite_motion.size
    low_cluster_count = 0
    threshold_candidate: Optional[float] = None
    in_valley = False
    valley_min = float("inf")

    for i in range(len(hist)):
        frac = hist[i] / total
        low_cluster_count += hist[i]
        low_frac = low_cluster_count / total
        if low_frac >= min_low_cluster_fraction and frac < 0.01:
            in_valley = True
            if hist[i] < valley_min:
                valley_min = hist[i]
                threshold_candidate = float(bin_edges[i + 1])
        elif in_valley and frac > 0.02:
            if threshold_candidate is not None and threshold_candidate > 0:
                return threshold_candidate
            in_valley = False
            valley_min = float("inf")
    return None


def has_non_finite_motion(motion: np.ndarray) -> bool:
    """Single shared predicate for the motion-layer non-finite defence.

    FIX-20261126-02 (AC-2): both the audit path
    (:meth:`IdleRatioMetric.compute`) and the recommendation path
    (:func:`rda.recommend.temporal_metrics.compute_idle_mask`) use this exact
    predicate so they can never diverge. The delta-level finite checks in each
    caller are intentionally left untouched.

    This check exists because ``motion = np.linalg.norm(delta, axis=1)`` can
    overflow to ``inf`` even when every ``delta`` sample is finite (e.g.
    ``delta`` components near ``1.5e308``). Such non-finite motion would
    corrupt the threshold and, since ``inf < threshold`` is always ``False``,
    be counted as active — inflating the effective-motion ratio (EMR).
    """
    return not bool(np.all(np.isfinite(motion)))


def select_idle_threshold(motion: np.ndarray,
                          fallback_ratio: float = IDLE_FALLBACK_RATIO,
                          abs_threshold_floor: float = 1e-6,
                          num_bins: int = 30,
                          min_low_cluster_fraction: float = 0.1
                          ) -> Tuple[float, str]:
    """Pick the per-episode idle threshold.

    Two-tier selection (v0.12.3):

    1. **bimodal_gap** — the trajectory has a real static mode; cut at the
       valley that separates it from the moving mode. Unchanged behaviour.
    2. **median_ratio** — *no* static mode was found, so there is nothing
       to separate. Cut at ``fallback_ratio × median step motion``: a frame
       counts as idle only if it moves slower than a tenth of the episode's
       typical step. Falls through to **floor** when that lands below
       ``abs_threshold_floor`` (e.g. a perfectly frozen episode, where the
       median is 0 and every step is idle).

    The previous fallback used ``3 × MAD``. MAD is a *spread* statistic
    (≈0.54σ for a smooth unimodal distribution), so ``3 × MAD`` sits near
    1.6σ — above the median — and by construction labels the bulk of a
    continuously moving trajectory as "idle". Measured consequence before
    the fix: 71.2 % median idle on ``lerobot/aloha_sim_transfer_cube_human``
    and 70.7 % on ``lerobot/droid_100``, i.e. healthy continuous motion
    reported as a stuck arm.

    Returns:
        ``(threshold, method)`` where method is ``bimodal_gap``,
        ``median_ratio`` or ``floor``.
    """
    # FIX-20261126-02 (AC-2): motion-layer defence, centralised at this single
    # shared entry so audit (IdleRatioMetric) and recommendation
    # (compute_idle_mask) can never diverge. The delta-level finite checks in
    # both callers are intentionally left untouched (AC-2(b)). Here we only
    # guarantee that non-finite *motion* (e.g. inf from np.linalg.norm overflow
    # on large-but-finite deltas) never enters threshold selection: filter to
    # finite samples before any statistic is computed. All-finite inputs take
    # the identical code path as before, so this is a no-op for them.
    finite_mask = np.isfinite(motion)
    if not np.all(finite_mask):
        motion = motion[finite_mask]
        if motion.size == 0:
            return float(abs_threshold_floor), "floor"

    gap = _find_bimodal_gap(motion, num_bins=num_bins,
                            min_low_cluster_fraction=min_low_cluster_fraction,
                            abs_threshold_floor=abs_threshold_floor)
    if gap is not None:
        return float(gap), "bimodal_gap"

    median = float(np.median(motion)) if motion.size else 0.0
    threshold = fallback_ratio * median
    if threshold < abs_threshold_floor:
        return float(abs_threshold_floor), "floor"
    return float(threshold), "median_ratio"


class IdleRatioMetric(MetricBase):
    """Measure the proportion of idle / near-static frames.
    
    P1 CHANGE: Pure observational metric.
    Reports effective_motion_ratio = 1 - idle_ratio prominently.
    """

    name = "idle_ratio"
    description = "Measure the ratio of idle / near-static frames with robust data-driven threshold."

    # v0.9.17: Frozen episode detection uses FROZEN_EPISODE_EMR_THRESHOLD=0.02
    # in rda/audit/rules.py (check_frozen_episode). These parameters control
    # the per-episode idle segmentation, not the frozen verdict.
    # See docs/provenance/idle_ratio/algorithm.md for calibration data.
    abs_threshold_floor: float = 1e-6
    num_bins: int = 30
    min_low_cluster_fraction: float = 0.1
    idle_fallback_ratio: float = IDLE_FALLBACK_RATIO

    def __init__(self, mad_multiplier: Optional[float] = None,
                 abs_threshold_floor: float = 1e-6,
                 num_bins: int = 30,
                 min_low_cluster_fraction: float = 0.1,
                 idle_fallback_ratio: float = IDLE_FALLBACK_RATIO) -> None:
        if mad_multiplier is not None:
            warnings.warn(
                "mad_multiplier no longer affects the idle threshold since v0.12.3; "
                "the fallback is now idle_fallback_ratio (fraction of median step "
                "motion). Pass idle_fallback_ratio instead.",
                DeprecationWarning,
                stacklevel=2,
            )
        self.abs_threshold_floor = float(abs_threshold_floor)
        self.num_bins = int(num_bins)
        self.min_low_cluster_fraction = float(min_low_cluster_fraction)
        self.idle_fallback_ratio = float(idle_fallback_ratio)

    def _find_bimodal_threshold(self, motion: np.ndarray) -> Optional[float]:
        """Backward-compatible wrapper around the shared gap detector."""
        return _find_bimodal_gap(motion, num_bins=self.num_bins,
                                 min_low_cluster_fraction=self.min_low_cluster_fraction,
                                 abs_threshold_floor=self.abs_threshold_floor)

    def _compute_state_idle(
        self, episode: EpisodeData
    ) -> Tuple[Optional[float], Optional[float], Optional[str]]:
        """State-side idle ratio, computed with the same threshold machinery.

        FEAT-20261206-01 (D-2): pure observational companion to the
        action-based idle ratio. Uses ``_resolve_state_array`` +
        ``select_idle_threshold`` with the exact same parameters as the
        action path (abs_threshold_floor / num_bins /
        min_low_cluster_fraction / idle_fallback_ratio), so the two sides
        can be compared without tuning drift.

        Data problems never EXCLUDE from here: idle_ratio is a pure
        observation and corrupted state data is the L1 ``invalid_values``
        gate's responsibility. Problems only yield ``None`` plus a reason.

        Returns:
            ``(state_idle_ratio, state_effective_motion_ratio, reason)``
            where the ratios are ``None`` (JSON null) and ``reason`` is one
            of ``state_array_missing`` / ``non_finite_state`` /
            ``too_few_state_frames``; on success both ratios are floats and
            ``reason`` is ``None``.
        """
        state = _resolve_state_array(episode)
        if state is None:
            return None, None, "state_array_missing"

        state = np.asarray(state, dtype=np.float64)
        if state.ndim == 1:
            state = state.reshape(-1, 1)

        if state.shape[0] < 2:
            return None, None, "too_few_state_frames"

        if not np.all(np.isfinite(state)):
            return None, None, "non_finite_state"

        motion = np.linalg.norm(np.diff(state, axis=0), axis=1)
        # Norm overflow on huge-but-finite deltas gets the same treatment:
        # None + reason, never an EXCLUDE from the observational path.
        if has_non_finite_motion(motion):
            return None, None, "non_finite_state"

        threshold, _method = select_idle_threshold(
            motion,
            fallback_ratio=self.idle_fallback_ratio,
            abs_threshold_floor=self.abs_threshold_floor,
            num_bins=self.num_bins,
            min_low_cluster_fraction=self.min_low_cluster_fraction,
        )
        idle_ratio = float(np.count_nonzero(motion < threshold) / motion.size)
        return idle_ratio, 1.0 - idle_ratio, None

    def compute(self, episode: EpisodeData) -> MetricResult:
        action = _primary_action_array(episode)
        details: Dict[str, Any] = {
            "idle_ratio": 0.0,
            "idle_steps": 0,
            "total_steps": 0,
            "threshold": 0.0,
            "motion_stats": {},
        }

        if action is None or action.size == 0:
            return MetricResult.make_na(
                name=self.name,
                reason="action_array_missing",
                message="No action array available; skipping.",
                details=details,
            )

        if action.ndim == 1:
            action = action.reshape(-1, 1)
        action = action.astype(np.float64)

        T = action.shape[0]
        details["total_steps"] = max(T - 1, 0)

        if T < 2:
            return MetricResult.make_na(
                name=self.name,
                reason="too_few_frames",
                message="Fewer than 2 frames — cannot compute idle ratio.",
                details=details,
            )

        delta = np.diff(action, axis=0)

        # Guard against NaN/Inf in action data
        if not np.all(np.isfinite(delta)):
            nan_count = int(~np.isfinite(delta).any(axis=1).sum()) if delta.ndim == 2 else int(~np.isfinite(delta).sum())
            return MetricResult.make_exclude(
                name=self.name,
                reason=f"non_finite_values_in_action ({nan_count} frames contain NaN/Inf)",
                message=f"Action data contains {nan_count} frames with NaN/Inf values; data is corrupted.",
                details={"nan_frames": nan_count, "total_frames": T},
            )

        motion = np.linalg.norm(delta, axis=1)

        # FIX-20261126-02 (AC-2): motion-layer defence. delta-level finite
        # values can still overflow to inf under np.linalg.norm. Reject here
        # so no inflated EMR is ever produced; the delta-level EXCLUDE above
        # is preserved unchanged (AC-2(b)).
        if has_non_finite_motion(motion):
            bad = int(np.count_nonzero(~np.isfinite(motion)))
            return MetricResult.make_exclude(
                name=self.name,
                reason=f"motion_overflow_non_finite ({bad} frames non-finite after norm)",
                message=(
                    f"Motion L2 norm overflowed to non-finite values in {bad} frames; "
                    "idle ratio cannot be computed reliably."
                ),
                details={"non_finite_motion_frames": bad, "total_frames": T},
            )

        # Threshold selection (v0.12.3): shared with rda.recommend.temporal_metrics
        # so the audit and the recommendation engine can never diverge again.
        threshold, method = select_idle_threshold(
            motion,
            fallback_ratio=self.idle_fallback_ratio,
            abs_threshold_floor=self.abs_threshold_floor,
            num_bins=self.num_bins,
            min_low_cluster_fraction=self.min_low_cluster_fraction,
        )
        mad = _mad(motion)  # diagnostic only; no longer drives the threshold

        details["threshold"] = float(threshold)
        details["threshold_method"] = method

        idle_mask = motion < threshold
        idle_steps = int(idle_mask.sum())
        idle_ratio = idle_steps / motion.size
        effective_motion_ratio = 1.0 - idle_ratio
        details["idle_steps"] = idle_steps
        details["idle_ratio"] = float(idle_ratio)
        details["effective_motion_ratio"] = float(effective_motion_ratio)
        details["active_frames"] = int(motion.size - idle_steps)

        stats = _percentiles(motion, (50.0, 95.0, 99.0))
        stats["max"] = float(np.max(motion)) if motion.size else 0.0
        stats["mean"] = float(np.mean(motion)) if motion.size else 0.0
        stats["mad"] = float(mad)
        details["motion_stats"] = stats

        # FEAT-20261206-01 (D-2): state-side idle is a pure observation.
        # The EMR that feeds frozen detection stays action-sourced (D-1/D-3):
        # FROZEN_EPISODE_EMR_THRESHOLD=0.02 is calibrated on action EMR only.
        state_idle_ratio, state_emr_ratio, state_reason = self._compute_state_idle(episode)

        # --- OBSERVATIONAL: always pass ---
        total_steps = motion.size
        active_frames = total_steps - idle_steps
        msg = (
            f"Effective motion: {effective_motion_ratio:.1%} "
            f"(active {active_frames} frames / total {total_steps} frames); "
            f"idle ratio = {idle_ratio:.2%}, threshold = {threshold:.6f}."
        )

        measurement: Dict[str, Any] = {
            "score_compat": 1.0,
            # D-1: the EMR source is labeled explicitly so downstream
            # judgment (check_frozen_episode) can pick the per-source
            # threshold. EMR semantics unchanged: still action-derived.
            "motion_source": "action",
            "idle_ratio": float(idle_ratio),
            # D-1: explicit alias of idle_ratio (the action-sourced ratio).
            "action_idle_ratio": float(idle_ratio),
            "effective_motion_ratio": float(effective_motion_ratio),
            # D-2: None (JSON null) when state is missing / non-finite /
            # too short — never 0.
            "state_idle_ratio": state_idle_ratio,
            "state_effective_motion_ratio": state_emr_ratio,
            "idle_steps": idle_steps,
            "total_steps": total_steps,
            "active_frames": active_frames,
        }
        # D-2: details mirror the state fields; on failure record the reason.
        details["state_idle_ratio"] = state_idle_ratio
        details["state_effective_motion_ratio"] = state_emr_ratio
        if state_reason is not None:
            details["state_idle_reason"] = state_reason

        return MetricResult.make_pass(
            name=self.name,
            measurement=measurement,
            message=msg,
            details=details,
            baseline={
                "method": method,
                "scope": "episode",
                "threshold": float(threshold),
                "reference_population": int(motion.size),
            },
        )


# ---------------------------------------------------------------------------
# Metric 08 — Velocity / Acceleration Anomaly
# ---------------------------------------------------------------------------

class VelocityMetric(MetricBase):
    """Analyze velocity profiles and detect extreme spikes.
    
    P1 CHANGE: Pure observational metric — always passes.
    Reports all stats as measurement, no pass/fail judgment.
    """

    name = "velocity_acceleration"
    description = "Compute velocity / acceleration statistics and detect extreme spikes."

    def compute(self, episode: EpisodeData) -> MetricResult:
        state = _resolve_state_array(episode)
        details: Dict[str, Any] = {
            "velocity_stats": {},
            "acceleration_stats": {},
            "extreme_spike_count": 0,
            "acceleration_scale": 0.0,
            "acceleration_scale_source": "not_computed",
        }

        if state is None or not isinstance(state, np.ndarray) or state.ndim < 2:
            return MetricResult.make_na(
                name=self.name,
                reason="observation_state_missing",
                message="observation.state (or state.*) not available; skipping.",
                details=details,
            )

        state = state.astype(np.float64)

        # Guard against NaN/Inf
        if not np.all(np.isfinite(state)):
            nan_count = int(~np.isfinite(state).any(axis=1).sum())
            return MetricResult.make_exclude(
                name=self.name,
                reason=f"non_finite_values_in_state ({nan_count} frames contain NaN/Inf)",
                message=f"observation.state contains {nan_count} frames with NaN/Inf values; data is corrupted.",
                details={"nan_frames": nan_count, "total_frames": state.shape[0]},
            )

        T = state.shape[0]

        if T < 3:
            return MetricResult.make_na(
                name=self.name,
                reason="too_few_frames",
                message="Fewer than 3 frames; skipping.",
                details=details,
            )

        # Time steps must come from the same source as velocity: the frame
        # timestamps. Missing/mismatched timestamps or non-positive /
        # non-finite intervals are not measurable conditions -- return N/A
        # with an explicit reason rather than degenerating to a pure
        # difference (old else-branch) or smoothing zeros into a fake tiny dt
        # (old dt==0 -> 1e-9). See INV-003 / "N/A != PASS".
        ts = episode.timestamps
        if ts is None or ts.size != T:
            return MetricResult.make_na(
                name=self.name,
                reason="timestamps_unavailable",
                message=(
                    "Per-frame timestamps missing or length mismatch "
                    f"(timestamps.size != num_frames={T}); cannot derive time steps."
                ),
                details=details,
            )

        dt = np.diff(ts.astype(np.float64))
        # `dt <= 0` alone evaluates False for NaN, so guard non-finite values
        # explicitly; otherwise NaN/Inf timestamps would leak a NaN velocity
        # and acceleration into a PASS result.
        if np.any(~np.isfinite(dt) | (dt <= 0)):
            return MetricResult.make_na(
                name=self.name,
                reason="non_positive_time_step",
                message=(
                    "Timestamps contain non-finite (NaN/Inf) or non-positive "
                    "intervals; cannot normalize velocity/acceleration by dt."
                ),
                details=details,
            )
        vel = np.diff(state, axis=0) / dt[:, None]

        vel_norm = np.linalg.norm(vel, axis=1)
        vel_stats = _percentiles(vel_norm, (50.0, 95.0, 99.0))
        vel_stats["max"] = float(np.max(vel_norm)) if vel_norm.size else 0.0
        vel_stats["mean"] = float(np.mean(vel_norm)) if vel_norm.size else 0.0
        details["velocity_stats"] = vel_stats

        extreme_spike_count = 0
        if vel_norm.size >= 2:
            # Acceleration must be divided by the SAME time step used for
            # velocity. vel[i] = (state[i+1]-state[i]) / dt[i], so
            # acc[i] = (vel[i+1]-vel[i]) / dt[i+1] -> dt[1:, None].
            acc = np.diff(vel, axis=0) / dt[1:, None]
            acc_norm = np.linalg.norm(acc, axis=1)
            acc_stats = _percentiles(acc_norm, (50.0, 95.0, 99.0))
            acc_stats["max"] = float(np.max(acc_norm)) if acc_norm.size else 0.0
            details["acceleration_stats"] = acc_stats

            z, acc_scale, acc_source = _robust_zscore(acc_norm)
            extreme_spike_count = int(np.sum(np.abs(z) > 5.0))
            details["acceleration_scale"] = float(acc_scale)
            details["acceleration_scale_source"] = acc_source
        details["extreme_spike_count"] = extreme_spike_count

        # --- OBSERVATIONAL: always pass ---
        msg = (
            f"Velocity: p50={vel_stats.get('median', 0):.4f}, "
            f"p95={vel_stats.get('p95', 0):.4f}, "
            f"p99={vel_stats.get('p99', 0):.4f}, "
            f"extreme accel spikes = {extreme_spike_count}."
        )

        return MetricResult.make_pass(
            name=self.name,
            measurement={
                "score_compat": 1.0,
                "velocity_p50": vel_stats.get("median", 0.0),
                "velocity_p95": vel_stats.get("p95", 0.0),
                "velocity_p99": vel_stats.get("p99", 0.0),
                "velocity_max": vel_stats.get("max", 0.0),
                "acceleration_spikes": extreme_spike_count,
                "acceleration_spike_rate": extreme_spike_count / max(T, 1),
            },
            message=msg,
            details=details,
        )
