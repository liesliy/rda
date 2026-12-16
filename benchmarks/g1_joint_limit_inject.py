"""Inject official Unitree G1 29-DOF joint limits into a LeRobot dataset's
``meta/info.json`` so that the RDA ``joint_limit`` metric can run on
datasets that ship without joint-limit metadata (e.g.
``unitreerobotics/G1_WBT_Brainco_Pickup_Pillow``).

Dimension mapping (evidence-graded, see
``benchmarks/g1_wbt_brainco_pickup_pillow.md``):

    state dims 0-6  : root position (3) + root quaternion (4) -- NOT joints
    state dims 7-35 : the 29 official G1 body joints, Unitree DDS order

Independent corroboration for the 0-6 / 7-35 split: the Hellobike robotics
community archive of the sibling dataset
``unitreerobotics/G1_WBT_Inspire_Collect_Clothes_MainCamOnly`` states that
``robot_q_current`` is 36-D with the first 7 dims being root position and
quaternion pose and the remaining 29 dims joint positions. The mapping must
additionally be verified against the target dataset's own ``info.json``
feature declaration before any published number relies on it.

Dims 0-6 receive a sentinel bound (default +/-10). This is NOT a physical
limit: |quaternion components| <= 1 and root positions are meters, so a
generous sentinel cannot trigger a violation -- but the rerun tooling must
verify the actual root-position range against it and refuse to publish
numbers if any non-joint dim exceeds the sentinel (G1_WBT max |root pos| =
4.10 m, verified 2026-12-16). The sentinel exists because the current
``joint_limit`` metric aligns limits to state dims positionally and expects
a dense list; sparse dotted-key limits would be re-misaligned by the
metric's positional fallback (registered in the workspace OPEN_ISSUES as a
follow-up, out of scope here).

Joint limits table: official Unitree G1 29-DOF table
(support.unitree.com G1 developer docs, "joint_limit"; mirrored verbatim in
Weston Robot's G1 development guide). This is the same table used by the
2026-09-15 benchmark run -- only the state-dim mapping was wrong there
(official joint i was applied to state dim i instead of i + 7).

Guard: the tool refuses to inject when the configured joint span
(``root_dims + n_joints``) does not match the target feature's declared
dimension. A silent misalignment of exactly this kind produced a wrong
benchmark result on 2026-09-15 without any warning; the tool now fails fast
instead.

Usage::

    python benchmarks/g1_joint_limit_inject.py <dataset_root> [--dry-run] [--force]
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Official Unitree G1 29-DOF joint limits (radians).
# Source: support.unitree.com G1 developer docs "joint_limit"
# (mirrored verbatim in Weston Robot's G1 development guide,
# docs.westonrobot.com/tutorial/unitree/g1_dev_guide/).
# Order = Unitree DDS joint order, indices 0..28.
# ---------------------------------------------------------------------------
G1_29DOF_JOINT_LIMITS: List[Tuple[str, float, float]] = [
    ("L_LEG_HIP_PITCH", -2.5307, 2.8798),
    ("L_LEG_HIP_ROLL", -0.5236, 2.9671),
    ("L_LEG_HIP_YAW", -2.7576, 2.7576),
    ("L_LEG_KNEE", -0.087267, 2.8798),
    ("L_LEG_ANKLE_PITCH", -0.87267, 0.5236),
    ("L_LEG_ANKLE_ROLL", -0.2618, 0.2618),
    ("R_LEG_HIP_PITCH", -2.5307, 2.8798),
    ("R_LEG_HIP_ROLL", -2.9671, 0.5236),
    ("R_LEG_HIP_YAW", -2.7576, 2.7576),
    ("R_LEG_KNEE", -0.087267, 2.8798),
    ("R_LEG_ANKLE_PITCH", -0.87267, 0.5236),
    ("R_LEG_ANKLE_ROLL", -0.2618, 0.2618),
    ("WAIST_YAW", -2.618, 2.618),
    ("WAIST_ROLL", -0.52, 0.52),
    ("WAIST_PITCH", -0.52, 0.52),
    ("L_SHOULDER_PITCH", -3.0892, 2.6704),
    ("L_SHOULDER_ROLL", -1.5882, 2.2515),
    ("L_SHOULDER_YAW", -2.618, 2.618),
    ("L_ELBOW", -1.0472, 2.0944),
    ("L_WRIST_ROLL", -1.972222054, 1.972222054),
    ("L_WRIST_PITCH", -1.614429558, 1.614429558),
    ("L_WRIST_YAW", -1.614429558, 1.614429558),
    ("R_SHOULDER_PITCH", -3.0892, 2.6704),
    ("R_SHOULDER_ROLL", -2.2515, 1.5882),
    ("R_SHOULDER_YAW", -2.618, 2.618),
    ("R_ELBOW", -1.0472, 2.0944),
    ("R_WRIST_ROLL", -1.972222054, 1.972222054),
    ("R_WRIST_PITCH", -1.614429558, 1.614429558),
    ("R_WRIST_YAW", -1.614429558, 1.614429558),
]

ROOT_DIM_NAMES = ("ROOT_POS_X", "ROOT_POS_Y", "ROOT_POS_Z",
                  "ROOT_QUAT_W", "ROOT_QUAT_X", "ROOT_QUAT_Y", "ROOT_QUAT_Z")

# Sentinel bound for non-joint dims (root pose). Deliberately non-physical:
# must simply be far beyond any plausible value (|quat| <= 1, root position
# in meters). Rerun tooling verifies actual ranges against it before
# publishing numbers.
ROOT_SENTINEL = 10.0

JOINT_LIMITS_SOURCE = (
    "Unitree G1 official 29-DOF joint limits "
    "(support.unitree.com G1_developer joint_limit; mirrored in "
    "docs.westonrobot.com/tutorial/unitree/g1_dev_guide/)"
)

BACKUP_SUFFIX = ".pre-inject.bak"


class InjectionConfigError(RuntimeError):
    """Raised when the injection config does not match the dataset's
    declared state-dimension semantics. Fail fast -- a silent misalignment
    here previously produced a wrong benchmark result (2026-09-15)."""


def build_limits(
    state_dim: int,
    root_dims: int = 7,
    joint_limits: Optional[List[Tuple[str, float, float]]] = None,
    sentinel: float = ROOT_SENTINEL,
) -> Tuple[List[float], List[float], List[str]]:
    """Build dense (low, high) limit lists for a ``state_dim``-wide state.

    Dims ``0 .. root_dims-1`` are non-joint (root pose) and receive the
    sentinel bound; dims ``root_dims .. state_dim-1`` receive the official
    joint limits in order.

    Raises:
        InjectionConfigError: if ``root_dims + len(joint_limits)`` does not
            equal ``state_dim`` (dimension-semantics mismatch), or if any
            joint limit has ``low >= high``.
    """
    if joint_limits is None:
        joint_limits = G1_29DOF_JOINT_LIMITS
    expected = root_dims + len(joint_limits)
    if state_dim != expected:
        raise InjectionConfigError(
            f"injection config mismatches state dimension semantics: "
            f"root_dims({root_dims}) + n_joints({len(joint_limits)}) = "
            f"{expected}, but target state feature declares {state_dim} dims. "
            f"Refusing to inject (a silent misalignment here previously "
            f"produced a wrong benchmark result on 2026-09-15)."
        )
    low: List[float] = []
    high: List[float] = []
    labels: List[str] = []
    for i in range(root_dims):
        low.append(-sentinel)
        high.append(sentinel)
        labels.append(ROOT_DIM_NAMES[i] if i < len(ROOT_DIM_NAMES) else f"ROOT_DIM_{i}")
    for name, lo, hi in joint_limits:
        if not (lo < hi):
            raise InjectionConfigError(
                f"invalid joint limit for {name}: low({lo}) >= high({hi})"
            )
        low.append(lo)
        high.append(hi)
        labels.append(name)
    return low, high, labels


def find_state_feature(
    info: Dict[str, Any], expected_dim: int
) -> Tuple[str, List[int]]:
    """Locate the state feature in ``info['features']`` whose last declared
    dimension equals ``expected_dim``.

    Returns ``(feature_key, shape)``. Raises ``InjectionConfigError`` when
    no candidate or several ambiguous candidates exist.
    """
    features = info.get("features", {})
    candidates: List[Tuple[str, List[int]]] = []
    for key, spec in features.items():
        if not isinstance(spec, dict):
            continue
        if spec.get("dtype") == "video":
            continue
        shape = spec.get("shape")
        if not isinstance(shape, list) or not shape:
            continue
        if "state" not in key:
            continue
        if shape[-1] == expected_dim:
            candidates.append((key, shape))
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        raise InjectionConfigError(
            f"no state feature with last dim {expected_dim} found in "
            f"info.json features (candidates must contain 'state' in the "
            f"key and not be a video feature)"
        )
    raise InjectionConfigError(
        f"ambiguous state features with last dim {expected_dim}: "
        f"{[k for k, _ in candidates]}; refusing to guess"
    )


def inject(
    dataset_root: str,
    dry_run: bool = False,
    force: bool = False,
    root_dims: int = 7,
    sentinel: float = ROOT_SENTINEL,
) -> Dict[str, Any]:
    """Inject joint limits into ``<dataset_root>/meta/info.json``.

    Returns a summary dict. Writes a one-time backup
    ``info.json.pre-inject.bak`` before the first modification.
    """
    info_path = Path(dataset_root) / "meta" / "info.json"
    if not info_path.exists():
        raise InjectionConfigError(f"info.json not found: {info_path}")
    info = json.loads(info_path.read_text(encoding="utf-8"))

    feature_key, shape = find_state_feature(info, root_dims + len(G1_29DOF_JOINT_LIMITS))
    state_dim = shape[-1]
    low, high, labels = build_limits(
        state_dim, root_dims=root_dims, sentinel=sentinel
    )

    spec = info["features"][feature_key]
    if "joint_limits" in spec and not force:
        raise InjectionConfigError(
            f"feature '{feature_key}' already carries joint_limits; "
            f"use --force to overwrite"
        )

    summary = {
        "dataset_root": str(dataset_root),
        "feature_key": feature_key,
        "state_dim": state_dim,
        "root_dims": root_dims,
        "n_joints": len(G1_29DOF_JOINT_LIMITS),
        "sentinel": sentinel,
        "source": JOINT_LIMITS_SOURCE,
        "labels": labels,
        "dry_run": dry_run,
    }
    if dry_run:
        summary["written"] = False
        return summary

    backup_path = info_path.with_suffix(info_path.suffix + BACKUP_SUFFIX)
    if not backup_path.exists():
        backup_path.write_text(info_path.read_text(encoding="utf-8"), encoding="utf-8")

    spec["joint_limits"] = {"low": low, "high": high}
    spec["joint_limits_meta"] = {
        "source": JOINT_LIMITS_SOURCE,
        "labels": labels,
        "note": (
            "dims 0-6 are root pose (pos + quat), NOT joints; their "
            "sentinel bounds are non-physical and required by the dense-list "
            "alignment of the joint_limit metric"
        ),
    }
    info_path.write_text(
        json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    summary["written"] = True
    summary["backup"] = str(backup_path)
    return summary


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Inject official G1 29-DOF joint limits into a LeRobot "
        "dataset meta/info.json (dims 7-35; dims 0-6 are root pose and get "
        "a +/-10 sentinel)."
    )
    parser.add_argument("dataset_root", help="LeRobot dataset root directory")
    parser.add_argument("--dry-run", action="store_true", help="validate only, write nothing")
    parser.add_argument("--force", action="store_true", help="overwrite existing joint_limits")
    args = parser.parse_args(argv)
    try:
        summary = inject(args.dataset_root, dry_run=args.dry_run, force=args.force)
    except InjectionConfigError as exc:
        print(f"INJECTION REFUSED: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
