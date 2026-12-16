"""Re-run the G1_WBT joint_limit analysis with the corrected index mapping.

History: the 2026-09-15 benchmark run injected the official Unitree G1
29-DOF joint limits into the flat 36-D ``robot_q_current`` field mapping
official joint i to state dim i (0-28). That mapping was wrong: dims 0-6 of
``robot_q_current`` are root position (3) + quaternion (4), and the 29 body
joints live at dims 7-35. what-if-lab flagged the misalignment (2026-12).

The upstream HuggingFace repo re-serialized this dataset on 2026-09-30 and
the flat 36-D field no longer exists. The equivalent flat array is
reconstructed from the current hierarchical sub-states as::

    state_base_pose(7) || lower_body(15) || left_arm(7) || right_arm(7)

The block order is verified against the data before any number is
published: dims 3-6 must be bounded by 1 (quaternion components), and the
reconstructed joint dims are checked against the official limits (see the
benchmark doc for the evidence table). Episode/frame counts must match the
original audit (300 / 177,811).

Outputs real, reproducible numbers only: per-joint violation frames and
rates over all episodes, per-episode ``joint_limit`` verdicts, and the
root-dim sentinel sanity check. No estimated or inherited values.

Usage::

    python benchmarks/g1_joint_limit_rerun.py <dataset_root> [--output out.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

# make both the sibling inject module and the rda package importable when
# this file is executed as a plain script
_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from benchmarks.g1_joint_limit_inject import (
        G1_29DOF_JOINT_LIMITS,
        JOINT_LIMITS_SOURCE,
        ROOT_SENTINEL,
        build_limits,
    )
except ImportError:  # run as a plain script: benchmarks/ dir on sys.path
    from g1_joint_limit_inject import (
        G1_29DOF_JOINT_LIMITS,
        JOINT_LIMITS_SOURCE,
        ROOT_SENTINEL,
        build_limits,
    )

STATE_FEATURE_KEY = "state.robot_q_current"
FLAT_SOURCE_COLUMNS = (
    "observation.state.state_base_pose",
    "observation.state.lower_body",
    "observation.state.left_arm",
    "observation.state.right_arm",
)
EXPECTED_TOTAL_FRAMES = 177811  # original 2026-09-15 audit scope
EXPECTED_TOTAL_EPISODES = 300


def load_flat_state(parquet_path: Path):
    """Load and concatenate the four sub-state columns into the flat 36-D
    array equivalent to the original ``robot_q_current``."""
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(parquet_path)
    table = pf.read(columns=list(FLAT_SOURCE_COLUMNS) + ["episode_index", "timestamp"])
    blocks = [
        np.stack(
            table.column(c)
            .to_pandas()
            .apply(lambda x: np.asarray(x, dtype=np.float64))
            .tolist()
        )
        for c in FLAT_SOURCE_COLUMNS
    ]
    flat = np.concatenate(blocks, axis=1)
    ep_index = np.asarray(table.column("episode_index").to_pandas(), dtype=np.int64)
    timestamps = np.asarray(table.column("timestamp").to_pandas(), dtype=np.float64)
    return flat, ep_index, timestamps


def verify_reconstruction(flat: np.ndarray) -> Dict[str, Any]:
    """Data-driven verification of the block order. Raises RuntimeError on
    any failed expectation so no number can be published from a wrong
    mapping."""
    mins, maxs = flat.min(axis=0), flat.max(axis=0)
    problems: List[str] = []
    # dims 3-6: quaternion components must be bounded by 1
    quat_max = float(np.abs(flat[:, 3:7]).max())
    if quat_max > 1.0 + 1e-6:
        problems.append(f"dims 3-6 not quaternion-bounded: max|v|={quat_max}")
    # dims 0-2: meters scale, must stay within the sentinel
    for j in range(3):
        if max(abs(mins[j]), abs(maxs[j])) > ROOT_SENTINEL:
            problems.append(
                f"root dim {j} exceeds sentinel {ROOT_SENTINEL}: "
                f"range [{mins[j]}, {maxs[j]}]"
            )
    if problems:
        raise RuntimeError(
            "reconstruction verification failed: " + "; ".join(problems)
        )
    return {
        "dims_0_2_range": [[float(mins[j]), float(maxs[j])] for j in range(3)],
        "dims_3_6_absmax": quat_max,
        "sentinel": ROOT_SENTINEL,
    }


def run_joint_limit(
    flat: np.ndarray,
    ep_index: np.ndarray,
    timestamps: np.ndarray,
    fps: float,
) -> Dict[str, Any]:
    """Run the real ``JointLimitMetric`` per episode with the corrected
    dense limits and aggregate real numbers."""
    from rda.io.schema import EpisodeData
    from rda.metrics.motion import JointLimitMetric

    low, high, labels = build_limits(flat.shape[1])
    limits = {
        f"{STATE_FEATURE_KEY}.{i}": {"low": lo, "high": hi}
        for i, (lo, hi) in enumerate(zip(low, high))
    }
    metric = JointLimitMetric()
    unique_eps = np.unique(ep_index)
    verdict_counts: Dict[str, int] = defaultdict(int)
    # aggregate per state-dim (0-35); only dims >= 7 are real joints
    per_dim: Dict[int, Dict[str, Any]] = {
        j: {"violations": 0, "episodes_affected": set(), "min": float("inf"), "max": float("-inf")}
        for j in range(flat.shape[1])
    }
    excluded_episodes: List[int] = []
    review_episodes: List[int] = []
    for ep in unique_eps:
        mask = ep_index == ep
        state = flat[mask]
        ts = timestamps[mask]
        episode = EpisodeData(
            episode_index=int(ep),
            num_frames=int(mask.sum()),
            timestamps=ts,
            observation={STATE_FEATURE_KEY: state},
            meta={"joint_limits": limits, "fps": fps},
        )
        result = metric.compute(episode)
        verdict_counts[result.assessment["status"]] += 1
        if result.assessment["status"] == "exclude":
            excluded_episodes.append(int(ep))
        elif result.assessment["status"] == "review":
            review_episodes.append(int(ep))
        by = result.details.get("by_joint", {})
        for key, rec in by.items():
            j = int(key.split("_")[1])
            n_viol = int(rec.get("violations", 0))
            per_dim[j]["violations"] += n_viol
            # strict口径：只有真正越限的 episode 才计入 episodes_affected；
            # by_joint 也会收录 approaching-only（0 帧越限）的关节，不能算
            if n_viol > 0:
                per_dim[j]["episodes_affected"].add(int(ep))
    for j in range(flat.shape[1]):
        per_dim[j]["min"] = float(flat[:, j].min())
        per_dim[j]["max"] = float(flat[:, j].max())
        per_dim[j]["episodes_affected"] = sorted(per_dim[j]["episodes_affected"])

    total_frames = int(flat.shape[0])
    joints = []
    for k, (name, lo, hi) in enumerate(G1_29DOF_JOINT_LIMITS):
        j = 7 + k
        v = per_dim[j]
        joints.append({
            "official_index": k,
            "joint": name,
            "state_dim": j,
            "configured_limit": [lo, hi],
            "actual_range": [v["min"], v["max"]],
            "violating_frames": v["violations"],
            "violation_rate": round(v["violations"] / total_frames, 6) if total_frames else 0.0,
            "episodes_affected": len(v["episodes_affected"]),
        })
    root_dims_report = [
        {"state_dim": j, "violating_frames": per_dim[j]["violations"]}
        for j in range(7)
    ]
    return {
        "source": JOINT_LIMITS_SOURCE,
        "mapping": "dims 0-6 = root pose (sentinel); dims 7-35 = official joints 0-28",
        "total_frames": total_frames,
        "total_episodes": int(len(unique_eps)),
        "verdict_counts": dict(verdict_counts),
        "excluded_episodes": excluded_episodes,
        "review_episodes": review_episodes,
        "joints": joints,
        "root_dims": root_dims_report,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset_root")
    parser.add_argument("--output", default=None, help="write full JSON report here")
    parser.add_argument("--fps", type=float, default=30.0)
    args = parser.parse_args(argv)

    root = Path(args.dataset_root)
    parquet_path = root / "data" / "chunk-000" / "file-000.parquet"
    if not parquet_path.exists():
        print(f"data parquet not found: {parquet_path}", file=sys.stderr)
        return 2
    flat, ep_index, timestamps = load_flat_state(parquet_path)
    if flat.shape[0] != EXPECTED_TOTAL_FRAMES or len(np.unique(ep_index)) != EXPECTED_TOTAL_EPISODES:
        print(
            f"scope mismatch: frames={flat.shape[0]} (expected {EXPECTED_TOTAL_FRAMES}), "
            f"episodes={len(np.unique(ep_index))} (expected {EXPECTED_TOTAL_EPISODES}); "
            f"the upstream repo changed -- do not compare against the 0.9.8 baseline",
            file=sys.stderr,
        )
        return 2
    verification = verify_reconstruction(flat)
    report = run_joint_limit(flat, ep_index, timestamps, fps=args.fps)
    report["reconstruction_verification"] = verification

    n_excl = report["verdict_counts"].get("exclude", 0)
    print(f"episodes: {report['total_episodes']}  frames: {report['total_frames']}")
    print(f"joint_limit verdicts: {json.dumps(report['verdict_counts'])}")
    print(f"excluded episodes: {len(report['excluded_episodes'])}, review: {len(report['review_episodes'])}")
    print("per-joint violations (state dims 7-35):")
    for j in report["joints"]:
        if j["violating_frames"] > 0:
            print(
                f"  {j['joint']:<22} (dim {j['state_dim']}) "
                f"{j['violating_frames']:>6} frames ({j['violation_rate']*100:.2f}%) "
                f"in {j['episodes_affected']} eps; actual [{j['actual_range'][0]:.3f}, {j['actual_range'][1]:.3f}] "
                f"vs limit [{j['configured_limit'][0]}, {j['configured_limit'][1]}]"
            )
    clean = sum(1 for j in report["joints"] if j["violating_frames"] == 0)
    print(f"joints with zero violations: {clean}/29")
    if args.output:
        Path(args.output).write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"full report written: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
