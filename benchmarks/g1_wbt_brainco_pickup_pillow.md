# Benchmark: RDA 0.9.8 on unitreerobotics/G1_WBT_Brainco_Pickup_Pillow

**RDA version**: 0.9.8 · **Scope**: 300 episodes, 177,811 frames (full dataset) · **Last run**: 2026-09-15  
**Execution tier**: Full Audit (with video metrics) · **Report schema**: 1.2  
**Source**: [HuggingFace: unitreerobotics/G1_WBT_Brainco_Pickup_Pillow](https://huggingface.co/datasets/unitreerobotics/G1_WBT_Brainco_Pickup_Pillow)

This is a single-dataset reproducibility record for the Unitree G1 humanoid robot
teleoperation dataset. Dataset was audited with RDA 0.9.8 at default thresholds,
zero tuning. All data is real, downloaded from HuggingFace Hub.

> **2026-12-16 correction**: the manual joint-limit injection below originally
> mapped the official 29-DOF limits onto state dims 0-28 — a wrong mapping
> (dims 0-6 are root pose, joints live at dims 7-35). The Joint Limit Analysis
> was re-run with the corrected mapping; the original violation table was a
> mapping artifact and has been superseded. See
> [Joint Limit Analysis](#joint-limit-analysis) for the corrected numbers.
> Credit: what-if-lab flagged the misalignment.

**v0.9.8 key change**: Added `_resolve_state_array()` to support LeRobot v3.0+
hierarchical state fields (e.g. `state.robot_q_current`, `state.ee_state`,
`state.hand_state`), which this dataset uses. Without this fix, velocity,
coverage, and joint_limit metrics would return N/A.

## Dataset Overview

| Property | Value |
|---|---|
| Robot | Unitree G1 (humanoid) + Brainco hands |
| Task | Pick up the pillow and place it on the sofa |
| Episodes | 300 |
| Total frames | 177,811 |
| FPS | 30 |
| Median duration | 18.87 s |
| Duration range | 12.3 – 37.2 s |
| State dims | robot_q_current (36D), ee_state (12D), hand_state (12D) \* |
| Video streams | 4× (head_stereo_left, head_stereo_right, wrist_left, wrist_right) |
| Format | LeRobot v3.0+ hierarchical field naming |

## Results

**Overall verdicts: 22 PASS / 0 REVIEW / 278 EXCLUDE.**

> **Note**: 278 EXCLUDE episodes are due to **video_stream_presence** only.
> Only the first chunk (chunk-000, ~22 episodes) of each video stream was
> downloaded for this audit. Episodes 22–299 have all tabular data intact but
> lack video files locally. Data quality for state/action modalities is
> unaffected across all 300 episodes.

| Check | Result |
|---|---|
| missing_dropout | pass (300/300) |
| invalid_values | pass (300/300) |
| schema_consistency | pass (300/300) |
| timestamp_validity | pass (300/300) |
| video_frame_integrity | pass (44/44 available) |
| video_freeze | pass (44/44 available) — **0 frozen regions** |
| video_timestamp_alignment | pass (300/300) |
| video_stream_span_consistency | pass (available episodes) |
| video_stream_temporal_offset | pass — 0 ms offset across all stream pairs |
| video_stream_temporal_drift | pass — 0 ms/min drift |
| video_stream_presence | **fail (278/300)** — episodes 22–299 have no local video |
| joint_limit | `na` in the 0.9.8 pipeline — no limits in metadata (300/300); manual injection re-run 2026-12-16: **fail 300/300**, see [Joint Limit Analysis](#joint-limit-analysis) |
| sensor_synchronization | `na` — no stream timestamps in metadata (300/300) |

### Layer 2: Temporal & Motion

| Metric | Value | Note |
|---|---|---|
| frame_interval median_dt | 33.33 ms | Consistent with 30 FPS |
| velocity_acceleration | p95 median = 3.83 | Available for all 300 episodes ✅ |
| action_discontinuity | 3,340 spikes across 299 episodes | Median 10/ep, P95 23, P99 32 |
| idle_ratio | median 65.6% | Effective motion 34.4% |
| temporal_structure | stable | idle prefix ratio median 0.78% |

### Layer 3: Dataset Utility

| Metric | Value | Note |
|---|---|---|
| state_space_occupancy | median 6.5% | Low coverage (36D space) |
| coverage | Available ✅ | v0.9.8 fix enabled this |
| distribution | stable | Duration p10=15.0s, p50=18.9s, p90=25.4s |
| path_length | available | p50 = 32.57 |

## Joint Limit Analysis

The dataset metadata does not include joint limits. Limits were injected
manually: the official G1 29-DOF joint limits (from
[Unitree developer docs](https://support.unitree.com/home/en/G1_developer/joint_limit))
mapped onto the correct state dimensions.

### 2026-09-15 run (superseded — wrong mapping)

The original run mapped official joint i to state dim i (0-28), treating
dims 0-6 as joints. Dims 0-6 are actually root position (3) + root
quaternion (4); the 29 body joints live at dims 7-35. That run reported
phantom violations (e.g. "WAIST_ROLL (13) 24.31%") which were mapping
artifacts, not hardware limit breaches; its table is superseded and kept
only in git history. The misalignment was flagged by what-if-lab (2026-12)
and independently corroborated by the dataset's own schema.

### 2026-12-16 re-run (corrected mapping)

Upstream note: the HuggingFace repo re-serialized this dataset on 2026-09-30
and the flat 36-D `robot_q_current` field is no longer distributed. The
equivalent flat array was reconstructed from the current hierarchical
sub-states as `state_base_pose(7) || lower_body(15) || left_arm(7) ||
right_arm(7)`, with the block order verified against the data before any
number was published: dims 3-6 are quaternion components (max |v| = 1.0),
frame/episode counts are unchanged (177,811 / 300), and the reconstructed
joint ranges match the official bounds. Dims 0-6 carry a ±10 non-physical
sentinel (0 violations observed; max |root position| = 4.10 m).

**Result: All 300 episodes EXCLUDE — now for real, marginal overshoots:**

| Joint (state dim) | Violating frames | Rate | Actual range | Configured limit |
|---|---|---|---|---|
| R_LEG_KNEE (16) | 32,613 | **18.34%** | [-0.103, 2.256] | [-0.087, 2.88] |
| WAIST_PITCH (21) | 28,149 | **15.83%** | [-0.101, 0.542] | [-0.52, 0.52] |
| L_LEG_KNEE (10) | 23,374 | **13.15%** | [-0.098, 2.227] | [-0.087, 2.88] |
| L_WRIST_ROLL (26) | 62 | 0.03% (1 ep) | [-1.982, 0.323] | [-1.972, 1.972] |
| R_LEG_ANKLE_ROLL (18) | 5 | <0.01% (4 eps) | [-0.167, 0.263] | [-0.262, 0.262] |
| L_LEG_ANKLE_ROLL (12) | 1 | <0.01% (1 ep) | [-0.264, 0.173] | [-0.262, 0.262] |

The other 23 of 29 joints have zero violations across all 177,811 frames.

**Interpretation**: the mapping mismatch is confirmed and corrected — the
2026-09-15 violations were artifacts of injecting joint limits at the wrong
state dims. The remaining violations are real but marginal: every overshoot
is within ~0.002–0.022 rad (0.1°–1.3°) of the documented bound. Both knees
(265 / 295 of 300 episodes) and waist pitch (290 of 300) exceed repeatedly
across the dataset — consistent with the documented limits being slightly
conservative relative to the teleoperator's actual range (or a small
calibration offset), not with erratic control. A GitHub issue had been
opened on `unitreerobotics/unitree_lerobot` requesting clarification of the
joint ordering; the ordering question is now settled by the dataset's own
schema.

Tooling (added 2026-12-16): `benchmarks/g1_joint_limit_inject.py` (limit
table + mapping + dimension-mismatch guard) and
`benchmarks/g1_joint_limit_rerun.py` (reconstruction + rerun). Raw numbers:
`benchmarks/g1_wbt_joint_limit_rerun_20261216.json`.

## Video Quality Summary (22 Episodes)

| Episode | Visual Quality | Freeze Regions | Worst Stream |
|---|---|---|---|
| 0–16 | 1.0 (pass) | 0 | head_stereo_left |
| 17 | 0.9 (pass) | 0 | wrist_left |
| **18** | **0.5 (review)** | 0 | wrist_left (t≈6.0s quality drop) |
| 19–21 | 1.0 (pass) | 0 | head_stereo_left |

Key observations:
- **Zero frozen frames** across all 44 video stream segments (22 eps × 4 cameras)
- Episode 18's wrist_left stream has a visual quality dip (score 0.5) but no
  frozen frames — likely a lighting change or brief camera occlusion
- Multi-stream synchronization is excellent: 0ms offset, 0ms/min drift

## Comparison with Other Benchmarks

| Dataset | Type | Episodes | P/R/E | Spikes | Idle med | Occ |
|---|---|---:|---|---:|---:|---:|
| **G1_WBT (this)** | **real G1 / teleop** | **300** | **22/0/278*** | **3,340 (299)** | **65.6%** | **6.5%** |
| jaco_play | real Jaco | 1,085 | 1085/0/0 | 11,958 (837) | 74.1% | 2.8% |
| libero_10 | sim Panda / teleop | 379 | 373/6/0 | 3,622 (379) | 71.7% | 6.6% |
| droid_100 | real Franka | 100 | 100/0/0 | 1,428 (99) | 70.7% | 4.8% |
| pusht | sim 2-DOF | 206 | 206/0/0 | 1,148 (199) | 81.7% | 39.0% |

\* 278 EXCLUDE due to missing video files only; data integrity passes for all 300.

## Reproducing

```bash
pip install robot-data-audit==0.9.8
# Download dataset from HuggingFace
rda audit G1_WBT_Brainco_Pickup_Pillow --full --platform g1_wbt -o report.json
```

JSON report: `rda_report_v098_full.json` (available on request).

Joint-limit re-run (2026-12-16 mapping):

```bash
# from the repository root; requires the dataset's tabular files locally
python benchmarks/g1_joint_limit_inject.py <dataset_root> --dry-run
python benchmarks/g1_joint_limit_rerun.py <dataset_root> --output rerun.json
```
