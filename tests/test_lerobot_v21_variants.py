"""LeRobot v2.1 ``tasks`` variant regression (FIX-20261126-01, plan B).

Pins the P2 fix in ``iter_episodes``'s v2.x branch (AC-1..AC-3):

* AC-1: a **string** ``tasks`` value with no ``tasks.jsonl`` and no
  ``task_index`` column must surface verbatim as ``task_description``
  (the real ``lerobot_pusht`` dataset is this variant).
* AC-2: the official single-element **list** form must be unchanged.
* AC-3: None / missing / multi-element lists must NOT fabricate a
  description, and an existing ``tasks.jsonl`` mapping still wins.
* AC-5: one real-dataset end-to-end test (``skipif`` + env-var override)
  asserting the first episode's description on the real PushT data.

Synthetic fixtures carry no decodable video: ``iter_episodes`` only records
video *feature* metadata, it does not decode frames, so this is faithful to
the loader contract while keeping the suite fast and network-free.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

N_FRAMES = 12
FPS = 10
VIDEO_FEATURE = "observation.images.top"

# AC-5: real-dataset path, overridable so the public repo never hardcodes a
# single machine's layout. Locally the path exists and the test MUST run
# (not skip) — that is part of the acceptance criterion.
_REAL_V21_DATASET = os.environ.get(
    "RDA_REAL_V21_DATASET", "D:/workbuddy-data/exp4/lerobot_pusht"
)


def _write_v21_variant(
    root: Path,
    *,
    tasks_value,
    with_tasks_key: bool = True,
    with_tasks_jsonl: bool = False,
    with_task_index: bool = False,
    task_index_value: int = 0,
) -> Path:
    """Write a minimal v2.1 dataset with a configurable ``tasks`` shape."""
    root.mkdir(parents=True, exist_ok=True)
    meta = root / "meta"
    meta.mkdir()

    features = {
        "observation.state": {"dtype": "float32", "shape": [2]},
        "action": {"dtype": "float32", "shape": [2]},
        VIDEO_FEATURE: {"dtype": "video", "shape": [None, None, 3]},
    }
    (meta / "info.json").write_text(json.dumps({
        "codebase_version": "v2.1",
        "robot_type": "panda",
        "total_episodes": 1,
        "total_frames": N_FRAMES,
        "total_tasks": 1,
        "fps": FPS,
        "chunks_size": 1000,
        "features": features,
    }))

    row = {"episode_index": 0, "length": N_FRAMES}
    if with_tasks_key:
        row["tasks"] = tasks_value
    (meta / "episodes.jsonl").write_text(json.dumps(row) + "\n")

    if with_tasks_jsonl:
        (meta / "tasks.jsonl").write_text(
            json.dumps({"task_index": task_index_value,
                        "task": "from tasks.jsonl"}) + "\n"
        )

    columns = {
        "episode_index": [0] * N_FRAMES,
        "frame_index": list(range(N_FRAMES)),
        "timestamp": [i / FPS for i in range(N_FRAMES)],
        "index": list(range(N_FRAMES)),
        "action": [list(np.full(2, 0.01 * i)) for i in range(N_FRAMES)],
        "observation.state": [list(np.full(2, 0.01 * i))
                              for i in range(N_FRAMES)],
    }
    if with_task_index:
        columns["task_index"] = [task_index_value] * N_FRAMES

    data_dir = root / "data" / "chunk-000"
    data_dir.mkdir(parents=True)
    pd.DataFrame(columns).to_parquet(data_dir / "episode_000000.parquet")
    return root


# ---------------------------------------------------------------------------
# AC-1 / AC-2 / AC-3 — parameterized variant matrix
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "case, tasks_value, with_tasks_key, with_tasks_jsonl, with_task_index, expected",
    [
        # AC-1: string tasks, no tasks.jsonl, no task_index column.
        ("string_tasks", "pusht_seed_0", True, False, False, "pusht_seed_0"),
        # AC-2: official single-element list behaviour is unchanged.
        ("single_list", ["pick up the red block"], True, False, False,
         "pick up the red block"),
        # AC-3a: None / missing tasks -> no description (never fabricate).
        ("none_value", None, True, False, False, None),
        ("missing_key", "unused", False, False, False, None),
        # AC-3b: multi-element list keeps pre-fix behaviour (no description).
        ("multi_element_list", ["task-a", "task-b"], True, False, False, None),
        # Boundary: empty string must not fabricate a description either.
        ("empty_string", "", True, False, False, None),
        # AC-3c: tasks.jsonl mapping wins over the inline string.
        ("tasks_jsonl_wins", "inline string", True, True, True,
         "from tasks.jsonl"),
    ],
)
def test_task_description_variants(
    tmp_path: Path,
    case: str,
    tasks_value,
    with_tasks_key: bool,
    with_tasks_jsonl: bool,
    with_task_index: bool,
    expected,
):
    from rda.io.lerobot_loader import iter_episodes

    root = _write_v21_variant(
        tmp_path / case,
        tasks_value=tasks_value,
        with_tasks_key=with_tasks_key,
        with_tasks_jsonl=with_tasks_jsonl,
        with_task_index=with_task_index,
    )
    ep = next(iter_episodes(str(root)))

    if expected is None:
        assert "task_description" not in ep.meta, (
            f"{case}: must not fabricate a description, got "
            f"{ep.meta.get('task_description')!r}"
        )
    else:
        assert ep.meta.get("task_description") == expected, (
            f"{case}: expected {expected!r}, "
            f"got {ep.meta.get('task_description')!r}"
        )


# ---------------------------------------------------------------------------
# AC-5 — real v2.1 dataset end-to-end (skipif + env override)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(
    not Path(_REAL_V21_DATASET).is_dir(),
    reason=f"real v2.1 dataset not present: {_REAL_V21_DATASET} "
           f"(set RDA_REAL_V21_DATASET to override)",
)
def test_real_pusht_task_description_ac5():
    """First real PushT episode must surface ``pusht_seed_0`` verbatim."""
    from rda.io.lerobot_loader import iter_episodes

    ep = next(iter_episodes(_REAL_V21_DATASET))
    assert ep.meta.get("task_description") == "pusht_seed_0", (
        "real lerobot_pusht string tasks variant must be filled; "
        f"got {ep.meta.get('task_description')!r}"
    )
