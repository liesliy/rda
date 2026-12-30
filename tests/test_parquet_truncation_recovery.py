"""Real truncated parquet tolerance (AC-5~AC-7).

Samples are genuine LeRobot v3.0 and v2.1 datasets written with pyarrow,
then byte-truncated at the tail. No mocked DataFrames or fabricated frames:
recovery reads intact row-group data pages via pyarrow itself.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from click.testing import CliRunner

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rda.audit.dataset_audit import DatasetAuditor, DatasetInfo  # noqa: E402
from rda.audit.episode_audit import has_auditable_content  # noqa: E402
from rda.audit.rules import AuditVerdict  # noqa: E402
from rda.cli.main import cli  # noqa: E402
from rda.io.lerobot_loader import iter_episodes, load_lerobot_dataset  # noqa: E402
from rda.report.json_report import generate_json_report  # noqa: E402
from rda.report.summary import format_enhanced_summary_text  # noqa: E402

DECLARED_FRAMES = 100
ROW_GROUP_SIZE = 25
FPS = 30
N_JOINTS = 6


def _frame_table(n: int = DECLARED_FRAMES):
    t = np.linspace(0, 1, n)
    vals = np.stack(
        [0.5 * np.sin(2 * np.pi * 2 * t + j * 0.5) for j in range(N_JOINTS)],
        axis=1,
    ).astype(np.float32)
    vec_type = pa.list_(pa.float32(), N_JOINTS)
    return pa.table({
        "episode_index": pa.array(np.zeros(n, dtype=np.int64)),
        "task_index": pa.array(np.zeros(n, dtype=np.int64)),
        "timestamp": pa.array(np.arange(n, dtype=np.float64) / FPS),
        "action": pa.array(vals.tolist(), type=vec_type),
        "observation.state": pa.array(vals.tolist(), type=vec_type),
        "next.reward": pa.array(np.zeros(n, dtype=np.float64)),
        "next.done": pa.array(np.zeros(n, dtype=np.bool_)),
    })


def _write_truncated_table(path: Path, cut_ratio: float) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = _frame_table(DECLARED_FRAMES)
    full_path = path.with_suffix(".full.parquet")
    pq.write_table(table, full_path, row_group_size=ROW_GROUP_SIZE, compression="snappy")
    raw = full_path.read_bytes()
    full_path.unlink()
    truncated = raw[: int(len(raw) * (1.0 - cut_ratio))]
    path.write_bytes(truncated)
    return len(truncated)


def _info_dict(version: str) -> dict:
    return {
        "codebase_version": version,
        "fps": FPS,
        "total_episodes": 1,
        "total_frames": DECLARED_FRAMES,
        "total_tasks": 1,
        "features": {
            "action": {"dtype": "float64", "shape": [N_JOINTS]},
            "observation.state": {"dtype": "float64", "shape": [N_JOINTS]},
            "timestamp": {"dtype": "float64", "shape": []},
        },
    }


def _build_v30(root: Path, cut_ratio: float) -> Path:
    (root / "meta").mkdir(parents=True, exist_ok=True)
    (root / "meta" / "info.json").write_text(
        json.dumps(_info_dict("v3.0")), encoding="utf-8"
    )
    ep_meta = pa.table({
        "episode_index": pa.array([0], type=pa.int64()),
        "length": pa.array([DECLARED_FRAMES], type=pa.int64()),
        "data/chunk_index": pa.array([0], type=pa.int64()),
        "data/file_index": pa.array([0], type=pa.int64()),
        "dataset_from_index": pa.array([0], type=pa.int64()),
        "dataset_to_index": pa.array([DECLARED_FRAMES], type=pa.int64()),
        "task_index": pa.array([0], type=pa.int64()),
    })
    ep_dir = root / "meta" / "episodes" / "chunk-000"
    ep_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(ep_meta, ep_dir / "file-000.parquet")
    _write_truncated_table(root / "data" / "chunk-000" / "file-000.parquet", cut_ratio)
    return root


def _build_v21(root: Path, cut_ratio: float) -> Path:
    (root / "meta").mkdir(parents=True, exist_ok=True)
    (root / "meta" / "info.json").write_text(
        json.dumps(_info_dict("v2.1")), encoding="utf-8"
    )
    (root / "meta" / "episodes.jsonl").write_text(
        json.dumps({
            "episode_index": 0,
            "length": DECLARED_FRAMES,
            "tasks": ["truncated sample task"],
            "dataset_from_index": 0,
            "dataset_to_index": DECLARED_FRAMES,
        }) + "\n",
        encoding="utf-8",
    )
    (root / "meta" / "tasks.jsonl").write_text(
        json.dumps({"task_index": 0, "task": "truncated sample task"}) + "\n",
        encoding="utf-8",
    )
    _write_truncated_table(
        root / "data" / "chunk-000" / "episode_000000.parquet", cut_ratio
    )
    return root


@pytest.mark.parametrize("fmt", ["v3.0", "v2.1"])
def test_ac5_partial_truncation_recovers_intact_prefix(tmp_path, fmt):
    root = _build_v30(tmp_path / "v30", 0.15) if fmt == "v3.0" else _build_v21(tmp_path / "v21", 0.15)
    episodes = list(iter_episodes(str(root)))
    assert len(episodes) == 1
    ep = episodes[0]

    assert 0 < ep.num_frames < DECLARED_FRAMES
    assert bool(ep.action) or bool(ep.observation)
    assert has_auditable_content(ep) is True
    assert ep.meta["declared_length"] == DECLARED_FRAMES
    trunc = ep.meta["loader_truncation"]
    assert trunc["reason_code"] == "PARQUET_TAIL_TRUNCATION"
    assert trunc["footer_damaged"] is True
    assert trunc["declared_frames"] == DECLARED_FRAMES
    assert trunc["recovered_frames"] == ep.num_frames
    assert trunc["lost_frames"] == DECLARED_FRAMES - ep.num_frames > 0
    assert trunc["recovery_method"] == "thrift_compact_footer_prefix_repair"

    info = load_lerobot_dataset(str(root))
    result = DatasetAuditor().audit_dataset(info, iter([ep]))
    report = generate_json_report(result)
    assert report["audit_effective"] is True
    assert result.episodes[0].has_auditable_content is True


@pytest.mark.parametrize("fmt", ["v3.0", "v2.1"])
def test_ac6_real_truncation_finding_in_json_text_and_cli(tmp_path, fmt):
    root = _build_v30(tmp_path / "v30", 0.15) if fmt == "v3.0" else _build_v21(tmp_path / "v21", 0.15)
    ep = next(iter_episodes(str(root)))
    info = load_lerobot_dataset(str(root))
    result = DatasetAuditor().audit_dataset(info, iter([ep]))
    report = generate_json_report(result)

    assert result.episodes[0].verdict == AuditVerdict.EXCLUDE
    assert report["audit_effective"] is True
    findings = report["loader_findings"]
    assert len(findings) == 1
    finding = findings[0]
    assert finding["reason_code"] == "PARQUET_TAIL_TRUNCATION"
    assert finding["evidence_level"] == "HARD_FAIL"
    assert "truncated" in finding["message"].lower()
    assert "lost" in finding["message"].lower()
    assert "unsupported schema dialect" not in finding["message"].lower()
    assert "no auditable content" not in finding["message"].lower()
    assert finding["measurement"]["lost_frames"] == DECLARED_FRAMES - ep.num_frames
    assert report["episodes"][0]["metrics"]["_loader_truncation_guard"]["evidence_level"] == "HARD_FAIL"
    assert any("PARQUET_TAIL_TRUNCATION" in r for r in result.episodes[0].exclude_reasons)

    text = format_enhanced_summary_text(result)
    assert "[HARD_FAIL] PARQUET_TAIL_TRUNCATION" in text
    assert "Loader Integrity Warnings" in text

    out_file = tmp_path / "cli_report.json"
    runner = CliRunner()
    res = runner.invoke(
        cli,
        ["audit", str(root), "--no-video", "--format", "json", "--output", str(out_file)],
    )
    # Partial truncation with recovered content must NOT trigger exit 3.
    assert res.exit_code == 2, (res.exit_code, res.output[-1000:])
    assert "PARQUET_TAIL_TRUNCATION" in res.output
    cli_report = json.loads(out_file.read_text(encoding="utf-8"))
    assert cli_report["audit_effective"] is True
    assert cli_report["loader_findings"][0]["reason_code"] == "PARQUET_TAIL_TRUNCATION"


@pytest.mark.parametrize("fmt", ["v3.0", "v2.1"])
def test_ac7_total_truncation_keeps_safety_bottom_line(tmp_path, fmt):
    # 99% cut destroys the footer metadata entirely -> 0 recoverable frames.
    root = _build_v30(tmp_path / "v30", 0.99) if fmt == "v3.0" else _build_v21(tmp_path / "v21", 0.99)
    episodes = list(iter_episodes(str(root)))
    assert len(episodes) == 1
    ep = episodes[0]
    assert ep.num_frames == 0
    assert has_auditable_content(ep) is False
    assert ep.meta["loader_truncation"]["recovered_rows"] == 0

    info = load_lerobot_dataset(str(root))
    result = DatasetAuditor().audit_dataset(info, iter([ep]))
    report = generate_json_report(result)
    assert report["audit_effective"] is False
    assert report["summary"]["verdict_counts"].get("PASS", 0) == 0
    assert result.episodes[0].verdict == AuditVerdict.EXCLUDE
    assert "_zero_frame_guard" in result.episodes[0].metrics
    assert "PARQUET_TAIL_TRUNCATION" in json.dumps(report)

    out_file = tmp_path / "cli_total.json"
    runner = CliRunner()
    res = runner.invoke(
        cli,
        ["audit", str(root), "--no-video", "--format", "json", "--output", str(out_file)],
    )
    assert res.exit_code == 3, (res.exit_code, res.output[-1000:])
    assert "no effective audit" in res.output.lower()
    assert "not" in res.output.lower() and "clean" in res.output.lower()
