"""回归测试：``DatasetView.column_null_counts()`` 的列对齐修复（FIX-20261218-01）。

覆盖 AC-1 / AC-2 / AC-3 / AC-4 / AC-5 / AC-8：
  * list<struct> / fixed_size_list / 带点号顶层名 / 多 row group；
  * 每个顶层列的 null_count == 按名物化的真实行级 null_count；
  * 任意列 rate <= 1.0；episode_index 真实 0 null 不被串列；
  * statistics 可用时标量列不触发 pf.read；statistics=None 时回退物化正确；
  * 全 0-null 嵌套 schema 数据集上 6.2.2.1 a/b = 0.0 / PASS，JSON 与 text value 一致。

重要：本文件的所有 parquet 均为**合成数据**，只作测试输入，
不代表任何真实数据集（含 FineART）的实测结果。
"""
from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from rda.conform import (
    ConformOptions,
    Verdict,
    build_conformance_node,
    render_conformance_markdown,
    run_conformance,
)
from rda.conform.engine import DatasetView

N = 10
FIXED_LIST_WIDTH = 4


# ---------------------------------------------------------------------------
# 合成数据构造器
# ---------------------------------------------------------------------------


def _nested_table(n: int = N) -> pa.Table:
    """FineART 同类 schema：嵌套列在前、标量列在后（故意制造索引错位）。

    ``language_persistent`` 是 list<struct> → 2 个叶子；
    ``action`` / ``observation.state`` 是 fixed_size_list[4] → 各 1 个叶子，
    每行含 2 个**元素级** null 但**顶层**行非 null（行级 null_count 应为 0）。
    """
    struct_t = pa.struct([("text", pa.string()), ("score", pa.float64())])
    language = pa.array(
        [[{"text": "a", "score": 1.0}] for _ in range(n)],
        type=pa.list_(struct_t),
    )
    row = [1.0, None, 3.0, None]  # 2 个内部 null，顶层非 null
    action = pa.array([list(row) for _ in range(n)],
                      type=pa.list_(pa.float32(), FIXED_LIST_WIDTH))
    state = pa.array([list(row) for _ in range(n)],
                     type=pa.list_(pa.float32(), FIXED_LIST_WIDTH))
    return pa.table({
        "language_persistent": language,
        "action": action,
        "observation.state": state,
        "frame_index": pa.array(list(range(n)), type=pa.int64()),
        "timestamp": pa.array([i / 30 for i in range(n)], type=pa.float64()),
        "episode_index": pa.array([0] * n, type=pa.int64()),
        "index": pa.array(list(range(n)), type=pa.int64()),
        "task_index": pa.array([0] * n, type=pa.int64()),
    })


def _write_data(root: Path, table: pa.Table, *, row_group_size=None,
                statistics: bool = True) -> Path:
    d = root / "data" / "chunk-000"
    d.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, d / "file-000.parquet",
                   row_group_size=row_group_size, write_statistics=statistics)
    return root / "data" / "chunk-000" / "file-000.parquet"


def _write_full_nested_dataset(root: Path, n: int = N) -> Path:
    """写一个完整的最小数据集（含 meta），供 run_conformance 判定 6.2.2.1 a/b。"""
    (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True, exist_ok=True)
    _write_data(root, _nested_table(n))
    pq.write_table(pa.table({
        "episode_index": pa.array([0], type=pa.int64()),
        "length": pa.array([n], type=pa.int64()),
        "data/chunk_index": pa.array([0], type=pa.int64()),
        "data/file_index": pa.array([0], type=pa.int64()),
        "dataset_from_index": pa.array([0], type=pa.int64()),
        "dataset_to_index": pa.array([n], type=pa.int64()),
    }), root / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
    pq.write_table(pa.table({"task_index": pa.array([0], type=pa.int64())}),
                   root / "meta" / "tasks.parquet")
    features = {
        "language_persistent": {"dtype": "list", "shape": [-1, 2]},
        "action": {"dtype": "float32", "shape": [4]},
        "observation.state": {"dtype": "float32", "shape": [4]},
        "frame_index": {"dtype": "int64", "shape": [1]},
        "timestamp": {"dtype": "float64", "shape": [1]},
        "episode_index": {"dtype": "int64", "shape": [1]},
        "index": {"dtype": "int64", "shape": [1]},
        "task_index": {"dtype": "int64", "shape": [1]},
    }
    info = {
        "codebase_version": "v3.0",
        "robot_type": "test_robot",
        "total_episodes": 1,
        "total_frames": n,
        "total_tasks": 1,
        "fps": 30,
        "features": features,
    }
    (root / "meta" / "info.json").write_text(
        json.dumps(info, ensure_ascii=False), encoding="utf-8")
    return root


def _item(result, metric: str):
    for it in result.items:
        if it.metric == metric:
            return it
    raise AssertionError(f"metric {metric!r} not in {[i.metric for i in result.items]}")


# ---------------------------------------------------------------------------
# AC-1 / AC-2：逐列精确 + 无错列 + 多 row group
# ---------------------------------------------------------------------------


def test_nested_schema_null_counts_match_materialized(tmp_path: Path):
    """每个顶层列的 null_count == 按名字物化的真实行级 null_count。

    同时验证：任意列 rate <= 1.0，episode_index 真实 0 null 不被串列。
    该文件写 2 个 row group，覆盖跨 row group 累加。
    """
    root = tmp_path / "ds"
    path = _write_data(root, _nested_table(N), row_group_size=5)
    pf = pq.ParquetFile(path)
    assert pf.metadata.num_row_groups >= 2, "测试前提：需要多 row group"

    got = DatasetView(root).column_null_counts()

    for name in pf.schema_arrow.names:
        expected = int(pf.read(columns=[name]).column(name).null_count)
        assert name in got, f"顶层列 {name!r} 缺失"
        assert got[name][0] == expected, (
            f"{name}: column_null_counts={got[name][0]} != 物化真实 null={expected}")
        assert got[name][1] == pf.metadata.num_rows, f"{name}: total_rows 口径变化"
        rate = got[name][0] / got[name][1]
        assert rate <= 1.0, f"{name}: rate={rate} > 1.0（叶子级 null 被当行级）"

    # 用户实测的串列点：episode_index 真实 0 null
    assert got["episode_index"][0] == 0
    # fixed_size_list 内部 null 不是顶层行 null
    assert got["observation.state"][0] == 0
    assert got["action"][0] == 0


# ---------------------------------------------------------------------------
# AC-3：statistics 快路径与回退
# ---------------------------------------------------------------------------


def test_scalar_stats_available_does_not_materialize(tmp_path: Path, monkeypatch):
    """statistics 可用时，标量列不触发 pf.read。"""
    root = tmp_path / "ds"
    _write_data(root, pa.table({
        "episode_index": pa.array([0] * N, type=pa.int64()),
        "frame_index": pa.array(list(range(N)), type=pa.int64()),
        "timestamp": pa.array([i / 30 for i in range(N)], type=pa.float64()),
    }), statistics=True)

    original = pq.ParquetFile.read
    calls = []

    def spy(self, *args, **kwargs):
        calls.append((args, kwargs))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(pq.ParquetFile, "read", spy)
    got = DatasetView(root).column_null_counts()

    assert calls == [], f"statistics 可用时不应物化，但 pf.read 被调用 {len(calls)} 次"
    assert all(v[0] == 0 for v in got.values())


def test_scalar_stats_none_falls_back_to_materialize(tmp_path: Path, monkeypatch):
    """statistics 的 null_count 不可用（write_statistics=False）时回退物化且精确。"""
    root = tmp_path / "ds"
    frame_index = pa.array([1, None, 3, 4, None, 6, 7, 8, None, 10], type=pa.int64())
    path = _write_data(root, pa.table({
        "episode_index": pa.array([0] * N, type=pa.int64()),
        "frame_index": frame_index,
    }), statistics=False)
    pf = pq.ParquetFile(path)
    assert pf.metadata.row_group(0).column(0).statistics is None, "测试前提：无 statistics"

    original = pq.ParquetFile.read
    calls = []

    def spy(self, *args, **kwargs):
        calls.append(kwargs.get("columns"))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(pq.ParquetFile, "read", spy)
    got = DatasetView(root).column_null_counts()

    assert got["frame_index"][0] == 3, "回退物化应得到真实 3 个 null"
    assert any("frame_index" in (c or []) for c in calls), (
        "statistics=None 的标量列应回退 pf.read 物化")


def test_dotted_scalar_name_uses_exact_match(tmp_path: Path):
    """带点号的顶层标量名必须按 path_in_schema 精确匹配，不得 split('.')[0]。"""
    root = tmp_path / "ds"
    _write_data(root, pa.table({
        "observation.state": pa.array([1.0, None, 3.0, None, 5.0], type=pa.float64()),
        "episode_index": pa.array([0] * 5, type=pa.int64()),
    }))
    got = DatasetView(root).column_null_counts()
    assert got["observation.state"][0] == 2
    assert "observation" not in got, "不得把带点号顶层名切成前缀键"


# ---------------------------------------------------------------------------
# AC-4：判定层 6.2.2.1 a/b 全 0-null → 0.0 / PASS，JSON 与 text 一致
# ---------------------------------------------------------------------------


def test_nested_all_zero_null_conformance_6221ab(tmp_path: Path):
    ds = _write_full_nested_dataset(tmp_path / "ds", N)
    result = run_conformance(ds, options=ConformOptions(video="off"))

    a = _item(result, "core_field_missing_rate")
    b = _item(result, "general_field_missing_rate")
    assert a.value == pytest.approx(0.0), f"6.2.2.1 a value={a.value}"
    assert a.verdict == Verdict.PASS
    assert b.value == pytest.approx(0.0), f"6.2.2.1 b value={b.value}"
    assert b.verdict == Verdict.PASS

    # 报告 JSON 与 text 的 value 一致
    node = build_conformance_node(result)
    node_vals = {it["metric"]: it["value"] for it in node["items"]}
    assert node_vals["core_field_missing_rate"] == a.value
    assert node_vals["general_field_missing_rate"] == b.value
    text = render_conformance_markdown(result)
    assert "`core_field_missing_rate`" in text
    assert "`general_field_missing_rate`" in text
