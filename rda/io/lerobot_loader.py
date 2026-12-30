"""LeRobot dataset loader.

Loads datasets stored in the LeRobot format and converts them to the
canonical RDA :class:`EpisodeData` / :class:`DatasetInfo` representation.

Two entry points are provided:

- :func:`load_lerobot_dataset` — loads dataset-level metadata only
  (fast, for summary / overview).
- :func:`iter_episodes` — streams episodes one at a time as
  :class:`EpisodeData` objects (memory-efficient for large datasets).

Supports both lerobot v0.5.x (``from lerobot import LeRobotDataset``)
and v0.6.0+ (``from lerobot.datasets.lerobot_dataset import LeRobotDataset``).
Falls back to direct parquet file reading when the lerobot package is not
installed or when the API fails.

Direct parquet reading supports two format versions:

- **v3.0** — ``meta/episodes/chunk-XXX/file-XXX.parquet`` for episode
  metadata, and ``data/chunk-XXX/file-XXX.parquet`` for frame data
  (multiple episodes per file).
- **v2.1** — ``meta/episodes.jsonl`` (single JSONL file) for episode
  metadata, and ``data/chunk-XXX/episode_XXXXXX.parquet`` for frame data
  (one episode per file).

The format is auto-detected from ``meta/info.json`` (``codebase_version``
field) or from the presence of ``meta/episodes.jsonl``.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

import numpy as np

from rda.io.schema import DatasetInfo, EpisodeData


# ---------------------------------------------------------------------------
# Action field name aliases
# ---------------------------------------------------------------------------
# Some datasets use non-standard column names for action data. This mapping
# normalises them so downstream code can always rely on a single key.
# Keys are lower-cased for case-insensitive matching.

_ACTION_FIELD_ALIASES: Dict[str, str] = {
    "actions": "action",          # plural form (e.g. robomme)
    "end_pose": "end_pose",       # umi_cup_in_the_wild — kept as sub-key
    "start_pos": "start_pos",     # umi_cup_in_the_wild — kept as sub-key
    "gripper_width": "gripper_width",  # umi_cup_in_the_wild — kept as sub-key
}

# Top-level aliases: when a feature/column matches one of these names exactly,
# treat it as if it were "action" (single-array shorthand).
_TOP_LEVEL_ACTION_ALIASES: Dict[str, str] = {
    "actions": "action",
}


def _is_action_key(key: str) -> bool:
    """Return True if *key* should be treated as an action field."""
    lower = key.lower()
    if lower == "action" or lower.startswith("action."):
        return True
    if lower in _TOP_LEVEL_ACTION_ALIASES:
        return True
    if lower in _ACTION_FIELD_ALIASES:
        return True
    return False


def _to_action_key(key: str) -> str:
    """Normalise an action column/feature name to its canonical sub-key.

    - ``"action"`` → ``"action"``
    - ``"actions"`` → ``"action"`` (top-level alias)
    - ``"action.foo"`` → ``"foo"``
    - ``"end_pose"`` → ``"end_pose"`` (kept as-is under the action dict)
    """
    lower = key.lower()
    # Top-level alias → canonical name
    if lower in _TOP_LEVEL_ACTION_ALIASES:
        return _TOP_LEVEL_ACTION_ALIASES[lower]
    # Dotted sub-key
    if lower.startswith("action."):
        return key.split(".", 1)[1]
    # Named alias (end_pose, start_pos, gripper_width, etc.)
    if lower in _ACTION_FIELD_ALIASES:
        return _ACTION_FIELD_ALIASES[lower]
    # Plain "action"
    if lower == "action":
        return key
    return key


def _detect_format_version(dataset_path: Path) -> str:
    """Auto-detect the LeRobot dataset format version.

    Detection order:

    1. If ``meta/info.json`` exists and contains ``codebase_version``,
        return the declared version **as-is** (normalized to a leading
        ``v``), so reports record what the dataset actually declares
        (e.g. ``v2.0`` stays ``v2.0``, not silently folded into v2.1).
    2. Otherwise, if ``meta/episodes.jsonl`` exists, infer v2.1.
    3. Otherwise, if ``meta/episodes/`` directory exists, infer v3.0.
    4. Otherwise, default to "v3.0" (let existing code raise its
        own descriptive error).

    Args:
        dataset_path: Root path of the LeRobot dataset.

    Returns:
        Version string: e.g. ``"v2.0"``, ``"v2.1"`` or ``"v3.0"``.
        Callers treat any ``v2.*`` as the v2.x layout family.
    """
    info_path = dataset_path / "meta" / "info.json"
    if info_path.exists():
        try:
            with open(info_path) as f:
                info = json.load(f)
            version = info.get("codebase_version", "")
            if version:
                normalized = version if version.startswith("v") else "v" + version
                if normalized.startswith("v2") or normalized.startswith("v3"):
                    return normalized
        except (json.JSONDecodeError, OSError):
            pass

    # Fallback: structural detection
    if (dataset_path / "meta" / "episodes.jsonl").exists():
        return "v2.1"
    if (dataset_path / "meta" / "episodes").is_dir():
        return "v3.0"

    # Default — let downstream code raise its own error
    return "v3.0"


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _load_info_json(dataset_path: Path) -> dict:
    """Load meta/info.json from a LeRobot dataset directory."""
    info_path = dataset_path / "meta" / "info.json"
    if not info_path.exists():
        raise FileNotFoundError(
            f"meta/info.json not found in {dataset_path}. "
            "Is this a valid LeRobot dataset directory?"
        )
    with open(info_path) as f:
        return json.load(f)



def _extract_video_features_for_v21(info: dict, ep_index: int) -> Dict[str, Dict[str, Any]]:
    """Extract video feature references for v2.1 format datasets.

    v2.1 stores videos at ``videos/chunk-XXX/<feature>/episode_XXXXXX.mp4``.
    This helper constructs the video_features dict from info.json features,
    computing the episode_chunk from chunks_size and episode_index.
    """
    features = info.get("features", {})
    chunks_size = info.get("chunks_size", 1000)
    episode_chunk = ep_index // chunks_size if chunks_size else 0

    video_features = {}
    for key, spec in features.items():
        if not isinstance(spec, dict):
            continue
        if spec.get("dtype") != "video":
            continue
        video_features[key] = {
            "chunk_index": episode_chunk,
            "file_index": ep_index,
            "episode_index": ep_index,
            "v21_format": True,
        }
    return video_features


def _extract_video_features_from_info(info: dict) -> Dict[str, Dict[str, Any]]:
    """Extract video feature definitions from info.json features dict."""
    features = info.get("features", {})
    video_features = {}
    for key, spec in features.items():
        if not isinstance(spec, dict):
            continue
        if spec.get("dtype") == "video":
            video_features[key] = {"dtype": "video", "shape": spec.get("shape")}
    return video_features


def _extract_joint_limits_from_info(info):
    """Extract joint_limits from info.json features if available."""
    features = info.get("features", {})
    limits = {}
    for key, spec in features.items():
        if not isinstance(spec, dict):
            continue
        if "joint_limits" in spec:
            raw = spec["joint_limits"]
            # Normalize to {dim_index: {"low": val, "high": val}}
            if isinstance(raw, dict) and "low" in raw and "high" in raw:
                low_list = raw["low"]
                high_list = raw["high"]
                for dim_idx, (lo, hi) in enumerate(zip(low_list, high_list)):
                    limits[f"{key}.{dim_idx}"] = {"low": lo, "high": hi}
            elif isinstance(raw, list):
                for dim_idx, item in enumerate(raw):
                    if isinstance(item, (list, tuple)) and len(item) >= 2:
                        limits[f"{key}.{dim_idx}"] = {"low": item[0], "high": item[1]}
    return limits if limits else None


def _extract_declared_features_from_info(info):
    """Extract declared feature shapes from info.json."""
    features = info.get("features", {})
    declared = {}
    for key, spec in features.items():
        if not isinstance(spec, dict):
            continue
        if "shape" in spec:
            declared[key] = {"shape": spec["shape"], "dtype": spec.get("dtype", "")}
    return declared if declared else None


def _infer_action_unit(info: dict, action_sample: Optional[np.ndarray] = None) -> str:
    """Infer the physical unit type of action data.

    Priority order:
      1. Explicit declaration in ``meta/info.json`` features.action.action_unit.
      2. Feature naming suffix (e.g. .pos/.deg → degrees, .rad → radians).
      3. Value-range statistics from a sampled action array.
      4. Multi-signal disagreement → "mixed".
      5. No signal at all → "unknown".

    Args:
        info: Parsed ``meta/info.json`` dict.
        action_sample: Optional 2-D numpy array (frames × dims) of action
            values used for value-range inference.  May be ``None`` when
            no action data is available.

    Returns:
        One of ``"degrees"``, ``"radians"``, ``"normalized"``,
        ``"raw_steps"``, ``"mixed"``, or ``"unknown"``.
    """
    # --- Priority 1: explicit declaration ---
    features = info.get("features", {})
    for key, spec in features.items():
        if not isinstance(spec, dict):
            continue
        if _is_action_key(key):
            explicit = spec.get("action_unit")
            if explicit and isinstance(explicit, str):
                return explicit

    # --- Priority 2: feature naming suffix ---
    _SUFFIX_MAP = {
        ".pos": "degrees", ".deg": "degrees", ".degree": "degrees",
        ".degrees": "degrees",
        ".rad": "radians", ".radians": "radians",
        ".norm": "normalized", ".normalized": "normalized",
        ".step": "raw_steps", ".raw": "raw_steps",
    }
    suffix_label: Optional[str] = None
    for key in features:
        if _is_action_key(key):
            lower_key = key.lower()
            for suffix, label in _SUFFIX_MAP.items():
                if lower_key.endswith(suffix):
                    suffix_label = label
                    break
            if suffix_label is not None:
                break

    # --- Priority 3: value-range statistics (global conditions) ---
    range_label: Optional[str] = None
    if action_sample is not None and action_sample.size > 0:
        try:
            sample = np.asarray(action_sample, dtype=np.float64)
            if sample.ndim == 1:
                sample = sample.reshape(-1, 1)
            finite_sample = sample[np.isfinite(sample)]
            if finite_sample.size > 0:
                col_min = np.nanmin(sample, axis=0)
                col_max = np.nanmax(sample, axis=0)
                global_min = float(np.nanmin(col_min))
                global_max = float(np.nanmax(col_max))
                abs_max = float(np.nanmax(np.abs(finite_sample)))

                # Global conditions checked in priority order
                if global_max <= 1.01 and global_min >= -1.01:
                    range_label = "normalized"
                elif abs_max > 360 and global_max > 2000:
                    range_label = "raw_steps"
                elif global_max > 6.3 and global_max <= 200:
                    range_label = "degrees"
                elif global_max <= 6.5:
                    range_label = "radians"
                else:
                    range_label = "unknown"
        except (ValueError, TypeError):
            pass  # Defensive: non-numeric data → skip range inference

    # --- Combine signals ---
    sources = [s for s in [suffix_label, range_label] if s is not None]
    if not sources:
        return "unknown"
    unique = set(sources)
    if len(unique) == 1:
        return unique.pop()
    # Disagreement between suffix and range → mixed
    return "mixed"


def _get_feature_keys(info: dict) -> tuple:
    """Extract modality and action keys from info.json features dict."""
    features = info.get("features", {})
    modalities = []
    action_keys = []
    for key in features:
        if key.startswith("observation."):
            clean = key.replace("observation.", "", 1)
            modalities.append(clean)
        elif _is_action_key(key):
            clean = _to_action_key(key)
            action_keys.append(clean)
    return modalities, action_keys


def _extract_episode_from_dataframe(
    ep_df,
    ep_index: int,
    fps: int,
    format_version: str,
) -> EpisodeData:
    """Build an :class:`EpisodeData` from a per-episode DataFrame.

    Shared by both v2.1 and v3.0 direct-parquet loaders so that column
    extraction logic stays consistent.

    Args:
        ep_df: Pandas DataFrame containing rows for one episode.
        ep_index: Episode index.
        fps: Frames per second (used as fallback when ``timestamp``
            column is missing).
        format_version: Dataset format version string for metadata.

    Returns:
        EpisodeData populated from the DataFrame.
    """
    num_frames = len(ep_df)

    # Timestamps
    if "timestamp" in ep_df.columns:
        timestamps = ep_df["timestamp"].values.astype(np.float64)
        # Flatten if stored as arrays
        if timestamps.ndim > 1:
            timestamps = timestamps.squeeze(-1)
    else:
        timestamps = np.arange(num_frames, dtype=np.float64) / float(fps)

    # Observations
    observation: Dict[str, np.ndarray] = {}
    for key in ep_df.columns:
        if key.startswith("observation."):
            clean_key = key.replace("observation.", "", 1)
            vals = np.array(ep_df[key].tolist())
            observation[clean_key] = vals

    # Actions
    action: Dict[str, np.ndarray] = {}
    if "action" in ep_df.columns:
        action_vals = np.array(ep_df["action"].tolist())
        action["action"] = action_vals
    else:
        for key in ep_df.columns:
            if _is_action_key(key):
                clean_key = _to_action_key(key)
                action[clean_key] = np.array(ep_df[key].tolist())

    # Reward
    reward = None
    if "next.reward" in ep_df.columns:
        r = ep_df["next.reward"].values.astype(np.float32)
        if r.ndim > 1:
            r = r.squeeze(-1)
        reward = r

    # Done
    done = None
    if "next.done" in ep_df.columns:
        d = ep_df["next.done"].values.astype(np.bool_)
        if d.ndim > 1:
            d = d.squeeze(-1)
        done = d

    # Task identity: a per-frame task_index column (LeRobot v3.0) maps this
    # episode to a task. Take the majority value across the episode's frames
    # (they should be homogeneous; majority vote tolerates rare label noise).
    task_index = None
    if "task_index" in ep_df.columns:
        values = ep_df["task_index"].dropna().astype(int).tolist()
        if values:
            import collections

            task_index = collections.Counter(values).most_common(1)[0][0]

    meta = {"source": "lerobot", "format_version": format_version}
    if task_index is not None:
        meta["task_index"] = task_index

    return EpisodeData(
        episode_index=ep_index,
        num_frames=num_frames,
        timestamps=timestamps,
        observation=observation,
        action=action,
        reward=reward,
        done=done,
        meta=meta,
    )


def _try_lerobot_import():
    """Try importing LeRobotDataset with compatibility for old/new paths.

    Returns a tuple ``(dataset_class_or_None, reason)``:

    - Success:            ``(cls, None)``
    - Not installed:      ``(None, "not_installed")``
    - Installed but its import fails (e.g. the optional ``datasets``
      dependency is missing): ``(None, <the ImportError message>)``

    The reason lets callers distinguish "lerobot is not installed" from
    "lerobot is installed but broken" — previously both surfaced as the
    misleading "lerobot package is not installed" hint.
    """
    last_error: Optional[ImportError] = None
    for module_path in ("lerobot.datasets.lerobot_dataset", "lerobot"):
        try:
            import importlib

            mod = importlib.import_module(module_path)
            cls = getattr(mod, "LeRobotDataset", None)
            if cls is not None:
                return cls, None
        except ImportError as e:
            last_error = e

    if last_error is not None:
        return None, str(last_error)
    return None, "not_installed"


# Reason string used to flag a missing pandas/pyarrow in the direct-parquet
# path, so callers surface the correct install hint instead of the
# misleading "pip install lerobot" one (v0.6.0).
_MISSING_PARQUET_DEPS = (
    "Direct parquet reading requires pandas and pyarrow. "
    'Install them with: pip install "robot-data-audit[parquet]" '
    "(or: pip install pandas pyarrow)"
)


# ---------------------------------------------------------------------------
# Controlled degradation for tail-truncated parquet files
# ---------------------------------------------------------------------------
# Real pyarrow/pandas behaviour (measured on real LeRobot-style parquet,
# pyarrow 25.0.1): ANY byte truncation of the tail destroys the trailing
# "PAR1" footer marker, so pq.ParquetFile / pd.read_parquet fail with
# ArrowInvalid("Parquet magic bytes not found in footer"). However, the
# Thrift Compact FileMetaData is written before the trailing 8 bytes, so a
# prefix containing the schema and the first N complete RowGroup metadata
# structures frequently survives in the truncated tail.
#
# The recovery below parses only that surviving *metadata prefix* using a
# minimal Thrift Compact reader, rebuilds a valid footer for the complete
# RowGroups, and lets pyarrow decode the original, unmodified data pages.
# No frame values are synthesized or inferred: whatever pyarrow can decode
# from intact RowGroups is a genuine prefix of the recorded episode.

_TRUNCATION_REASON_CODE = "PARQUET_TAIL_TRUNCATION"


class _ThriftCompactReader:
    """Minimal Thrift Compact Protocol walker for Parquet FileMetaData."""

    def __init__(self, buf: bytes, pos: int = 0) -> None:
        self.b = buf
        self.pos = pos

    def uvarint(self) -> int:
        value = 0
        shift = 0
        while True:
            if self.pos >= len(self.b):
                raise EOFError("varint past end")
            byte = self.b[self.pos]
            self.pos += 1
            value |= (byte & 0x7F) << shift
            if not (byte & 0x80):
                return value
            shift += 7
            if shift > 70:
                raise ValueError("varint too long")

    def _raw_uvarint(self) -> bytes:
        start = self.pos
        self.uvarint()
        return self.b[start:self.pos]

    def field_header(self):
        """Return (compact_type, field_id_delta, raw_header_bytes)."""
        if self.pos >= len(self.b):
            raise EOFError("field header past end")
        b = self.b[self.pos]
        self.pos += 1
        if b == 0:
            return 0, 0, b"\x00"  # STOP
        delta = b >> 4
        ctype = b & 0x0F
        raw = bytes([b])
        if delta == 0:
            rb = self._raw_uvarint()
            n = 0
            shift = 0
            for x in rb:
                n |= (x & 0x7F) << shift
                shift += 7
            delta = (n >> 1) ^ -(n & 1)  # zigzag
            raw += rb
        return ctype, delta, raw

    def skip_value(self, ctype: int) -> None:
        if ctype in (1, 2):  # BOOLEAN_TRUE / BOOLEAN_FALSE (in header)
            return
        if ctype == 3:  # BYTE
            self.pos += 1
        elif ctype in (4, 5, 6):  # I16 / I32 / I64 (zigzag varint)
            self.uvarint()
        elif ctype == 7:  # DOUBLE
            self.pos += 8
        elif ctype == 8:  # BINARY
            n = self.uvarint()
            self.pos += n
        elif ctype in (9, 10):  # LIST / SET
            h = self.b[self.pos]
            self.pos += 1
            size = h >> 4
            etype = h & 0x0F
            if size == 15:
                size = self.uvarint()
            for _ in range(min(size, 100000)):
                self.skip_value(etype)
        elif ctype == 11:  # MAP
            h = self.b[self.pos]
            self.pos += 1
            size = h >> 4
            if size == 15:
                size = self.uvarint()
            ktype = self.b[self.pos] >> 4
            vtype = self.b[self.pos] & 0x0F
            self.pos += 1
            for _ in range(min(size, 100000)):
                self.skip_value(ktype)
                self.skip_value(vtype)
        elif ctype == 12:  # STRUCT
            cid = 0
            while self.pos < len(self.b):
                ht, hd, _ = self.field_header()
                if hd == 0:
                    return
                cid += hd
                self.skip_value(ht)
            raise EOFError("unterminated struct")
        else:
            raise ValueError(f"unknown compact type {ctype}")

    def struct_fields(self):
        """Parse top-level fields, keeping the last partial field if truncated."""
        out = []
        cid = 0
        while self.pos < len(self.b):
            start = self.pos
            try:
                ctype, delta, raw = self.field_header()
            except (EOFError, ValueError):
                return out
            if delta == 0:
                return out
            fid = cid + delta
            cid = fid
            vs = self.pos
            try:
                self.skip_value(ctype)
                complete = True
            except (EOFError, IndexError, ValueError):
                complete = False
            out.append((fid, ctype, self.b[start:self.pos], vs, complete))
            if not complete:
                return out
        return out


def _enc_uvarint(value: int) -> bytes:
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        out.append(byte | (0x80 if value else 0))
        if not value:
            break
    return bytes(out)


def _parse_truncated_parquet_footer(raw: bytes):
    """Recover FileMetaData prefix + complete RowGroup slices from raw bytes.

    Returns ``(footer_start, ver_field, schema_field, declared_rows,
    declared_row_groups, row_group_slices)`` or ``None`` when no valid
    FileMetaData prefix can be located (e.g. footer fully overwritten or
    truncation before the footer start).
    """
    if not raw.startswith(b"PAR1"):
        return None
    # FileMetaData begins with field 1 (version, I32 zigzag 1 or 2) followed
    # by field 2 (schema, LIST<SchemaElement> with delta=1, type=9).
    pos = 0
    candidates = []
    while True:
        i = raw.find(b"\x15", pos)
        if i < 0:
            break
        pos = i + 1
        if i + 4 > len(raw) or raw[i + 1] not in (0x02, 0x04):
            continue
        if raw[i + 2] != 0x19 or (raw[i + 3] & 0x0F) != 12:
            continue
        fields = _ThriftCompactReader(raw, i).struct_fields()
        by_id = {f[0]: f for f in fields}
        if 1 in by_id and 2 in by_id and 3 in by_id and 4 in by_id:
            candidates.append((i, by_id))
    if not candidates:
        return None

    footer_start, by_id = candidates[-1]
    if not (by_id[1][4] and by_id[2][4] and by_id[3][4]):
        return None
    declared_rows = _ThriftCompactReader(raw, by_id[3][3]).uvarint()
    _, list_type, _, list_vs, _ = by_id[4]
    if list_type not in (9, 10):
        return None
    lc = _ThriftCompactReader(raw, list_vs)
    h = raw[lc.pos]
    lc.pos += 1
    size = h >> 4
    etype = h & 0x0F
    if size == 15:
        size = lc.uvarint()
    if etype != 12:
        return None

    row_groups = []
    for _ in range(min(size, 100000)):
        st = lc.pos
        cc = _ThriftCompactReader(raw, st)
        cid = 0
        ok = False
        while cc.pos < len(raw):
            try:
                ht, hd, _ = cc.field_header()
                if hd == 0:
                    ok = True
                    break
                cid += hd
                cc.skip_value(ht)
            except (EOFError, IndexError, ValueError):
                break
        if not ok:
            break
        row_groups.append(raw[st:cc.pos])
        lc.pos = cc.pos
    return (
        footer_start,
        by_id[1][2],
        by_id[2][2],
        declared_rows,
        size,
        row_groups,
    )


def _repair_parquet_with_row_groups(
    raw: bytes,
    footer_start: int,
    ver_field: bytes,
    schema_field: bytes,
    row_groups: list,
    keep: int,
) -> bytes:
    """Assemble a valid parquet byte buffer from the first ``keep`` RowGroups."""
    selected = row_groups[:keep]
    n = len(selected)
    list_header = (
        bytes([(n << 4) | 12]) if n < 15 else bytes([0xFC]) + _enc_uvarint(n)
    )
    total_rows = 0
    for rg in selected:
        for fid, ctype, _raw, vs, complete in _ThriftCompactReader(rg).struct_fields():
            if fid == 3 and complete:
                total_rows += _ThriftCompactReader(rg, vs).uvarint()
    # Compact field 3 (I64) has delta=1 from field 2 → 0x16;
    # field 4 (LIST) has delta=1 from field 3 → 0x19.
    meta = (
        ver_field
        + schema_field
        + bytes([0x16]) + _enc_uvarint(total_rows << 1)
        + bytes([0x19]) + list_header + b"".join(selected)
        + b"\x00"
    )
    return raw[:footer_start] + meta + len(meta).to_bytes(4, "little") + b"PAR1"


def _read_parquet_with_truncation_recovery(parquet_path, columns=None):
    """Read a parquet file, degrading gracefully on tail truncation.

    Returns ``(DataFrame, truncation_info_or_None)``. ``truncation_info`` is
    a dict with ``reason_code = PARQUET_TAIL_TRUNCATION``, declared/recovered
    row counts and recovery method whenever the normal read failed and a
    genuine prefix could be recovered (or 0 rows when fully truncated).
    """
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = Path(parquet_path)
    try:
        df = pd.read_parquet(path, columns=columns) if columns else pd.read_parquet(path)
        return df, None
    except Exception as exc:
        if columns is None:
            # Ensure we report only genuine parquet/truncation failures.
            pass
        raw = path.read_bytes()
        if not raw.startswith(b"PAR1"):
            raise
        parsed = _parse_truncated_parquet_footer(raw)
        original_error = f"{type(exc).__name__}: {exc}"
        if parsed is None:
            return pd.DataFrame(), {
                "reason_code": _TRUNCATION_REASON_CODE,
                "footer_damaged": True,
                "declared_rows_in_footer": None,
                "declared_row_groups": None,
                "recovered_row_groups": 0,
                "recovered_rows": 0,
                "recovery_method": "none_footer_metadata_unrecoverable",
                "source_file": path.name,
                "original_error": original_error,
            }
        (footer_start, ver_field, schema_field, declared_rows,
         declared_row_groups, row_groups) = parsed
        df = pd.DataFrame()
        recovered_rows = 0
        recovered_rgs = 0
        method = "thrift_compact_footer_prefix_repair"
        for keep in range(len(row_groups), 0, -1):
            repaired = _repair_parquet_with_row_groups(
                raw, footer_start, ver_field, schema_field, row_groups, keep
            )
            try:
                pf = pq.ParquetFile(pa.BufferReader(repaired))
                available = set(pf.schema_arrow.names)
                sel = [c for c in columns if c in available] if columns else None
                table = pf.read(columns=sel)
                candidate = table.to_pandas()
                if len(candidate) > 0:
                    df = candidate
                    recovered_rows = len(candidate)
                    recovered_rgs = keep
                    break
            except Exception:
                continue
        else:
            method = "none_no_complete_row_group_decodable"
        return df, {
            "reason_code": _TRUNCATION_REASON_CODE,
            "footer_damaged": True,
            "declared_rows_in_footer": int(declared_rows),
            "declared_row_groups": int(declared_row_groups),
            "recovered_row_groups": int(recovered_rgs),
            "recovered_rows": int(recovered_rows),
            "recovery_method": method,
            "source_file": path.name,
            "original_error": original_error,
        }


# ---------------------------------------------------------------------------
# v3.0 format helpers (original logic, preserved)
# ---------------------------------------------------------------------------


def _load_episode_metadata_v30(dataset_path: Path):
    """Load all episode metadata parquet files into a single DataFrame.

    LeRobot v3.0 format: ``meta/episodes/chunk-XXX/file-XXX.parquet``.

    Returns a pandas DataFrame with one row per episode, containing columns
    like ``episode_index``, ``length``, ``data/chunk_index``,
    ``data/file_index``, ``dataset_from_index``, ``dataset_to_index``, etc.
    """
    try:
        import pandas as pd
    except ImportError:
        raise ImportError(_MISSING_PARQUET_DEPS) from None

    ep_dir = dataset_path / "meta" / "episodes"
    if not ep_dir.exists():
        raise FileNotFoundError(
            f"meta/episodes/ directory not found in {dataset_path}. "
            "Is this a valid LeRobot v3.0 dataset directory?"
        )

    frames = []
    for chunk_dir in sorted(ep_dir.glob("chunk-*")):
        for fp in sorted(chunk_dir.glob("file-*.parquet")):
            frames.append(pd.read_parquet(fp))

    if not frames:
        raise FileNotFoundError(
            f"No episode parquet files found in {ep_dir}."
        )

    return pd.concat(frames, ignore_index=True)


@lru_cache(maxsize=8)
def _load_tasks_parquet_v30(dataset_path: Path) -> Dict[int, str]:
    """Load the ``task_index -> description`` mapping from ``meta/tasks.parquet``.

    LeRobot v3.0 multi-task datasets store task identity in
    ``meta/tasks.parquet``: one row per task, linking the integer
    ``task_index`` (also present per-frame in ``data/*.parquet``) to a
    human-readable task description.

    Two common layouts are supported:
      1. index = description, single column ``task_index`` (e.g. libero_10);
      2. columns ``task_index`` + ``task``/``task_description``.

    Returns:
        Dict mapping ``task_index`` (int) to description (str). Empty if the
        file is absent or unparseable.
    """
    try:
        import pandas as pd
    except ImportError:
        raise ImportError(_MISSING_PARQUET_DEPS) from None

    tasks_path = dataset_path / "meta" / "tasks.parquet"
    if not tasks_path.exists():
        return {}

    try:
        df = pd.read_parquet(tasks_path)
    except (OSError, ValueError):
        return {}

    if "task_index" not in df.columns:
        return {}

    mapping: Dict[int, str] = {}
    for row_idx, row in df.iterrows():
        try:
            task_index = int(row["task_index"])
        except (TypeError, ValueError):
            continue

        # Prefer an explicit description column; fall back to the row index
        # (used by layouts where the description is the DataFrame index).
        description = None
        for cand in ("task", "task_description", "description"):
            if cand in df.columns:
                description = row[cand]
                break
        if description is None:
            description = row_idx

        mapping[task_index] = str(description)

    return mapping


def _load_tasks_jsonl_v21(dataset_path: Path) -> Dict[int, str]:
    """Load task descriptions from ``meta/tasks.jsonl`` (v2.x format).

    Each line is a JSON object mapping one task index to its description::

        {"task_index": 0, "task": "pick up the red block"}

    This is the v2.x counterpart of ``meta/tasks.parquet`` (v3.0). Returns
    an empty mapping if the file is absent or unparseable.
    """
    tasks_path = dataset_path / "meta" / "tasks.jsonl"
    if not tasks_path.exists():
        return {}

    mapping: Dict[int, str] = {}
    try:
        with open(tasks_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(record, dict):
                    continue
                try:
                    task_index = int(record["task_index"])
                except (KeyError, TypeError, ValueError):
                    continue
                task = record.get("task")
                if task is not None:
                    mapping[task_index] = str(task)
    except OSError:
        return {}
    return mapping


# Backwards-compatible alias
_load_episode_metadata = _load_episode_metadata_v30


@lru_cache(maxsize=8)
def _build_episode_file_index_v30(dataset_path: str) -> Dict[int, Path]:
    """Build a cached ``episode_index`` -> data parquet path index.

    The v3.0 metadata normally points to the right file, but some local
    datasets have stale ``data/file_index`` values.  Only the small
    ``episode_index`` column is read while building this fallback index, so
    image/video columns are not loaded during the scan.
    """
    try:
        import pyarrow.parquet as pq
    except ImportError:
        raise ImportError(_MISSING_PARQUET_DEPS) from None

    data_dir = Path(dataset_path) / "data"
    if not data_dir.exists():
        return {}

    index: Dict[int, Path] = {}
    for chunk_dir in sorted(data_dir.glob("chunk-*")):
        for parquet_path in sorted(chunk_dir.glob("*.parquet")):
            try:
                # Use the truncation-tolerant read so partially truncated
                # files still index their recoverable episodes.
                df, _info = _read_v30_fallback_file_with_status(str(parquet_path))
                if "episode_index" not in df.columns:
                    continue
                for value in set(df["episode_index"].dropna().tolist()):
                    index.setdefault(int(value), parquet_path)
            except (OSError, ValueError, KeyError, ImportError):
                continue
    return index


@lru_cache(maxsize=8)
def _read_v30_fallback_file_with_status(parquet_path: str):
    """Read one v3.0 fallback file and return ``(DataFrame, truncation_info)``.

    Fallback reads are used after the metadata mapping has already failed,
    which is the audit path.  Keep timestamps, actions, numeric observations,
    reward, and done while avoiding the large camera/video columns.  On tail
    truncation the recovered prefix and its real fault metadata are returned
    instead of losing the entire file.
    """
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError:
        raise ImportError(_MISSING_PARQUET_DEPS) from None

    path = Path(parquet_path)
    try:
        schema = pq.ParquetFile(path).schema_arrow
    except Exception as exc:
        # Footer destroyed: scan the raw file for a surviving FileMetaData
        # prefix and decode complete row groups with pyarrow.
        raw = path.read_bytes()
        parsed = _parse_truncated_parquet_footer(raw)
        if parsed is None:
            return _read_parquet_with_truncation_recovery(path, columns=None)
        _fs, _ver, _schema_raw, _decl_rows, _decl_rgs, rgs = parsed
        if not rgs:
            return _read_parquet_with_truncation_recovery(path, columns=None)
        repaired = _repair_parquet_with_row_groups(
            raw, parsed[0], parsed[1], parsed[2], rgs, len(rgs)
        )
        schema = pq.ParquetFile(pa.BufferReader(repaired)).schema_arrow

    columns = []
    for field in schema:
        name = field.name
        lower_name = name.lower()
        if name == "episode_index":
            columns.append(name)
        elif name == "task_index":
            columns.append(name)
        elif name in {"timestamp", "action", "next.reward", "next.done"}:
            columns.append(name)
        elif name.startswith("action."):
            columns.append(name)
        elif lower_name in _ACTION_FIELD_ALIASES:
            # Alternative action column names (e.g. "actions", "end_pose")
            columns.append(name)
        elif name.startswith("observation.") and not any(
            token in lower_name for token in ("image", "video")
        ):
            columns.append(name)

    df, info = _read_parquet_with_truncation_recovery(path, columns=columns)
    return df, info


@lru_cache(maxsize=8)
def _read_v30_fallback_file(parquet_path: str):
    """Backward-compatible DataFrame-only wrapper around the status read."""
    return _read_v30_fallback_file_with_status(parquet_path)[0]


def _attach_loader_truncation(
    episode: EpisodeData,
    ep_meta_row: dict,
    trunc_info: Optional[Dict[str, Any]],
) -> None:
    """Record declared length and any real truncation fault on EpisodeData.meta."""
    declared = None
    raw_length = ep_meta_row.get("length") if ep_meta_row is not None else None
    if raw_length is not None:
        try:
            declared = int(raw_length)
        except (TypeError, ValueError):
            declared = None
    if declared is not None:
        episode.meta["declared_length"] = declared
        episode.meta["episode_meta_length"] = declared
    elif trunc_info and trunc_info.get("declared_rows_in_footer") is not None:
        episode.meta["declared_length"] = int(trunc_info["declared_rows_in_footer"])

    if trunc_info is None:
        return
    info = dict(trunc_info)
    resolved_declared = declared
    if resolved_declared is None:
        resolved_declared = episode.meta.get("declared_length")
    recovered = int(episode.num_frames)
    info["declared_frames"] = int(resolved_declared) if resolved_declared is not None else recovered
    info["recovered_frames"] = recovered
    info["lost_frames"] = max(0, info["declared_frames"] - recovered)
    episode.meta["loader_truncation"] = info


def _read_episode_parquet_v30(
    dataset_path: Path,
    ep_meta_row: dict,
    fps: int,
) -> EpisodeData:
    """Read a single episode from its parquet file (v3.0 format).

    v3.0 stores multiple episodes per ``data/chunk-XXX/file-XXX.parquet``
    file, so we filter by ``episode_index``.

    Args:
        dataset_path: Root path of the LeRobot dataset.
        ep_meta_row: A row from the episode metadata DataFrame (as dict).
        fps: Frames per second from info.json.

    Returns:
        EpisodeData for this episode.
    """
    try:
        import pandas as pd
    except ImportError:
        raise ImportError(_MISSING_PARQUET_DEPS) from None

    chunk_idx = int(ep_meta_row["data/chunk_index"])
    file_idx = int(ep_meta_row["data/file_index"])
    ep_index = int(ep_meta_row["episode_index"])

    parquet_path = (
        dataset_path
        / "data"
        / f"chunk-{chunk_idx:03d}"
        / f"file-{file_idx:03d}.parquet"
    )

    # Keep the metadata mapping as the fast path, but use an audit projection
    # so camera/video payloads are never loaded merely to locate an episode.
    # Some datasets have stale file_index values, so an empty match triggers
    # one cached scan of the actual data files.
    trunc_info = None
    try:
        df, trunc_info = _read_v30_fallback_file_with_status(str(parquet_path))
        ep_df = df[df["episode_index"] == ep_index].reset_index(drop=True) if "episode_index" in df.columns else pd.DataFrame()
    except (FileNotFoundError, OSError, KeyError):
        ep_df = pd.DataFrame()

    if ep_df.empty:
        file_index = _build_episode_file_index_v30(str(dataset_path.resolve()))
        actual_path = file_index.get(ep_index)
        if actual_path is not None and actual_path != parquet_path:
            df, alt_info = _read_v30_fallback_file_with_status(str(actual_path))
            ep_df = df[df["episode_index"] == ep_index].reset_index(drop=True) if "episode_index" in df.columns else pd.DataFrame()
            if trunc_info is None or (alt_info and alt_info.get("recovered_rows", 0) > trunc_info.get("recovered_rows", 0)):
                trunc_info = alt_info

    episode = _extract_episode_from_dataframe(ep_df, ep_index, fps, "v3.0")
    episode.meta["dataset_root"] = str(dataset_path)
    _attach_loader_truncation(episode, ep_meta_row, trunc_info)

    # Resolve the human-readable task description for this episode's
    # task_index (if the dataset declares task identity).
    task_index = episode.meta.get("task_index")
    if task_index is not None:
        tasks = _load_tasks_parquet_v30(dataset_path)
        if task_index in tasks:
            episode.meta["task_description"] = tasks[task_index]

    # Video feature references live in the EPISODE METADATA parquet
    # (columns like ``videos/<feature>/chunk_index``), not in the data
    # parquet. Pass them through so video_frame_integrity can locate
    # and cross-check the actual MP4 files.
    video_features: Dict[str, Dict[str, Any]] = {}
    for key, value in ep_meta_row.items():
        if not key.startswith("videos/"):
            continue
        parts = key.split("/")
        if len(parts) != 3:
            continue
        feature, suffix = parts[1], parts[2]
        entry = video_features.setdefault(feature, {})
        if suffix in ("from_timestamp", "to_timestamp"):
            # Frame-span timestamps (seconds) — keep as float so
            # video_frame_integrity can derive this episode's frame count
            # inside a shared chunked MP4 via (to - from) * fps.
            try:
                entry[suffix] = float(value)
            except (TypeError, ValueError):
                entry[suffix] = value
        else:
            try:
                entry[suffix] = int(value)
            except (TypeError, ValueError):
                entry[suffix] = value
    if video_features:
        episode.meta["video_features"] = video_features
        episode.meta["fps"] = fps
        length = ep_meta_row.get("length")
        if length is not None:
            try:
                episode.meta["episode_meta_length"] = int(length)
            except (TypeError, ValueError):
                pass

    return episode


# Backwards-compatible alias
_read_episode_parquet = _read_episode_parquet_v30


# ---------------------------------------------------------------------------
# v2.1 format helpers
# ---------------------------------------------------------------------------


def _load_episode_metadata_v21(dataset_path: Path):
    """Load episode metadata from ``meta/episodes.jsonl`` (v2.1 format).

    v2.1 stores episode metadata in a single JSONL file. Each line is a
    JSON object with keys like ``episode_index``, ``length``, ``tasks``,
    ``dataset_from_index``, ``dataset_to_index``.

    Args:
        dataset_path: Root path of the LeRobot dataset.

    Returns:
        pandas DataFrame with one row per episode, containing at least
        ``episode_index`` and ``length`` columns.
    """
    try:
        import pandas as pd
    except ImportError:
        raise ImportError(_MISSING_PARQUET_DEPS) from None

    ep_path = dataset_path / "meta" / "episodes.jsonl"
    if not ep_path.exists():
        raise FileNotFoundError(
            f"meta/episodes.jsonl not found in {dataset_path}. "
            "Is this a valid LeRobot v2.1 dataset directory?"
        )

    records = []
    with open(ep_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))

    if not records:
        raise FileNotFoundError(
            f"No episode records found in {ep_path}."
        )

    return pd.DataFrame(records)


def _build_episode_file_index_v21(dataset_path: Path) -> Dict[int, Path]:
    """Build a mapping from ``episode_index`` to parquet file path (v2.1).

    Scans all ``data/chunk-XXX/episode_XXXXXX.parquet`` files and returns
    a dict keyed by integer episode index.

    Args:
        dataset_path: Root path of the LeRobot dataset.

    Returns:
        Dict mapping ``episode_index`` (int) to the parquet file Path.
    """
    data_dir = dataset_path / "data"
    if not data_dir.exists():
        raise FileNotFoundError(
            f"data/ directory not found in {dataset_path}."
        )

    index: Dict[int, Path] = {}
    for chunk_dir in sorted(data_dir.glob("chunk-*")):
        for fp in sorted(chunk_dir.glob("episode_*.parquet")):
            # Filename format: episode_XXXXXX.parquet
            stem = fp.stem  # e.g. "episode_000000"
            try:
                ep_idx = int(stem.split("_")[-1])
            except (ValueError, IndexError):
                continue
            index[ep_idx] = fp

    return index


def _read_episode_parquet_v21(
    dataset_path: Path,
    ep_meta_row: dict,
    fps: int,
    file_index: Optional[Dict[int, Path]] = None,
    format_version: str = "v2.1",
) -> EpisodeData:
    """Read a single episode from its parquet file (v2.x format).

    v2.x stores one episode per file at
    ``data/chunk-XXX/episode_XXXXXX.parquet``.

    Args:
        dataset_path: Root path of the LeRobot dataset.
        ep_meta_row: A row from the episode metadata DataFrame (as dict).
        fps: Frames per second from info.json.
        file_index: Optional pre-built mapping from episode_index to
            parquet file path. If None, the index is built by scanning
            ``data/`` on first call (cached by caller for efficiency).
        format_version: Declared dataset version (``v2.0``/``v2.1``);
            recorded verbatim in the episode metadata.

    Returns:
        EpisodeData for this episode.
    """
    try:
        import pandas as pd
    except ImportError:
        raise ImportError(_MISSING_PARQUET_DEPS) from None

    ep_index = int(ep_meta_row["episode_index"])

    if file_index is None:
        file_index = _build_episode_file_index_v21(dataset_path)

    if ep_index not in file_index:
        raise FileNotFoundError(
            f"No parquet file found for episode {ep_index} in {dataset_path / 'data'}."
        )

    parquet_path = file_index[ep_index]
    df, trunc_info = _read_parquet_with_truncation_recovery(parquet_path)

    # v2.1 files contain exactly one episode each, but filter defensively
    if "episode_index" in df.columns:
        ep_df = df[df["episode_index"] == ep_index].reset_index(drop=True)
    else:
        ep_df = df.reset_index(drop=True)

    episode = _extract_episode_from_dataframe(ep_df, ep_index, fps, format_version)
    episode.meta["dataset_root"] = str(dataset_path)
    _attach_loader_truncation(episode, ep_meta_row, trunc_info)
    return episode


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def _is_lerobot_dataset_root(dataset_path: Path) -> bool:
    """Return True if *dataset_path* looks like a LeRobot dataset root.

    A directory counts as a dataset root when ``meta/info.json`` exists
    (the canonical marker for both v2.1 and v3.0 layouts).
    """
    return dataset_path.is_dir() and (dataset_path / "meta" / "info.json").exists()


def discover_lerobot_roots(path: str) -> List[Path]:
    """Discover LeRobot dataset root(s) under *path*.

    Handles three layouts:

    1. **Direct root** — *path* itself contains ``meta/info.json``:
       returns ``[path]``.
    2. **Task-directory layout** (e.g. EgoSuite / EgoDemo-Open100K) —
       *path* is a task directory whose children are per-episode UUID
       directories, each of which is itself a complete LeRobot v3.0
       dataset root.  Returns all discovered roots sorted by name.
    3. **No dataset found** — returns an empty list.

    This removes the need to manually "flatten" an episode UUID
    directory before auditing (the 0.5.5 workflow required a copy step
    and produced confusing HF-repo-id 401 errors when skipped).
    """
    root = Path(path)
    if _is_lerobot_dataset_root(root):
        return [root]

    candidates: List[Path] = []
    if root.is_dir():
        for child in sorted(root.iterdir()):
            if child.is_dir() and _is_lerobot_dataset_root(child):
                candidates.append(child)
    return candidates


def _resolve_single_root(path: str) -> Path:
    """Resolve *path* to exactly one LeRobot dataset root.

    Raises a descriptive ``FileNotFoundError`` when no dataset root can
    be located (instead of the misleading "treated as HF repo id" 401
    error the old path produced).
    """
    roots = discover_lerobot_roots(path)
    if not roots:
        raise FileNotFoundError(
            f"No LeRobot dataset found at '{path}'. Expected a directory "
            "containing meta/info.json, or a task directory whose "
            "subdirectories are per-episode LeRobot dataset roots "
            "(e.g. EgoSuite episode-UUID layout)."
        )
    if len(roots) > 1:
        # Multi-root task directory: auditors should iterate roots.
        # For the single-root API, use the first one but tell the user.
        import warnings

        warnings.warn(
            f"Found {len(roots)} episode dataset roots under '{path}'. "
            f"Loading the first one ('{roots[0].name}') only. "
            "Use iter_lerobot_task_datasets() to iterate all of them.",
            UserWarning,
            stacklevel=3,
        )
    return roots[0]


def iter_lerobot_task_datasets(path: str) -> Iterator[str]:
    """Yield loadable dataset root paths under *path*.

    Convenience for auditing every episode directory inside a task
    directory (EgoSuite layout) one at a time.
    """
    for root in discover_lerobot_roots(path):
        yield str(root)


def load_lerobot_dataset(path: str) -> DatasetInfo:
    """Load a LeRobot dataset and return dataset-level metadata.

    This is a lightweight call that only reads metadata and the first
    episode to determine available modalities. It does not load all
    episode data into memory.

    Supports both direct parquet reading (LeRobot v2.1 and v3.0 formats)
    and the lerobot Python package (v0.5.x and v0.6.0+).

    The format version is auto-detected from ``meta/info.json``
    (``codebase_version`` field) or from structural cues.

    Args:
        path: Filesystem path to the LeRobot dataset directory, or
            a HuggingFace repository identifier (e.g.
            ``"lerobot/pusht"``).

    Returns:
        :class:`DatasetInfo` with summary metadata about the dataset,
        including ``modalities`` and ``action_keys`` derived from a
        sample episode.
    """
    dataset_path = Path(_resolve_single_root(path))

    # --- Try direct parquet reading first (fastest, no lerobot needed) ---
    if dataset_path.is_dir() and (dataset_path / "meta" / "info.json").exists():
        info = _load_info_json(dataset_path)
        num_episodes = info.get("total_episodes", 0)
        total_frames = info.get("total_frames", 0)
        fps = info.get("fps", 50)
        modalities, action_keys = _get_feature_keys(info)

        format_version = _detect_format_version(dataset_path)

        meta = {
            "format": "lerobot",
            "format_version": format_version,
            "fps": fps,
        }
        if "robot_type" in info:
            meta["robot_type"] = info["robot_type"]

        # Task identity (LeRobot v3.0 multi-task datasets): surface the
        # declared task count and the task_index -> description mapping so
        # reports can answer "which task is this episode from?".
        num_tasks = info.get("total_tasks", 0)
        if num_tasks:
            meta["num_tasks"] = num_tasks
        tasks = _load_tasks_parquet_v30(dataset_path)
        if not tasks:
            # v2.x datasets store the mapping in meta/tasks.jsonl instead.
            tasks = _load_tasks_jsonl_v21(dataset_path)
        if tasks:
            meta["tasks"] = tasks

        # If info.json doesn't have total_episodes / total_frames,
        # compute them from episode metadata (common in v2.x).
        if not num_episodes or not total_frames:
            try:
                if format_version.startswith("v2"):
                    ep_meta = _load_episode_metadata_v21(dataset_path)
                else:
                    ep_meta = _load_episode_metadata_v30(dataset_path)
                num_episodes = len(ep_meta)
                if "length" in ep_meta.columns:
                    total_frames = int(ep_meta["length"].sum())
                else:
                    # Estimate from first episode
                    first = next(
                        iter_episodes(path, max_episodes=1), None
                    )
                    total_frames = first.num_frames * num_episodes if first else 0
            except (OSError, ValueError, KeyError, AttributeError):
                pass

        # T-12: Infer action_unit from info.json + action sample
        action_sample = None
        try:
            first_ep = next(iter_episodes(path, max_episodes=1), None)
            if first_ep and first_ep.action:
                # Collect the primary action array for sampling
                for pref_key in ("action", "actions", "joint_pos", "position", "end_pose", "start_pos", "gripper_width"):
                    if pref_key in first_ep.action:
                        action_sample = first_ep.action[pref_key]
                        break
                if action_sample is None:
                    # Take first available action array
                    action_sample = next(iter(first_ep.action.values()), None)
        except (OSError, ValueError, KeyError, AttributeError):
            pass  # Defensive: any data access error → action_sample stays None

        meta["action_unit"] = _infer_action_unit(info, action_sample)

        return DatasetInfo(
            path=path,
            num_episodes=num_episodes,
            total_frames=total_frames,
            modalities=modalities,
            action_keys=action_keys,
            meta=meta,
        )

    # --- Fallback: try the lerobot Python package ---
    LRD, import_reason = _try_lerobot_import()
    if LRD is None:
        if import_reason == "not_installed":
            raise ImportError(
                "Cannot load LeRobot dataset: direct parquet reading failed and "
                "the 'lerobot' package is not installed. "
                "Install it with: pip install lerobot"
            )
        raise ImportError(
            "Cannot load LeRobot dataset: the 'lerobot' package is installed "
            f"but failed to import ({import_reason}). This usually means an "
            "optional dependency is missing — for lerobot >= 0.6 install the "
            "dataset extra with: pip install 'lerobot[dataset]'"
        )

    # lerobot 0.6.0+ uses root= kwarg for local paths
    try:
        dataset = LRD(repo_id="", root=str(dataset_path))
    except (TypeError, ValueError, AttributeError):
        # Older API: pass path as first positional arg
        dataset = LRD(str(dataset_path))

    num_episodes = dataset.num_episodes
    total_frames = dataset.num_frames

    # Determine features from the dataset
    features = dataset.features if hasattr(dataset, "features") else {}
    modalities = [
        k.replace("observation.", "", 1)
        for k in features
        if k.startswith("observation.")
    ]
    action_keys = [
        k.replace("action.", "", 1) if k.startswith("action.") else k
        for k in features
        if k == "action" or k.startswith("action.")
    ]

    return DatasetInfo(
        path=path,
        num_episodes=num_episodes,
        total_frames=total_frames,
        modalities=modalities,
        action_keys=action_keys,
        meta={"format": "lerobot"},
    )


def iter_episodes(
    path: str,
    max_episodes: Optional[int] = None,
) -> Iterator[EpisodeData]:
    """Iterate over episodes in a LeRobot dataset.

    Episodes are loaded one at a time and yielded as :class:`EpisodeData`
    objects, making this suitable for large datasets that don't fit in
    memory.

    Uses direct parquet file reading for LeRobot v2.1 and v3.0 datasets
    (fast, no lerobot package required). Falls back to the lerobot Python
    package for older formats.

    The format version is auto-detected from ``meta/info.json``
    (``codebase_version`` field) or from structural cues.

    Args:
        path: Filesystem path to the LeRobot dataset directory.
        max_episodes: Optional maximum number of episodes to yield.
            If None, yields all episodes.

    Yields:
        :class:`EpisodeData` for each episode in the dataset, in index
        order.
    """
    dataset_path = Path(_resolve_single_root(path))

    # --- Try direct parquet reading first ---
    if dataset_path.is_dir() and (dataset_path / "meta" / "info.json").exists():
        info = _load_info_json(dataset_path)
        fps = info.get("fps", 50)
        joint_limits = _extract_joint_limits_from_info(info)
        declared_features = _extract_declared_features_from_info(info)

        format_version = _detect_format_version(dataset_path)

        if format_version.startswith("v2"):
            # v2.x layout family (v2.0 / v2.1 share the same file layout)
            ep_metadata = _load_episode_metadata_v21(dataset_path)
            # Build file index once for efficiency
            file_index = _build_episode_file_index_v21(dataset_path)
            # Extract video features definition from info.json for v2.x
            v21_video_features_template = _extract_video_features_for_v21(info, 0)
            # v2.x stores the task_index -> description mapping in
            # meta/tasks.jsonl (one JSON object per line).
            tasks_map = _load_tasks_jsonl_v21(dataset_path)

            count = 0
            for _, ep_row in ep_metadata.iterrows():
                if max_episodes is not None and count >= max_episodes:
                    break
                try:
                    ep = _read_episode_parquet_v21(
                        dataset_path, ep_row, fps,
                        file_index=file_index, format_version=format_version,
                    )
                    if joint_limits:
                        ep.meta["joint_limits"] = joint_limits
                    if declared_features:
                        ep.meta["declared_features"] = declared_features
                    # Inject video_features for v2.x format
                    ep_idx = int(ep_row["episode_index"])
                    v21_vf = _extract_video_features_for_v21(info, ep_idx)
                    if v21_vf:
                        # Add from_timestamp and to_timestamp for each video feature
                        # In v2.x, each episode has its own video file
                        for feat_key in v21_vf:
                            v21_vf[feat_key]["from_timestamp"] = 0.0
                            v21_vf[feat_key]["to_timestamp"] = ep.num_frames / fps if fps else 0.0
                        ep.meta["video_features"] = v21_vf
                    # Task description: prefer the declared tasks.jsonl
                    # mapping (keyed by the per-frame task_index); fall back
                    # to the episode's own "tasks" value in episodes.jsonl.
                    # The official v2.x schema stores a single-element list,
                    # but some community v2.1 exports store a plain string.
                    # A non-empty string is taken as-is; empty/missing/None
                    # values and multi-element lists are left untouched so no
                    # description is fabricated.
                    if tasks_map:
                        ti = ep.meta.get("task_index")
                        if ti is not None and int(ti) in tasks_map:
                            ep.meta["task_description"] = tasks_map[int(ti)]
                    elif isinstance(ep_row.get("tasks"), list) and len(ep_row["tasks"]) == 1:
                        ep.meta["task_description"] = str(ep_row["tasks"][0])
                    elif isinstance(ep_row.get("tasks"), str) and ep_row["tasks"]:
                        ep.meta["task_description"] = ep_row["tasks"]
                    ep.meta["fps"] = fps
                    yield ep
                except (OSError, ValueError, KeyError, AttributeError) as e:
                    import warnings
                    warnings.warn(
                        f"Failed to read episode {int(ep_row['episode_index'])}: {e}"
                    )
                count += 1
            return
        else:
            # v3.0 path — original logic
            ep_metadata = _load_episode_metadata_v30(dataset_path)

            count = 0
            for _, ep_row in ep_metadata.iterrows():
                if max_episodes is not None and count >= max_episodes:
                    break
                try:
                    ep = _read_episode_parquet_v30(dataset_path, ep_row, fps)
                    if joint_limits:
                        ep.meta["joint_limits"] = joint_limits
                    if declared_features:
                        ep.meta["declared_features"] = declared_features
                    yield ep
                except (OSError, ValueError, KeyError, AttributeError) as e:
                    # Skip unreadable episodes but continue
                    import warnings
                    warnings.warn(
                        f"Failed to read episode {int(ep_row['episode_index'])}: {e}"
                    )
                count += 1
            return

    # --- Fallback: try the lerobot Python package ---
    LRD, import_reason = _try_lerobot_import()
    if LRD is None:
        if import_reason == "not_installed":
            raise ImportError(
                "Cannot load LeRobot dataset: direct parquet reading failed and "
                "the 'lerobot' package is not installed. "
                "Install it with: pip install lerobot"
            )
        raise ImportError(
            "Cannot load LeRobot dataset: the 'lerobot' package is installed "
            f"but failed to import ({import_reason}). This usually means an "
            "optional dependency is missing — for lerobot >= 0.6 install the "
            "dataset extra with: pip install 'lerobot[dataset]'"
        )

    try:
        dataset = LRD(repo_id="", root=str(dataset_path))
    except (TypeError, ValueError, AttributeError):
        dataset = LRD(str(dataset_path))

    # For lerobot API, iterate using hf_dataset and episode_index grouping
    hf_ds = dataset.hf_dataset
    ep_indices = sorted(hf_ds.unique("episode_index"))

    count = 0
    for ep_idx in ep_indices:
        if max_episodes is not None and count >= max_episodes:
            break

        ep_frames = hf_ds.filter(
            lambda x: x["episode_index"] == ep_idx,
            load_from_cache_file=False,
        )
        num_frames = len(ep_frames)

        # Extract timestamps
        if "timestamp" in ep_frames.column_names:
            timestamps = np.array(ep_frames["timestamp"], dtype=np.float64)
            if timestamps.ndim > 1:
                timestamps = timestamps.squeeze(-1)
        else:
            fps_val = dataset.fps if hasattr(dataset, "fps") else 50
            timestamps = np.arange(num_frames, dtype=np.float64) / float(fps_val)

        # Observations
        observation = {}
        for key in ep_frames.column_names:
            if key.startswith("observation."):
                clean_key = key.replace("observation.", "", 1)
                observation[clean_key] = np.array(ep_frames[key])

        # Actions
        action = {}
        if "action" in ep_frames.column_names:
            action["action"] = np.array(ep_frames["action"])
        else:
            for key in ep_frames.column_names:
                if _is_action_key(key):
                    clean_key = _to_action_key(key)
                    action[clean_key] = np.array(ep_frames[key])

        # Reward / done
        reward = None
        if "next.reward" in ep_frames.column_names:
            r = np.array(ep_frames["next.reward"], dtype=np.float32)
            if r.ndim > 1:
                r = r.squeeze(-1)
            reward = r

        done = None
        if "next.done" in ep_frames.column_names:
            d = np.array(ep_frames["next.done"], dtype=np.bool_)
            if d.ndim > 1:
                d = d.squeeze(-1)
            done = d

        yield EpisodeData(
            episode_index=ep_idx,
            num_frames=num_frames,
            timestamps=timestamps,
            observation=observation,
            action=action,
            reward=reward,
            done=done,
            meta={"source": "lerobot"},
        )
        count += 1
