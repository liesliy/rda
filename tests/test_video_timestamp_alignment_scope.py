"""FIX-20261206-02: scope contract of ``video_timestamp_alignment``.

``VideoTimestampAlignmentMetric`` keeps its public name (reports and
downstream tools reference it) but what it *measures* is the consistency
of the declared video span with the parquet time span — the duration,
nothing else. Equal-length streams that start at different times pass.
The start offset cannot be verified from LeRobot metadata
(``from_timestamp`` is an offset inside the chunked video file, not an
episode start clock), so the metric must say so instead of letting a
PASS read as "time-aligned".

These tests pin three things:

AC-1  decision matrix is byte-for-byte the pre-change behaviour
      (status / severity / reason / measurement keys+values / details),
      pinned from the HEAD (32e5d2d) implementation. The only permitted
      difference is one added ``details["start_offset"]`` entry.
AC-2  every PASS / REVIEW / EXCLUDE result carries
      ``details["start_offset"]`` with ``verifiable is False`` and a
      non-empty reason — and **no numeric offset anywhere inside it**
      (a fabricated "offset" computed from ``from_timestamp`` would be a
      chunk-file artefact, not a measurement).
AC-3  wording: description / messages (incl. the NA messages, per the
      scope ruling in contract §10) / docstrings / UI display name no
      longer claim alignment; public identifiers are unchanged.

Run: ``pytest tests/test_video_timestamp_alignment_scope.py -v``
"""
from __future__ import annotations

import re
import sys
import types
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

pytest.importorskip("av", reason="PyAV required — without it the metric is N/A (video_deps_missing)")

from rda.io.schema import EpisodeData  # noqa: E402
from rda.metrics import visual_integrity  # noqa: E402
from rda.metrics.base import MetricAvailability  # noqa: E402
from rda.metrics.visual_integrity import VideoTimestampAlignmentMetric  # noqa: E402

# Streamlit stub (import-time only, same discipline as tests/test_i18n.py):
# the catalog module only touches ``st`` at render time. Only stubbed when
# the real package is genuinely absent, so AppTest-based suites elsewhere
# still see the real package when it is installed.
if "streamlit" not in sys.modules:
    try:
        import streamlit as _real_streamlit  # noqa: F401
    except ImportError:
        _st = types.ModuleType("streamlit")
        _st.session_state = {}
        _st.radio = lambda *a, **k: None
        sys.modules["streamlit"] = _st

from rda.ui_app.i18n import STRINGS  # noqa: E402

# --------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------
_TS = np.linspace(0, 10, 101)  # parquet axis: 0.0 s .. 10.0 s

_CAM_OK = {"from_timestamp": 0.0, "to_timestamp": 10.0}


def _ep(
    video_features: Dict[str, Dict[str, Any]],
    fps: Optional[float] = 10.0,
    ts: Optional[np.ndarray] = _TS,
) -> EpisodeData:
    """Minimal episode: the metric only reads ``meta`` and ``timestamps``."""
    return EpisodeData(
        episode_index=0,
        num_frames=0 if ts is None else int(len(ts)),
        timestamps=ts,
        meta={"fps": fps, "video_features": video_features},
    )


def _cam(to_ts: float, from_ts: float = 0.0) -> Dict[str, Dict[str, Any]]:
    return {"cam": {"from_timestamp": from_ts, "to_timestamp": to_ts}}


# Pinned from the pre-change (HEAD 32e5d2d) implementation. ``expected`` is
# what both the old and the new code must return; ``details`` is listed
# separately because the new code is allowed to add ``start_offset``.
_MATRIX: List[Dict[str, Any]] = [
    dict(
        id="pass_span_ratio_1.0", profile="default", ep=_ep(_cam(10.0)),
        availability=MetricAvailability.AVAILABLE,
        assessment={"status": "pass", "severity": None, "reason": None},
        measurement={"score_compat": 1.0, "worst_delta_ratio": 0.0, "checked_count": 1},
        details={
            "checked": [{"feature": "cam", "video_span_sec": 10.0, "parquet_span_sec": 10.0,
                         "delta_sec": 0.0, "delta_ratio": 0.0}],
            "tolerances": {"soft": 0.05, "hard": 0.10, "profile": "default"},
        },
    ),
    dict(
        id="review_span_ratio_1.07", profile="default", ep=_ep(_cam(10.7)),
        availability=MetricAvailability.AVAILABLE,
        assessment={"status": "review", "severity": "medium", "reason": ""},
        measurement={"score_compat": 0.5, "worst_delta_ratio": 0.07},
        details={
            "checked": [{"feature": "cam", "video_span_sec": 10.7, "parquet_span_sec": 10.0,
                         "delta_sec": 0.7, "delta_ratio": 0.07}],
            "tolerances": {"soft": 0.05, "hard": 0.10, "profile": "default"},
        },
    ),
    dict(
        id="boundary_span_ratio_1.05_not_gt_soft", profile="default", ep=_ep(_cam(10.5)),
        availability=MetricAvailability.AVAILABLE,
        assessment={"status": "pass", "severity": None, "reason": None},
        measurement={"score_compat": 1.0, "worst_delta_ratio": 0.05, "checked_count": 1},
        details={
            "checked": [{"feature": "cam", "video_span_sec": 10.5, "parquet_span_sec": 10.0,
                         "delta_sec": 0.5, "delta_ratio": 0.05}],
            "tolerances": {"soft": 0.05, "hard": 0.10, "profile": "default"},
        },
    ),
    dict(
        id="exclude_span_ratio_1.3", profile="default", ep=_ep(_cam(13.0)),
        availability=MetricAvailability.AVAILABLE,
        assessment={"status": "exclude", "severity": "high", "reason": "video_parquet_span_mismatch"},
        measurement={},
        details={
            "checked": [{"feature": "cam", "video_span_sec": 13.0, "parquet_span_sec": 10.0,
                         "delta_sec": 3.0, "delta_ratio": 0.3}],
            "tolerances": {"soft": 0.05, "hard": 0.10, "profile": "default"},
        },
    ),
    dict(
        id="strict_span_ratio_1.07_gt_hard", profile="strict", ep=_ep(_cam(10.7)),
        availability=MetricAvailability.AVAILABLE,
        assessment={"status": "exclude", "severity": "high", "reason": "video_parquet_span_mismatch"},
        measurement={},
        details={
            "checked": [{"feature": "cam", "video_span_sec": 10.7, "parquet_span_sec": 10.0,
                         "delta_sec": 0.7, "delta_ratio": 0.07}],
            "tolerances": {"soft": 0.02, "hard": 0.05, "profile": "strict"},
        },
    ),
    dict(
        id="lenient_span_ratio_1.3_gt_hard", profile="lenient", ep=_ep(_cam(13.0)),
        availability=MetricAvailability.AVAILABLE,
        assessment={"status": "exclude", "severity": "high", "reason": "video_parquet_span_mismatch"},
        measurement={},
        details={
            "checked": [{"feature": "cam", "video_span_sec": 13.0, "parquet_span_sec": 10.0,
                         "delta_sec": 3.0, "delta_ratio": 0.3}],
            "tolerances": {"soft": 0.10, "hard": 0.20, "profile": "lenient"},
        },
    ),
    dict(
        id="na_no_video_features", profile="default", ep=_ep({}),
        availability=MetricAvailability.NOT_AVAILABLE,
        assessment={"status": "na", "severity": None, "reason": "no_video_features"},
        measurement={}, details={},
    ),
    dict(
        id="na_fps_unknown", profile="default", ep=_ep(_cam(10.0), fps=None),
        availability=MetricAvailability.NOT_AVAILABLE,
        assessment={"status": "na", "severity": None, "reason": "fps_unknown"},
        measurement={}, details={},
    ),
    dict(
        id="na_no_timestamp_channel", profile="default", ep=_ep(_cam(10.0), ts=None),
        availability=MetricAvailability.NOT_AVAILABLE,
        assessment={"status": "na", "severity": None, "reason": "no_timestamp_channel"},
        measurement={}, details={},
    ),
    dict(
        id="na_degenerate_timestamp_span", profile="default",
        ep=_ep(_cam(10.0), ts=np.zeros(5)),
        availability=MetricAvailability.NOT_AVAILABLE,
        assessment={"status": "na", "severity": None, "reason": "degenerate_timestamp_span"},
        measurement={}, details={},
    ),
    dict(
        id="na_no_chunk_timestamps", profile="default", ep=_ep({"cam": {}}),
        availability=MetricAvailability.NOT_AVAILABLE,
        assessment={"status": "na", "severity": None, "reason": "no_chunk_timestamps"},
        measurement={}, details={},
    ),
]

_NON_NA = [c for c in _MATRIX if c["availability"] is MetricAvailability.AVAILABLE]
_NA = [c for c in _MATRIX if c["availability"] is MetricAvailability.NOT_AVAILABLE]
_IDS = [c["id"] for c in _MATRIX]


def _compute(case: Dict[str, Any]):
    return VideoTimestampAlignmentMetric(profile=case["profile"]).compute(case["ep"])


def _numeric_paths(obj: Any, path: str = "") -> List[str]:
    """Paths of every int/float value (bool excluded) nested in *obj*."""
    if isinstance(obj, bool):
        return []
    if isinstance(obj, (int, float)):
        return [path or "<root>"]
    if isinstance(obj, dict):
        return [p for k, v in obj.items() for p in _numeric_paths(v, f"{path}.{k}" if path else str(k))]
    if isinstance(obj, (list, tuple)):
        return [p for i, v in enumerate(obj) for p in _numeric_paths(v, f"{path}[{i}]")]
    return []


# --------------------------------------------------------------------------
# AC-1 — decision matrix unchanged (pinned from HEAD 32e5d2d)
# --------------------------------------------------------------------------
@pytest.mark.parametrize("case", _MATRIX, ids=_IDS)
def test_ac1_availability_assessment_measurement_pinned(case):
    r = _compute(case)
    assert r.name == "video_timestamp_alignment"
    assert r.availability is case["availability"]
    assert r.assessment == case["assessment"]
    assert set(r.measurement) == set(case["measurement"])
    for k, v in case["measurement"].items():
        assert r.measurement[k] == pytest.approx(v), k


@pytest.mark.parametrize("case", _MATRIX, ids=_IDS)
def test_ac1_details_only_gain_start_offset(case):
    r = _compute(case)
    expected_keys = set(case["details"]) | ({"start_offset"} if case in _NON_NA else set())
    assert set(r.details) == expected_keys

    # pytest 9.2 dropped support for nested structures in pytest.approx(),
    # so compare the tree ourselves and use approx only on scalar floats.
    def assert_close(actual, expected, path):
        if isinstance(expected, dict):
            assert set(actual) == set(expected), path
            for sub_key, sub_value in expected.items():
                assert_close(actual[sub_key], sub_value, f"{path}.{sub_key}")
        elif isinstance(expected, (list, tuple)):
            assert len(actual) == len(expected), path
            for index, (actual_item, expected_item) in enumerate(zip(actual, expected)):
                assert_close(actual_item, expected_item, f"{path}[{index}]")
        elif isinstance(expected, float):
            assert actual == pytest.approx(expected), path
        else:
            assert actual == expected, path

    for key in ("checked", "tolerances"):
        if key in case["details"]:
            assert_close(r.details[key], case["details"][key], key)


def test_ac1_matrix_covers_required_cases():
    statuses = {c["assessment"]["status"] for c in _NON_NA}
    assert statuses == {"pass", "review", "exclude"}
    assert {"no_video_features", "fps_unknown", "no_timestamp_channel"} <= {
        c["assessment"]["reason"] for c in _NA
    }


# --------------------------------------------------------------------------
# AC-2 — start offset explicitly not verifiable
# --------------------------------------------------------------------------
def test_ac2a_user_scenario_equal_spans_offset_starts_pass():
    """Two 10 s streams, ``cam_b`` starting +0.3 s later: spans match, so PASS.

    This is exactly the case the metric cannot distinguish from a truly
    aligned pair — the result must therefore carry the disclaimer.
    """
    ep = _ep({
        "cam_a": {"from_timestamp": 0.0, "to_timestamp": 10.0},
        "cam_b": {"from_timestamp": 0.3, "to_timestamp": 10.3},
    })
    r = VideoTimestampAlignmentMetric().compute(ep)
    assert r.assessment["status"] == "pass"
    assert r.measurement == {"score_compat": 1.0, "worst_delta_ratio": 0.0, "checked_count": 2}
    assert [c["delta_ratio"] for c in r.details["checked"]] == [0.0, 0.0]
    assert r.details["start_offset"]["verifiable"] is False
    assert "not verifiable" in r.message.lower()


@pytest.mark.parametrize("case", _NON_NA, ids=[c["id"] for c in _NON_NA])
def test_ac2b_start_offset_present_and_not_verifiable(case):
    so = _compute(case).details["start_offset"]
    assert isinstance(so, dict)
    assert so["verifiable"] is False
    assert isinstance(so["reason"], str) and so["reason"].strip()
    assert so["reason"] == "video_start_clock_not_in_metadata"
    assert isinstance(so.get("note"), str) and "not verifiable" in so["note"].lower()


@pytest.mark.parametrize("case", _NON_NA, ids=[c["id"] for c in _NON_NA])
def test_ac2c_no_numeric_offset_and_no_new_measurement_key(case):
    r = _compute(case)
    so = r.details["start_offset"]
    assert _numeric_paths(so) == [], f"numeric value inside start_offset: {so}"
    # bool + str only; and no digits smuggled into the explanatory text
    assert all(isinstance(v, (bool, str)) for v in so.values())
    for k, v in so.items():
        if isinstance(v, str):
            assert not re.search(r"\d", v), f"digits in start_offset[{k!r}]: {v!r}"
    assert set(r.measurement) == set(case["measurement"])


@pytest.mark.parametrize("case", _NA, ids=[c["id"] for c in _NA])
def test_ac2d_na_results_carry_no_start_offset(case):
    r = _compute(case)
    assert r.assessment["status"] == "na"
    assert "start_offset" not in r.details


@pytest.mark.parametrize("case", _NA, ids=[c["id"] for c in _NA])
def test_ac3g_na_messages_do_not_claim_alignment(case):
    """Scope ruling (contract §10, R-a): NA messages must not claim alignment.

    The four messages that used to say "alignment (check)" now say
    "span consistency check"; the degenerate-span message never did and
    is only required to stay free of the word.
    """
    msg = _compute(case).message
    assert msg and not _HAS_ALIGN.search(msg), msg
    if case["assessment"]["reason"] != "degenerate_timestamp_span":
        assert "span consistency check not applicable" in msg.lower()


# --------------------------------------------------------------------------
# AC-3 — wording without over-claim; identifiers unchanged
# --------------------------------------------------------------------------
_HAS_ALIGN = re.compile(r"align", re.IGNORECASE)


def test_ac3a_description_does_not_claim_alignment():
    d = VideoTimestampAlignmentMetric.description
    assert not _HAS_ALIGN.search(d), d
    assert "not verifiable" in d.lower()
    assert "span" in d.lower()


@pytest.mark.parametrize(
    "case, fragment",
    [
        (next(c for c in _NON_NA if c["assessment"]["status"] == "pass"), "spans consistent"),
        (next(c for c in _NON_NA if c["assessment"]["status"] == "review"), "span drift"),
        (next(c for c in _NON_NA if c["assessment"]["status"] == "exclude"), "span mismatch"),
    ],
    ids=["pass", "review", "exclude"],
)
def test_ac3b_every_message_states_start_offset_not_verifiable(case, fragment):
    msg = _compute(case).message
    assert fragment in msg.lower()
    assert "not verifiable" in msg.lower()
    assert "start offset" in msg.lower()
    # the existing span statement is kept verbatim (only appended to)
    assert re.search(r"[+-]\d+\.\d%", msg)


def test_ac3c_docstrings_state_span_only_and_offset_not_verifiable():
    cls_doc = VideoTimestampAlignmentMetric.__doc__.lower()
    assert "not verifiable" in cls_doc and "span" in cls_doc

    mod_doc = visual_integrity.__doc__ or ""
    m = re.search(r"6\. ``video_timestamp_alignment``.*?(?=\n\s*\n)", mod_doc, re.DOTALL)
    assert m, "module docstring item 6 not found"
    assert "not verifiable" in m.group(0).lower()


def test_ac3d_ui_display_name_is_span_consistency():
    zh, en = STRINGS["zh"]["vis_vta_name"], STRINGS["en"]["vis_vta_name"]
    assert "对齐" not in zh and "alignment" not in zh.lower()
    assert not _HAS_ALIGN.search(en)
    assert "跨度一致" in zh
    assert "span consistenc" in en.lower()


def test_ac3e_public_identifiers_unchanged():
    assert VideoTimestampAlignmentMetric.name == "video_timestamp_alignment"
    assert VideoTimestampAlignmentMetric.__name__ == "VideoTimestampAlignmentMetric"
    assert VideoTimestampAlignmentMetric._VALID_PROFILES == ("strict", "default", "lenient")
    exclude = _compute(next(c for c in _NON_NA if c["assessment"]["status"] == "exclude"))
    assert exclude.assessment["reason"] == "video_parquet_span_mismatch"
    assert {c["assessment"]["reason"] for c in _NA} == {
        "no_video_features", "fps_unknown", "no_timestamp_channel",
        "degenerate_timestamp_span", "no_chunk_timestamps",
    }
    pass_keys = set(next(c for c in _NON_NA if c["assessment"]["status"] == "pass")["measurement"])
    assert pass_keys == {"score_compat", "worst_delta_ratio", "checked_count"}
    for lang in ("zh", "en"):
        assert "vis_vta_name" in STRINGS[lang]
        assert "rec_video_timestamp_alignment" in STRINGS[lang]
