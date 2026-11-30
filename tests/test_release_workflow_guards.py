"""Guards for the release workflow's PyPI upload directory invariant.

Background (2026-11-30, v0.12.7):
    ``pypa/gh-action-pypi-publish`` validates *every* file in the upload
    directory with twine. A generated ``SHA256SUMS.txt`` placed in ``dist/``
    caused ``InvalidDistribution: Unknown distribution format`` and failed
    the publish job. The fix is structural: dist/ holds only .whl and .tar.gz,
    and auxiliary files live in a separate artifact.

These tests parse the workflow as text and assert that invariant is preserved.
A future edit that reintroduces a non-distribution file into the PyPI upload
directory must fail CI here, not on a real release tag.

Run:  pytest tests/test_release_workflow_guards.py -v
"""

from __future__ import annotations

from pathlib import Path

WORKFLOW = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "release.yml"


def _text() -> str:
    return WORKFLOW.read_text(encoding="utf-8")


def test_workflow_exists():
    assert WORKFLOW.is_file(), f"missing release workflow: {WORKFLOW}"


def test_checksum_is_generated_outside_dist():
    text = _text()
    checksum_lines = [line for line in text.splitlines() if "sha256sum" in line]
    assert checksum_lines, "no sha256sum command found in workflow"
    # Semantic invariant: every sha256sum command must write into checksums/.
    # A bare '> SHA256SUMS.txt' while inside dist/ is exactly what broke v0.12.7.
    for line in checksum_lines:
        assert "checksums/" in line, (
            f"sha256sum must write into checksums/, not dist/: {line.strip()!r}"
        )


def test_dist_purity_assertion_present():
    text = _text()
    assert "non-distribution files in dist/" in text, (
        "build job must assert dist/ contains only distributable files"
    )
    assert 'allowed = (".whl", ".tar.gz")' in text


def test_pypi_publish_directory_verified_before_upload():
    text = _text()
    twine = text.index("python -m twine check dist/*", text.index("publish-pypi:"))
    publish = text.index("uses: pypa/gh-action-pypi-publish@release/v1")
    assert twine < publish, "twine check must run before the PyPI publish action"


def test_checksums_are_a_separate_artifact():
    text = _text()
    assert "name: checksums" in text
    assert "artifacts/checksums/SHA256SUMS.txt" in text, (
        "GitHub Release must upload the checksum from the checksums artifact"
    )


def test_no_pypi_token_in_workflow():
    text = _text()
    assert "password:" not in text
    assert "PYPI_TOKEN" not in text
