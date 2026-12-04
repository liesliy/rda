"""Guards for the release workflow's PyPI upload directory invariant.

Background (2026-11-30, v0.12.7):
    ``pypa/gh-action-pypi-publish`` validates *every* file in the upload
    directory with twine. A generated ``SHA256SUMS.txt`` placed in ``dist/``
    caused ``InvalidDistribution: Unknown distribution format`` and failed
    the publish job. The fix is structural: dist/ holds only .whl and .tar.gz,
    and auxiliary files live in a separate artifact.

These tests parse the workflow both as text and as YAML syntax and assert
that invariant is preserved. A future edit that reintroduces a
non-distribution file into the PyPI upload directory, or that breaks the
workflow's YAML syntax, must fail CI here, not on a real release tag.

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


def test_publish_job_installs_twine_before_verification():
    """publish-pypi runs on a fresh runner; build job's pip install does not carry over.

    v0.12.8 failed at `python -m twine check dist/*` with No module named twine:
    the verify step was added to publish-pypi without installing twine there.
    """
    import yaml

    parsed = yaml.safe_load(_text())
    steps = parsed["jobs"]["publish-pypi"]["steps"]
    verify_idx = next(
        i for i, step in enumerate(steps)
        if "python -m twine check dist/*" in (step.get("run") or "")
    )
    before = steps[:verify_idx]
    assert any(
        str(step.get("uses", "")).startswith("actions/setup-python@")
        for step in before
    ), "publish-pypi must set up Python before the twine check"
    assert any(
        "pip install twine" in (step.get("run") or "")
        for step in before
    ), "publish-pypi must install twine before the twine check"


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


def test_workflow_yaml_is_valid_and_dependencies_consistent():
    # PyYAML lives in the `[dev]` extra, not the runtime dependencies. Import
    # it *inside* the test so a dev-extra-less collection of this file never
    # explodes at import time; the guard simply reports a missing dependency.
    import yaml  # noqa: F401  (used below via yaml.safe_load)

    try:
        parsed = yaml.safe_load(_text())
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        location = (
            f"line {mark.line + 1}, column {mark.column + 1}"
            if mark is not None
            else "unknown line/column"
        )
        raise AssertionError(
            f"release.yml is not valid YAML ({location}): {exc}"
        ) from exc

    assert isinstance(parsed, dict), "release.yml top level must be a mapping"
    jobs = parsed.get("jobs") or {}
    required_jobs = {"build", "publish-pypi", "github-release", "verify"}
    missing = required_jobs - set(jobs)
    assert not missing, f"release.yml jobs missing: {sorted(missing)}"

    # Anti-drift, kept inside this item (no separate 8th test): both chains
    # must pull `[dev]` so the YAML guard's own dependency is present at runtime.
    ci_workflow = WORKFLOW.with_name("ci.yml")
    for path in (WORKFLOW, ci_workflow):
        install_lines = [
            line.strip()
            for line in path.read_text(encoding="utf-8").splitlines()
            if "pip install -e" in line
        ]
        assert install_lines, f"no editable install line found in {path.name}"
        for line in install_lines:
            # The approved line is `pip install -e ".[ui,video,dev]" pyarrow`:
            # check `dev` is a member of the extras list, not a literal `[dev]`
            # substring (which would fail for a multi-extra install).
            assert ".[" in line and "]" in line, (
                f"{path.name}: no extras list in install line: {line!r}"
            )
            start = line.index(".[") + 2
            end = line.index("]", start)
            extras = [item.strip() for item in line[start:end].split(",")]
            assert "dev" in extras, (
                f"{path.name} install line must include the 'dev' extra: {line!r}"
            )
