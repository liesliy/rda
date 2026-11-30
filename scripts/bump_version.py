#!/usr/bin/env python3
"""Bump the RDA release version in the files that must stay in sync.

The version number itself is a product decision: this script never chooses it.
The caller must pass an explicit stable ``X.Y.Z`` version. The script only
synchronizes the mechanical copies once that decision has been made.

Updated files:
  - pyproject.toml
  - rda/__init__.py
  - README_zh.md
  - CHANGELOG.md
"""
from __future__ import annotations

import argparse
import re
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

VERSION_RE = re.compile(r"^\d+\.\d+\.\d+$")
PYPROJECT_VERSION_RE = re.compile(r'(?m)^(version\s*=\s*)"([^"]+)"')
DUNDER_VERSION_RE = re.compile(r'(?m)^(__version__\s*=\s*)"([^"]+)"')
README_VERSION_RE = re.compile(r"(\*\*当前版本：v)([^*]+)(\*\*)")
CHANGELOG_RELEASE_RE = re.compile(
    r"(?m)^##\s+(\d+\.\d+\.\d+)\s*-\s*\d{4}-\d{2}-\d{2}\s*$"
)
UNRELEASED_HEADING = "## Unreleased"


class BumpError(RuntimeError):
    pass


def _read(path: Path) -> str:
    if not path.exists():
        raise BumpError(f"missing file: {path.relative_to(ROOT)}")
    return path.read_text(encoding="utf-8")


def _one_match(pattern: re.Pattern[str], text: str, label: str) -> re.Match[str]:
    matches = list(pattern.finditer(text))
    if len(matches) != 1:
        raise BumpError(f"{label}: expected exactly one match, found {len(matches)}")
    return matches[0]


def _replace_group_two(
    text: str, pattern: re.Pattern[str], new: str, label: str
) -> tuple[str, str]:
    match = _one_match(pattern, text, label)
    old = match.group(2)
    start, end = match.span(2)
    return text[:start] + new + text[end:], old


def _first_release_version(text: str) -> str | None:
    match = CHANGELOG_RELEASE_RE.search(text)
    return match.group(1) if match else None


def _version_tuple(value: str) -> tuple[int, int, int]:
    return tuple(int(part) for part in value.split("."))


def _remove_stale_bump_notes(text: str) -> str:
    """Remove known release-preparation blockquotes moved under a release heading."""
    lines = text.splitlines(keepends=True)
    out: list[str] = []
    i = 0
    while i < len(lines):
        if lines[i].lstrip().startswith(">"):
            block: list[str] = []
            while i < len(lines) and (
                lines[i].lstrip().startswith(">") or lines[i].strip() == ""
            ):
                block.append(lines[i])
                i += 1
            joined = "".join(block)
            if "版本号未 bump" in joined or "是否发版、何时发版" in joined:
                continue
            out.extend(block)
        else:
            out.append(lines[i])
            i += 1
    return "".join(out)


def _update_changelog(text: str, new_version: str, release_date: str) -> tuple[str, str | None]:
    old_version = _first_release_version(text)
    marker = text.find(UNRELEASED_HEADING)
    if marker >= 0:
        line_end = text.find("\n", marker)
        if line_end < 0:
            line_end = len(text)
        insert = f"{UNRELEASED_HEADING}\n\n## {new_version} - {release_date}\n"
        updated = text[:marker] + insert + text[line_end:]
        return _remove_stale_bump_notes(updated), old_version

    match = CHANGELOG_RELEASE_RE.search(text)
    if match:
        insert = f"## {new_version} - {release_date}\n\n"
        return _remove_stale_bump_notes(text[: match.start()] + insert + text[match.start() :]), old_version

    lines = text.splitlines(keepends=True)
    insert_at = 0
    if lines and lines[0].lstrip().startswith("#"):
        insert_at = 1
    insert = f"\n## {new_version} - {release_date}\n\n"
    return _remove_stale_bump_notes("".join(lines[:insert_at]) + insert + "".join(lines[insert_at:])), old_version


def _validate_version(value: str) -> None:
    if not VERSION_RE.fullmatch(value):
        raise BumpError(f"invalid version {value!r}; expected stable X.Y.Z")


def bump(new_version: str, release_date: str, dry_run: bool = False) -> None:
    _validate_version(new_version)
    date.fromisoformat(release_date)

    pyproject_path = ROOT / "pyproject.toml"
    dunder_path = ROOT / "rda" / "__init__.py"
    readme_path = ROOT / "README_zh.md"
    changelog_path = ROOT / "CHANGELOG.md"

    pyproject = _read(pyproject_path)
    dunder = _read(dunder_path)
    readme = _read(readme_path)
    changelog = _read(changelog_path)

    pyproject_updated, old_version = _replace_group_two(
        pyproject, PYPROJECT_VERSION_RE, new_version, "pyproject.toml version"
    )
    _validate_version(old_version)
    if _version_tuple(new_version) <= _version_tuple(old_version):
        raise BumpError(
            f"new version {new_version} must be greater than current {old_version}"
        )

    dunder_updated, dunder_old = _replace_group_two(
        dunder, DUNDER_VERSION_RE, new_version, "rda/__init__.py __version__"
    )
    readme_updated, readme_old = _replace_group_two(
        readme, README_VERSION_RE, new_version, "README_zh.md current version"
    )
    changelog_updated, changelog_old = _update_changelog(
        changelog, new_version, release_date
    )

    observed = {
        "rda/__init__.py": dunder_old,
        "README_zh.md": readme_old,
        "CHANGELOG.md": changelog_old,
    }
    mismatches = {
        path: value for path, value in observed.items() if value != old_version
    }
    if mismatches:
        raise BumpError(
            "current version mismatch before bump: "
            + ", ".join(f"{path}={value!r}" for path, value in mismatches.items())
            + f"; pyproject.toml={old_version!r}"
        )

    if dry_run:
        print(f"DRY RUN: {old_version} -> {new_version} ({release_date})")
        for path in (
            pyproject_path,
            dunder_path,
            readme_path,
            changelog_path,
        ):
            print(f"would update: {path.relative_to(ROOT)}")
        return

    pyproject_path.write_text(pyproject_updated, encoding="utf-8")
    dunder_path.write_text(dunder_updated, encoding="utf-8")
    readme_path.write_text(readme_updated, encoding="utf-8")
    changelog_path.write_text(changelog_updated, encoding="utf-8")

    print(f"Bumped {old_version} -> {new_version} ({release_date})")
    for path in (
        pyproject_path,
        dunder_path,
        readme_path,
        changelog_path,
    ):
        print(f"updated: {path.relative_to(ROOT)}")
    print("Next: run tests, commit, push main, then create and push the release tag.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", help="stable release version, e.g. 0.12.7")
    parser.add_argument(
        "--date",
        default=date.today().isoformat(),
        help="CHANGELOG release date in YYYY-MM-DD (default: today)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="validate inputs and report files without writing",
    )
    args = parser.parse_args()
    try:
        bump(args.version, args.date, dry_run=args.dry_run)
    except BumpError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
