"""Keeps the documentation roots in their roles; see specs/README.md, "Documentation layout"."""

from __future__ import annotations

import re
import unittest
from pathlib import Path

REPOSITORY = Path(__file__).parents[2]
ROOTS = ("specs", "proposals", "plans", "docs")

STATUS = re.compile(r"^>?\s*\**Status:\**\s*(.*)$", re.MULTILINE)
CHECKBOX = re.compile(r"^\s*[-*] \[([ xX])\]", re.MULTILINE)
LINK = re.compile(r"\[[^\]\n]*\]\(([^)\s]+)\)")
FENCE = re.compile(r"^(```|~~~).*?^\1", re.MULTILINE | re.DOTALL)
HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$", re.MULTILINE)

SPEC_STATUS_FORBIDDEN = re.compile(
    r"\b(proposed|proposal|accepted|draft|plan|roadmap|phase|pending|awaiting|"
    r"migrating|partly|partially|future)\b",
    re.IGNORECASE,
)
SPEC_HEADING_FORBIDDEN = re.compile(
    r"\b(phase \d+|migration plan|implementation status|contract changes on acceptance|roadmap)\b",
    re.IGNORECASE,
)
PROPOSAL_STATUS = re.compile(r"^(proposed|accepted|rejected)\b", re.IGNORECASE)
PLAN_STATUS = re.compile(r"^(active|blocked)\b", re.IGNORECASE)


def _documents(root: str) -> list[Path]:
    return sorted((REPOSITORY / root).rglob("*.md"))


def _text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _prose(path: Path) -> str:
    return FENCE.sub("", _text(path))


def _status(path: Path) -> str | None:
    match = STATUS.search(_prose(path))
    return match.group(1).strip() if match else None


def _name(path: Path) -> str:
    return path.relative_to(REPOSITORY).as_posix()


def _slug(heading: str) -> str:
    heading = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", heading)
    heading = re.sub(r"[`*]", "", heading).strip().lower()
    heading = re.sub(r"[^\w\- ]", "", heading)
    return heading.replace(" ", "-")


def _anchors(path: Path) -> set[str]:
    anchors: set[str] = set()
    seen: dict[str, int] = {}
    for match in HEADING.finditer(_prose(path)):
        slug = _slug(match.group(2))
        count = seen.get(slug, 0)
        seen[slug] = count + 1
        anchors.add(slug if count == 0 else f"{slug}-{count}")
    anchors.update(re.findall(r'<a (?:name|id)="([^"]+)"', _text(path)))
    return anchors


class DocsLayoutTests(unittest.TestCase):
    def test_every_root_has_an_index(self) -> None:
        for root in ROOTS:
            self.assertTrue((REPOSITORY / root / "README.md").is_file(), root)

    def test_specs_describe_only_what_is(self) -> None:
        problems = []
        for path in _documents("specs"):
            prose = _prose(path)
            if CHECKBOX.search(prose):
                problems.append(f"{_name(path)}: checklist items belong in plans/")
            status = _status(path)
            if status and SPEC_STATUS_FORBIDDEN.search(status):
                problems.append(f"{_name(path)}: status '{status}' belongs in proposals/ or plans/")
            for match in HEADING.finditer(prose):
                if SPEC_HEADING_FORBIDDEN.search(match.group(2)):
                    problems.append(f"{_name(path)}: heading '{match.group(2)}' belongs in plans/")
        self.assertFalse(problems, "\n" + "\n".join(problems))

    def test_proposals_state_their_decision(self) -> None:
        problems = []
        for path in _documents("proposals"):
            if path.name == "README.md":
                continue
            status = _status(path)
            if not status or not PROPOSAL_STATUS.match(status):
                problems.append(f"{_name(path)}: needs 'Status: proposed | accepted | rejected', has {status!r}")
        self.assertFalse(problems, "\n" + "\n".join(problems))

    def test_plans_are_open_work(self) -> None:
        problems = []
        for path in _documents("plans"):
            if path.name == "README.md":
                continue
            status = _status(path)
            if not status or not PLAN_STATUS.match(status):
                problems.append(f"{_name(path)}: needs 'Status: active | blocked', has {status!r}")
            boxes = CHECKBOX.findall(_prose(path))
            if boxes and " " not in boxes:
                problems.append(f"{_name(path)}: every item is done; move its decisions into specs/ and delete it")
        self.assertFalse(problems, "\n" + "\n".join(problems))

    def test_every_document_is_indexed(self) -> None:
        problems = []
        for root in ROOTS:
            linked: set[Path] = set()
            for index in (REPOSITORY / root).rglob("README.md"):
                for target in LINK.findall(_prose(index)):
                    linked.add((index.parent / target.split("#")[0]).resolve())
            for path in _documents(root):
                if path.name != "README.md" and path.resolve() not in linked:
                    problems.append(f"{_name(path)}: not linked from a README.md under {root}/")
        self.assertFalse(problems, "\n" + "\n".join(problems))

    def test_relative_links_resolve(self) -> None:
        problems = []
        anchors: dict[Path, set[str]] = {}
        for root in ROOTS:
            for path in _documents(root):
                for target in LINK.findall(_prose(path)):
                    if re.match(r"^[a-z][a-z0-9+.-]*:", target):
                        continue
                    file_part, _, anchor = target.partition("#")
                    resolved = (path.parent / file_part).resolve() if file_part else path.resolve()
                    if not resolved.exists():
                        problems.append(f"{_name(path)}: missing {target}")
                        continue
                    if anchor and resolved.suffix == ".md":
                        if resolved not in anchors:
                            anchors[resolved] = _anchors(resolved)
                        if anchor.lower() not in anchors[resolved]:
                            problems.append(f"{_name(path)}: missing anchor {target}")
        self.assertFalse(problems, "\n" + "\n".join(problems))


if __name__ == "__main__":
    unittest.main()
