"""Split the fraud guideline documents into citable passages (one per `###` subsection).

Section 3 of fraud_red_flags.md (age, marital status) is kept but marked not retrievable, so
briefs never cite it.
"""

from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass
from pathlib import Path

DOCS = (
    "fraud_red_flags.md",
    "staged_accident_patterns.md",
    "policy_coverage_standards.md",
    "triage_procedures.md",
)
NOT_RETRIEVABLE = re.compile(r"demographic", re.IGNORECASE)


def guideline_dir() -> Path:
    env = os.environ.get("GUIDELINES_DIR")
    if env:
        return Path(env)
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / "docs" / "fraud_guidelines"
        if candidate.is_dir():
            return candidate
    return Path("docs/fraud_guidelines")


@dataclass(frozen=True)
class Chunk:
    doc_slug: str
    doc_title: str
    section_path: str  # e.g. "Section 3: Indicators Specific to Staged Accidents › 3.1 Fault and Documentation Pattern"
    text: str
    retrievable: bool

    @property
    def section_number(self) -> str:
        m = re.match(r"(\d+\.\d+)", self.section_path.split(" › ")[-1])
        return m.group(1) if m else ""

    def content_hash(self, embedder_name: str) -> str:
        return hashlib.sha256(
            f"{embedder_name}|{self.section_path}|{self.text}".encode()
        ).hexdigest()


def chunk_markdown(path: Path) -> list[Chunk]:
    slug = path.stem
    title = slug.replace("_", " ").title()
    section = ""
    heading = ""
    body: list[str] = []
    chunks: list[Chunk] = []

    def flush() -> None:
        text = "\n".join(body).strip()
        if heading and text:
            chunks.append(
                Chunk(
                    doc_slug=slug,
                    doc_title=title,
                    section_path=f"{section} › {heading}" if section else heading,
                    text=text,
                    retrievable=not NOT_RETRIEVABLE.search(section),
                )
            )

    for line in path.read_text().splitlines():
        if line.startswith("# "):
            title = line[2:].strip()
        elif line.startswith("## "):
            flush()
            section, heading, body = line[3:].strip(), "", []
        elif line.startswith("### "):
            flush()
            heading, body = line[4:].strip(), []
        elif line.strip() == "---":
            continue
        else:
            body.append(line)
    flush()
    return chunks


def load_chunks(directory: Path | None = None) -> list[Chunk]:
    root = directory or guideline_dir()
    return [c for name in DOCS for c in chunk_markdown(root / name)]
