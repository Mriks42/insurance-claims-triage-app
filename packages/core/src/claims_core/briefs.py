"""Investigation briefs: retrieve guideline passages (pgvector), then Claude or a template.

The brief is built only from `BriefInput`, an explicit allow-list: claim facts, the model's
plain-English reasons, the facts panel and the retrieved passages. It never contains the
claimant's name or contact details, age, sex, marital status or anything from the truth schema.
Citations look like [G1]; any marker that doesn't match a retrieved passage is removed.
"""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, ConfigDict
from sqlalchemy import select
from sqlalchemy.orm import Session

from claims_core.embeddings import Embedder
from claims_core.models import GuidelineChunk

PROMPT_VERSION = "brief-v1"
TOP_K = 4

SYSTEM = """You write short investigation briefs for an auto insurer's claims team.

Rules:
- Use only the facts and guideline passages given. Do not invent facts, people, amounts or events.
- Cite guideline passages inline with their marker, for example [G2], right after the statement they support. Only cite markers you were given.
- The risk tier ranks claims for attention; it is not a finding of fraud. Never say a claim is fraudulent, never recommend a decision, and never give a probability or percentage chance of fraud.
- Do not mention the claimant's age, sex, marital status or any other personal characteristic.
- Write dollar amounts like $4,200. Use plain English an adjuster would use, no model jargon.

Format (markdown, under 220 words):
**Summary**: two or three sentences.
**What stands out**: three to five bullet points.
**Suggested next steps**: two to four bullet points."""


class Passage(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    marker: str
    chunk_id: int
    doc_title: str
    section: str
    text: str


class BriefInput(BaseModel):
    """Everything a brief may be based on. Nothing else is allowed in."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    claim_number: str
    tier: str
    percentile: int
    reasons: list[str]
    claim_amount: float
    coverage: str
    vehicle: str
    accident_area: str
    fault: str
    police_report_filed: bool
    witness_present: bool
    description: str
    facts: list[str]
    red_flags: list[str]
    passages: list[Passage]


def retrieval_query(reasons: list[str], red_flags: list[str], description: str) -> str:
    return " ".join([*reasons, *red_flags, description])


def retrieve(session: Session, embedder: Embedder, query: str, k: int = TOP_K) -> list[Passage]:
    vec = embedder.embed([query])[0]
    rows = session.scalars(
        select(GuidelineChunk)
        .where(GuidelineChunk.retrievable.is_(True), GuidelineChunk.embedding.is_not(None))
        .order_by(GuidelineChunk.embedding.cosine_distance(vec))
        .limit(k)
    ).all()
    return [
        Passage(
            marker=f"G{i}",
            chunk_id=c.id,
            doc_title=c.doc_title,
            section=c.section_path.split(" › ")[-1],
            text=c.text,
        )
        for i, c in enumerate(rows, start=1)
    ]


def build_user_prompt(b: BriefInput) -> str:
    fault = {"policy_holder": "policyholder (our customer)", "third_party": "the other driver"}.get(
        b.fault, "not yet determined"
    )
    lines = [
        f"Claim {b.claim_number}",
        f"- Risk tier: {b.tier} (higher risk than {b.percentile}% of claims). This ranks the claim; it is not a finding.",
        "- Main factors raising the risk: "
        + ("; ".join(b.reasons) if b.reasons else "none stand out"),
        f"- Amount claimed: ${b.claim_amount:,.0f}; cover: {b.coverage}; vehicle: {b.vehicle}",
        f"- At fault according to the report: {fault}; police report: {'yes' if b.police_report_filed else 'no'}; "
        f"independent witness: {'yes' if b.witness_present else 'no'}; area: {b.accident_area.lower()}",
        f"- Claimant's description: {b.description}",
        "- Facts from the claim file:",
        *[f"  - {f}" for f in b.facts],
        "- Guideline red flags that apply: " + ("; ".join(b.red_flags) if b.red_flags else "none"),
        "",
        "Guideline passages you may cite:",
    ]
    for p in b.passages:
        lines += [f"[{p.marker}] {p.doc_title}, {p.section}:", p.text, ""]
    lines.append("Write the brief.")
    return "\n".join(lines)


MARKER = re.compile(r"\[(G\d+)\]")


def validate_citations(
    text: str, passages: list[Passage]
) -> tuple[str, list[dict[str, Any]], list[str]]:
    """Drop markers that don't match a retrieved passage. Returns (text, cited passages, dropped markers)."""
    valid = {p.marker: p for p in passages}
    dropped: list[str] = []

    def fix(m: re.Match[str]) -> str:
        if m.group(1) in valid:
            return m.group(0)
        dropped.append(m.group(1))
        return ""

    clean = MARKER.sub(fix, text)
    clean = re.sub(r"[ \t]+([.,;:])", r"\1", clean)
    cited_markers = list(dict.fromkeys(MARKER.findall(clean)))
    cited = [valid[m].model_dump() for m in cited_markers]
    return clean.strip(), cited, dropped


def template_brief(b: BriefInput) -> tuple[str, list[dict[str, Any]]]:
    """Deterministic brief from the same inputs, citing the top passages."""
    cite = [p for p in b.passages[:2]]
    marks = "".join(f" [{p.marker}]" for p in cite)
    tier_word = {"high": "High", "medium": "Medium", "low": "Low"}.get(b.tier, b.tier)
    lines = [
        f"**Summary**: {tier_word}-tier claim for ${b.claim_amount:,.0f} on {b.coverage.lower()} cover ({b.vehicle}). "
        f"It ranks higher than {b.percentile}% of claims; the tier is a reason to look, not a finding.",
        "",
        "**What stands out**:",
        *[f"- {r}" for r in b.reasons[:3]],
        *[f"- Guideline flag: {f}" for f in b.red_flags[:2]],
        "",
        "**Suggested next steps**:",
        f"- Check the claim against the relevant guidance{marks}.",
        "- Confirm the accident details with the claimant and request supporting documents.",
    ]
    if not b.police_report_filed:
        lines.append(
            "- Ask whether the accident was reported to the police and obtain the report number if so."
        )
    return "\n".join(lines), [p.model_dump() for p in cite]
