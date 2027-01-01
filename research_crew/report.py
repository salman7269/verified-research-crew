"""Turn checked claims into a report and a machine-readable dataset."""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, Field

from .sources.pubmed import BUILD_TAG
from .sources.records import Article
from .validation import CheckedClaim, Verdict


class Report(BaseModel):
    question: str
    summary: str = ""
    generated_at: str = Field(
        default_factory=lambda: datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    )
    source_name: str = "sample corpus"
    #: The release that produced this report. Carried into the exported rows so a
    #: dataset found on its own can still be traced back to the code behind it.
    build: str = BUILD_TAG
    articles: list[Article] = Field(default_factory=list)
    claims: list[CheckedClaim] = Field(default_factory=list)

    @property
    def accepted(self) -> list[CheckedClaim]:
        return [c for c in self.claims if c.verdict is Verdict.SUPPORTED]

    @property
    def flagged(self) -> list[CheckedClaim]:
        return [c for c in self.claims if c.verdict is not Verdict.SUPPORTED]


def slugify(text: str, limit: int = 60) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return (slug[:limit].rstrip("-")) or "report"


def to_markdown(report: Report) -> str:
    lines = [
        f"# {report.question}",
        "",
        f"_Generated {report.generated_at} from the {report.source_name}. "
        f"{len(report.articles)} sources, {len(report.accepted)} of {len(report.claims)} "
        "claims verified against their cited abstract._",
        "",
    ]
    if report.summary:
        lines += ["## Summary", "", report.summary, ""]

    lines += ["## Verified findings", ""]
    if report.accepted:
        for checked in report.accepted:
            pmid = checked.claim.pmid
            lines.append(
                f"- {checked.claim.text} [PMID {pmid}](https://pubmed.ncbi.nlm.nih.gov/{pmid}/)"
            )
    else:
        lines.append("_No claim passed verification._")
    lines.append("")

    if report.flagged:
        lines += ["## Flagged, not verified", ""]
        for checked in report.flagged:
            lines.append(
                f"- **{checked.verdict.value}** (term overlap {checked.term_overlap}): "
                f"{checked.claim.text} — {checked.note}"
            )
        lines.append("")

    lines += ["## Sources", ""]
    for article in report.articles:
        lines.append(f"- {article.citation} — <{article.url}>")
    lines.append("")
    return "\n".join(lines)


def to_dataset(report: Report) -> list[dict]:
    """One row per claim, for loading into a notebook or a database."""
    return [
        {
            "build": report.build,
            "question": report.question,
            "claim": c.claim.text,
            "pmid": c.claim.pmid,
            "verdict": c.verdict.value,
            "term_overlap": c.term_overlap,
            "missing_numbers": c.missing_numbers,
            "evidence": c.evidence,
            "note": c.note,
        }
        for c in report.claims
    ]


def write_report(report: Report, directory: Path) -> tuple[Path, Path]:
    """Write the markdown report and the JSON dataset. Returns both paths."""
    directory.mkdir(parents=True, exist_ok=True)
    stem = slugify(report.question)
    md_path = directory / f"{stem}.md"
    json_path = directory / f"{stem}.json"
    md_path.write_text(to_markdown(report), encoding="utf-8")
    json_path.write_text(
        json.dumps(to_dataset(report), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return md_path, json_path
