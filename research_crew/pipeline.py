"""The deterministic pipeline: search, extract, verify, report, with no model in the loop.

This is the path the tests cover and the baseline the crew is measured against. It answers
the question "what does the evidence actually say" without any generation step, so any
difference between this and the crew's report is the model's contribution.
"""

from __future__ import annotations

from .config import Settings
from .crew import build_source
from .extraction import extract_findings
from .report import Report
from .validation import Claim, check_all


def run_pipeline(question: str, settings: Settings) -> Report:
    source = build_source(settings)
    articles = source.search(question, settings.max_articles)

    claims = [
        Claim(text=finding.statement, pmid=finding.pmid)
        for article in articles
        for finding in extract_findings(article, 2)
    ]
    checked = check_all(claims, articles, settings.verification_threshold)

    supported = [c for c in checked if c.ok]
    if supported:
        lead = supported[0].claim.text
        summary = (
            f"{len(supported)} of {len(checked)} candidate claims were verified against their "
            f"cited abstract. The clearest supported finding: {lead}"
        )
    else:
        summary = "No candidate claim could be verified against its cited abstract."

    return Report(
        question=question,
        summary=summary,
        source_name="sample corpus" if settings.source == "sample" else "PubMed",
        articles=articles,
        claims=checked,
    )
