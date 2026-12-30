"""Pull candidate findings out of abstracts.

Extraction is deterministic on purpose: the agents decide what to research and how to write
it up, but what counts as a stated finding comes from the text itself, so a model cannot
invent one.
"""

from __future__ import annotations

import re

from pydantic import BaseModel

from .sources.records import Article

RESULT_CUES = (
    "result",
    "results",
    "we found",
    "was associated",
    "were associated",
    "increased",
    "decreased",
    "reduced",
    "fell",
    "rose",
    "improved",
    "higher",
    "lower",
    "compared with",
    "compared to",
    "no significant",
    "not significant",
    "did not differ",
)
CONCLUSION_CUES = ("conclusion", "conclusions", "we conclude", "suggest", "suggests", "suggesting")
NUMBER = re.compile(r"\d+(?:\.\d+)?\s*(?:percent|%|mmHg|units|QALY|times|fold)?", re.IGNORECASE)
_SECTION_LABEL = re.compile(
    r"^(background|methods?|objectives?|purpose|results?|conclusions?|findings?)\s*[:.]\s*",
    re.IGNORECASE,
)


class Finding(BaseModel):
    """One statement taken verbatim from an abstract, with its provenance."""

    pmid: str
    kind: str  # "result" or "conclusion"
    statement: str
    numbers: list[str] = []
    hedged: bool = False

    @property
    def key(self) -> str:
        return f"{self.pmid}:{self.statement[:60]}"


HEDGES = (
    "may",
    "might",
    "could",
    "suggest",
    "suggests",
    "suggesting",
    "appears",
    "possible",
    "does not establish",
    "cannot establish",
    "not establish causation",
)
# Word-boundary matching, so trailing punctuation does not hide a hedge.
HEDGES_RE = re.compile(r"\b(?:" + "|".join(re.escape(h) for h in HEDGES) + r")\b", re.IGNORECASE)


def strip_section_label(sentence: str) -> str:
    return _SECTION_LABEL.sub("", sentence).strip()


def classify(sentence: str) -> str | None:
    """Return 'conclusion', 'result', or None for sentences that state neither."""
    lowered = sentence.lower()
    if any(cue in lowered for cue in CONCLUSION_CUES):
        return "conclusion"
    if any(cue in lowered for cue in RESULT_CUES):
        return "result"
    return None


def extract_findings(article: Article, limit: int = 4) -> list[Finding]:
    """Findings stated in an abstract, conclusions first, then results.

    Sentences that only describe background or method are left out.
    """
    findings: list[Finding] = []
    for raw in article.sentences():
        # Classify on the raw sentence: the "Conclusions:" label is the strongest signal
        # there is, and stripping it first would throw that away.
        kind = classify(raw)
        sentence = strip_section_label(raw)
        if kind is None or len(sentence) < 25:
            continue
        findings.append(
            Finding(
                pmid=article.pmid,
                kind=kind,
                statement=sentence,
                numbers=[m.group(0).strip() for m in NUMBER.finditer(sentence)],
                hedged=bool(HEDGES_RE.search(sentence)),
            )
        )
    # Conclusions carry the author's own summary, so they lead.
    findings.sort(key=lambda f: 0 if f.kind == "conclusion" else 1)
    return findings[:limit]


def extract_all(articles: list[Article], per_article: int = 4) -> list[Finding]:
    out: list[Finding] = []
    for article in articles:
        out.extend(extract_findings(article, per_article))
    return out
