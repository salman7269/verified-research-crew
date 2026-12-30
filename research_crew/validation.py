"""Check every claim against the source it cites.

This is the step that makes the output usable. A claim is only accepted when the cited
article exists in the retrieved set, the claim's content words appear in that abstract, and
every number in the claim appears there too. Anything else is flagged rather than dropped,
so a reviewer can see what the model asserted and why it failed.
"""

from __future__ import annotations

import re
from enum import StrEnum

from pydantic import BaseModel

from .sources.pubmed import keywords
from .sources.records import Article

NUMBER = re.compile(r"\d+(?:\.\d+)?")
NEGATIONS = {"no", "not", "never", "without", "failed", "absent"}


class Verdict(StrEnum):
    SUPPORTED = "supported"
    PARTIAL = "partially_supported"
    UNSUPPORTED = "unsupported"
    NO_SOURCE = "source_not_found"


class Claim(BaseModel):
    """A statement the pipeline wants to publish, with the PMID it rests on."""

    text: str
    pmid: str


class CheckedClaim(BaseModel):
    claim: Claim
    verdict: Verdict
    term_overlap: float
    missing_numbers: list[str] = []
    unsupported_terms: list[str] = []
    evidence: str = ""
    note: str = ""

    @property
    def ok(self) -> bool:
        return self.verdict is Verdict.SUPPORTED


_SUFFIXES = ("ingly", "edly", "ing", "ies", "ied", "es", "ed", "s")


def stem(word: str) -> str:
    """Crude suffix stripping, enough to treat 'reduce', 'reduced' and 'reduces' alike.

    Deliberately not a full stemmer: it must not collapse words that mean different things.
    """
    for suffix in _SUFFIXES:
        if len(word) - len(suffix) >= 4 and word.endswith(suffix):
            trimmed = word[: -len(suffix)]
            return trimmed[:-1] if trimmed.endswith(("i",)) else trimmed
    return word


def _matches(term: str, tokens: set[str]) -> bool:
    """True when the term appears in the tokens, allowing for inflection."""
    return term in tokens or stem(term) in {stem(t) for t in tokens}


def unsupported_terms(claim_text: str, article: Article) -> list[str]:
    """Content words of the claim that appear nowhere in the abstract.

    A claim whose decisive word is absent is asserting something the source never said, even
    when the surrounding nouns all match. That is the case plain overlap scoring misses.
    """
    tokens = keywords(article.abstract) | keywords(article.title)
    return sorted(t for t in keywords(claim_text) if not _matches(t, tokens))


def best_evidence(claim_text: str, article: Article) -> tuple[str, float]:
    """The abstract sentence that shares most content words with the claim."""
    wanted = keywords(claim_text)
    if not wanted:
        return "", 0.0
    best, best_score = "", 0.0
    for sentence in article.sentences():
        overlap = len(wanted & keywords(sentence)) / len(wanted)
        if overlap > best_score:
            best, best_score = sentence, overlap
    return best, best_score


def _negated(text: str) -> bool:
    return bool(NEGATIONS & set(re.findall(r"[a-z']+", text.lower())))


def _normalise(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text.lower()).split())


def _clauses(text: str) -> list[str]:
    """Split on commas and conjunctions that usually introduce a separate assertion."""
    parts = re.split(r",| but | although | whereas | while ", text)
    return [p.strip() for p in parts if p.strip()]


def quotes_source(claim_text: str, article: Article) -> bool:
    """True when the claim is a verbatim span of the abstract, ignoring case and punctuation.

    A claim that quotes its source cannot contradict it, so this short-circuits the
    heuristics below rather than letting them second-guess the author's own words.
    """
    normalised = _normalise(claim_text)
    return len(normalised) > 20 and normalised in _normalise(article.abstract)


def flipped_polarity(claim_text: str, evidence: str) -> bool:
    """True when a clause of the claim disagrees on negation with the clause it matches.

    Catches the common failure where a model reports 'improved adherence' from an abstract
    that said adherence did not improve. Clauses are aligned before comparing, because a
    long result sentence often negates something further along ("78 percent ..., a
    difference that was not significant") that the claim never touches.
    """
    evidence_clauses = _clauses(evidence) or [evidence]
    for clause in _clauses(claim_text) or [claim_text]:
        wanted = keywords(clause)
        if not wanted:
            continue
        best = max(evidence_clauses, key=lambda c: len(wanted & keywords(c)))
        # Only judge a pair that genuinely corresponds.
        if len(wanted & keywords(best)) / len(wanted) < 0.5:
            continue
        if _negated(clause) != _negated(best):
            return True
    return False


def check_claim(claim: Claim, articles: dict[str, Article], threshold: float = 0.5) -> CheckedClaim:
    article = articles.get(claim.pmid)
    if article is None:
        return CheckedClaim(
            claim=claim,
            verdict=Verdict.NO_SOURCE,
            term_overlap=0.0,
            note=f"PMID {claim.pmid} is not in the retrieved set.",
        )

    evidence, overlap = best_evidence(claim.text, article)
    missing = [n for n in NUMBER.findall(claim.text) if n not in article.abstract]
    absent = unsupported_terms(claim.text, article)

    if quotes_source(claim.text, article):
        return CheckedClaim(
            claim=claim,
            verdict=Verdict.SUPPORTED,
            term_overlap=round(overlap, 3),
            evidence=evidence,
            note="Quoted verbatim from the abstract.",
        )

    if overlap < threshold:
        verdict, note = Verdict.UNSUPPORTED, "The cited abstract does not state this."
    elif absent:
        verdict, note = (
            Verdict.UNSUPPORTED,
            f"The abstract never mentions: {', '.join(absent)}.",
        )
    elif flipped_polarity(claim.text, evidence):
        verdict, note = Verdict.UNSUPPORTED, "The abstract states the opposite of this claim."
    elif missing:
        verdict, note = Verdict.PARTIAL, f"Figures not found in the abstract: {', '.join(missing)}."
    else:
        verdict, note = Verdict.SUPPORTED, ""

    return CheckedClaim(
        claim=claim,
        verdict=verdict,
        term_overlap=round(overlap, 3),
        missing_numbers=missing,
        unsupported_terms=absent,
        evidence=evidence,
        note=note,
    )


def check_all(
    claims: list[Claim], articles: list[Article], threshold: float = 0.5
) -> list[CheckedClaim]:
    index = {a.pmid: a for a in articles}
    return [check_claim(c, index, threshold) for c in claims]
