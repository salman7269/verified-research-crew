"""Shared record types for retrieved literature."""

from __future__ import annotations

import re

from pydantic import BaseModel, Field

PMID_PATTERN = re.compile(r"^\d{1,9}$")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


class SourceError(RuntimeError):
    """Raised when a literature source rejects a request or returns something unexpected."""


class Article(BaseModel):
    """One retrieved publication."""

    pmid: str
    title: str
    journal: str = ""
    year: int | None = None
    authors: list[str] = Field(default_factory=list)
    abstract: str = ""

    @property
    def citation(self) -> str:
        lead = self.authors[0] if self.authors else "Unknown"
        suffix = " et al." if len(self.authors) > 1 else ""
        year = self.year or "n.d."
        return f"{lead}{suffix} ({year}). {self.title}. {self.journal}. PMID {self.pmid}"

    @property
    def url(self) -> str:
        return f"https://pubmed.ncbi.nlm.nih.gov/{self.pmid}/"

    def sentences(self) -> list[str]:
        """Abstract split into sentences, used for evidence lookup."""
        text = " ".join(self.abstract.split())
        return [s.strip() for s in _SENTENCE_END.split(text) if s.strip()]


def validate_pmid(pmid: str) -> str:
    """Accept only digit-only PMIDs, so caller text never reaches a query string."""
    value = str(pmid).strip()
    if not PMID_PATTERN.match(value):
        raise SourceError(f"'{pmid}' is not a valid PMID (expected up to 9 digits).")
    return value


def clean_query(text: str) -> str:
    """Strip characters that have meaning in PubMed query syntax."""
    cleaned = re.sub(r"[\[\]()\"]+", " ", text)
    cleaned = " ".join(cleaned.split())
    if not cleaned:
        raise SourceError("Search query is empty.")
    return cleaned[:300]
