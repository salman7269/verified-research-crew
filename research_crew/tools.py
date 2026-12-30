"""CrewAI tools. Each one wraps a deterministic function from the core, so an agent can
search, read, extract and verify, but cannot invent a source or a finding.
"""

from __future__ import annotations

import json
from typing import Any

from crewai.tools import BaseTool
from pydantic import BaseModel, Field

from .extraction import extract_findings
from .sources.pubmed import LiteratureSource
from .sources.records import Article, SourceError
from .validation import CheckedClaim, Claim, check_claim


class _SearchArgs(BaseModel):
    query: str = Field(description="Plain-language search phrase")
    limit: int = Field(default=5, ge=1, le=20, description="How many articles to return")


class _PmidArgs(BaseModel):
    pmid: str = Field(description="PubMed ID of an article already returned by the search")


class _VerifyArgs(BaseModel):
    claim: str = Field(description="The exact sentence you intend to publish")
    pmid: str = Field(description="PubMed ID of the article that supports it")


def _dump(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2)


class LiteratureToolset:
    """Builds tools bound to one source and one shared retrieval cache.

    The cache is what verification checks against, so a claim can only cite an article the
    crew actually retrieved in this run.
    """

    def __init__(self, source: LiteratureSource) -> None:
        self.source = source
        self.retrieved: dict[str, Article] = {}
        # Every verification the crew ran, in order, so the report is built from what the
        # agents actually checked rather than from what they claimed afterwards.
        self.checked: list[CheckedClaim] = []

    # -- individual tools ---------------------------------------------------

    def search(self) -> BaseTool:
        toolset = self

        class SearchLiterature(BaseTool):
            name: str = "search_literature"
            description: str = (
                "Search the literature for a plain-language phrase. Returns PMID, title, journal "
                "and year for each hit. Always start here; you may only cite what this returns."
            )
            args_schema: type[BaseModel] = _SearchArgs

            def _run(self, query: str, limit: int = 5) -> str:
                try:
                    articles = toolset.source.search(query, limit)
                except SourceError as exc:
                    return f"Search failed: {exc}"
                for article in articles:
                    toolset.retrieved[article.pmid] = article
                if not articles:
                    return "No articles matched. Try a broader phrase."
                return _dump(
                    [
                        {
                            "pmid": a.pmid,
                            "title": a.title,
                            "journal": a.journal,
                            "year": a.year,
                        }
                        for a in articles
                    ]
                )

        return SearchLiterature()

    def read(self) -> BaseTool:
        toolset = self

        class ReadArticle(BaseTool):
            name: str = "read_article"
            description: str = "Return the full abstract of one article by PMID."
            args_schema: type[BaseModel] = _PmidArgs

            def _run(self, pmid: str) -> str:
                try:
                    article = toolset.retrieved.get(pmid) or toolset.source.fetch(pmid)
                except SourceError as exc:
                    return f"Could not read PMID {pmid}: {exc}"
                toolset.retrieved[article.pmid] = article
                return _dump(
                    {
                        "pmid": article.pmid,
                        "title": article.title,
                        "citation": article.citation,
                        "abstract": article.abstract,
                    }
                )

        return ReadArticle()

    def extract(self) -> BaseTool:
        toolset = self

        class ExtractStatements(BaseTool):
            name: str = "extract_statements"
            description: str = (
                "Return the result and conclusion sentences stated in one article's abstract, "
                "verbatim, with any figures they contain. Use these as the basis for claims."
            )
            args_schema: type[BaseModel] = _PmidArgs

            def _run(self, pmid: str) -> str:
                try:
                    article = toolset.retrieved.get(pmid) or toolset.source.fetch(pmid)
                except SourceError as exc:
                    return f"Could not read PMID {pmid}: {exc}"
                toolset.retrieved[article.pmid] = article
                findings = extract_findings(article)
                if not findings:
                    return f"PMID {pmid} states no result or conclusion sentence."
                return _dump([f.model_dump(exclude={"key"}) for f in findings])

        return ExtractStatements()

    def verify(self) -> BaseTool:
        toolset = self

        class VerifyClaim(BaseTool):
            name: str = "verify_claim"
            description: str = (
                "Check one claim against the abstract it cites. Returns a verdict of supported, "
                "partially_supported, unsupported or source_not_found, with the matching "
                "sentence. Run this on every claim before you report it."
            )
            args_schema: type[BaseModel] = _VerifyArgs

            def _run(self, claim: str, pmid: str) -> str:
                checked = check_claim(Claim(text=claim, pmid=pmid), toolset.retrieved)
                toolset.checked.append(checked)
                return _dump(
                    {
                        "verdict": checked.verdict.value,
                        "term_overlap": checked.term_overlap,
                        "missing_numbers": checked.missing_numbers,
                        "evidence": checked.evidence,
                        "note": checked.note,
                    }
                )

        return VerifyClaim()

    def all_tools(self) -> list[BaseTool]:
        return [self.search(), self.read(), self.extract(), self.verify()]
