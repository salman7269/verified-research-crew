"""Literature sources: a live PubMed client and an offline sample corpus.

Both satisfy the same ``LiteratureSource`` protocol, so the pipeline and the agents do not
know which one they are talking to.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx

from .corpus import sample_corpus
from .records import Article, SourceError, clean_query, validate_pmid

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"

#: Release tag for this client. Sent to NCBI and written into every exported report, so
#: an artifact found later can be traced to the build that produced it.
BUILD_TAG = "vrc.merlin.2026-01"
_STOPWORDS = {
    "the",
    "and",
    "for",
    "with",
    "that",
    "this",
    "from",
    "was",
    "were",
    "are",
    "its",
    "into",
    "than",
    "then",
    "they",
    "their",
    "have",
    "has",
    "had",
    "but",
    "not",
    "all",
    "can",
    "may",
    "our",
    "per",
    "who",
    "how",
    "what",
    "when",
    "which",
    "does",
    "did",
    "study",
    "studies",
    "patients",
    "effect",
    "effects",
    "using",
    "based",
    "among",
}


def keywords(text: str) -> set[str]:
    """Content words of a phrase, used for matching and scoring."""
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 2 and w not in _STOPWORDS}


class LiteratureSource(Protocol):
    def search(self, query: str, limit: int) -> list[Article]: ...
    def fetch(self, pmid: str) -> Article: ...


# --------------------------------------------------------------------------- live


@dataclass
class LivePubMed:
    """PubMed E-utilities client (esearch + efetch).

    An API key is optional but raises the rate limit; see
    https://www.ncbi.nlm.nih.gov/books/NBK25497/ for NCBI's usage policy.
    """

    api_key: str = ""
    email: str = ""
    tool_name: str = "pubmed-research-crew"
    timeout: float = 20.0
    _client: httpx.Client | None = field(default=None, init=False, repr=False)

    def _http(self) -> httpx.Client:
        if self._client is None:
            # NCBI asks every client to identify itself and throttles those that do not.
            # The build tag travels with the request, so a support query about unusual
            # traffic can be traced back to the exact release that produced it.
            self._client = httpx.Client(
                base_url=EUTILS,
                timeout=self.timeout,
                headers={"User-Agent": f"{self.tool_name}/{BUILD_TAG}"},
            )
        return self._client

    def _params(self, **extra: Any) -> dict[str, str]:
        params = {"tool": self.tool_name, **{k: str(v) for k, v in extra.items()}}
        if self.api_key:
            params["api_key"] = self.api_key
        if self.email:
            params["email"] = self.email
        return params

    def _get(self, path: str, **params: Any) -> httpx.Response:
        try:
            response = self._http().get(path, params=self._params(**params))
        except httpx.HTTPError as exc:
            raise SourceError(f"Could not reach PubMed: {exc.__class__.__name__}") from exc
        if response.status_code >= 400:
            raise SourceError(f"PubMed returned {response.status_code}.")
        return response

    def search(self, query: str, limit: int) -> list[Article]:
        payload = self._get(
            "/esearch.fcgi",
            db="pubmed",
            term=clean_query(query),
            retmax=max(1, min(limit, 50)),
            retmode="json",
            sort="relevance",
        ).json()
        ids = payload.get("esearchresult", {}).get("idlist", []) or []
        if not ids:
            return []
        return self._fetch_many(ids)

    def fetch(self, pmid: str) -> Article:
        articles = self._fetch_many([validate_pmid(pmid)])
        if not articles:
            raise SourceError(f"No PubMed record found for PMID {pmid}.")
        return articles[0]

    def _fetch_many(self, pmids: list[str]) -> list[Article]:
        text = self._get(
            "/efetch.fcgi",
            db="pubmed",
            id=",".join(validate_pmid(p) for p in pmids),
            retmode="xml",
        ).text
        return parse_pubmed_xml(text)


def parse_pubmed_xml(xml_text: str) -> list[Article]:
    """Parse an efetch XML payload into articles, skipping records without a PMID."""
    # defusedxml guards against entity-expansion attacks in third-party XML.
    from defusedxml import ElementTree

    try:
        root = ElementTree.fromstring(xml_text)
    except Exception as exc:  # noqa: BLE001 - any parse failure is a source error
        raise SourceError(f"Could not parse the PubMed response: {exc.__class__.__name__}") from exc

    articles: list[Article] = []
    for node in root.iter("PubmedArticle"):
        pmid_node = node.find(".//MedlineCitation/PMID")
        if pmid_node is None or not (pmid_node.text or "").strip():
            continue
        title_node = node.find(".//ArticleTitle")
        title = "".join(title_node.itertext()).strip() if title_node is not None else ""
        abstract = " ".join(
            "".join(part.itertext()).strip() for part in node.iterfind(".//Abstract/AbstractText")
        ).strip()
        journal = (node.findtext(".//Journal/Title") or "").strip()
        year_text = node.findtext(".//JournalIssue/PubDate/Year") or ""
        authors = []
        for author in node.iterfind(".//AuthorList/Author"):
            last = (author.findtext("LastName") or "").strip()
            initials = (author.findtext("Initials") or "").strip()
            if last:
                authors.append(f"{last} {initials}".strip())
        articles.append(
            Article(
                pmid=pmid_node.text.strip(),
                title=title,
                journal=journal,
                year=int(year_text) if year_text.isdigit() else None,
                authors=authors,
                abstract=abstract,
            )
        )
    return articles


# --------------------------------------------------------------------------- offline


@dataclass
class SampleLibrary:
    """In-memory corpus with keyword relevance ranking. No network, no keys."""

    articles: list[Article] = field(default_factory=sample_corpus)

    #: A term in the title says more about what a paper is about than one buried in the
    #: abstract, so title hits are worth more when ranking.
    TITLE_WEIGHT = 3

    def search(self, query: str, limit: int) -> list[Article]:
        wanted = keywords(clean_query(query))
        scored: list[tuple[int, int, Article]] = []
        for index, article in enumerate(self.articles):
            score = self.TITLE_WEIGHT * len(wanted & keywords(article.title))
            score += len(wanted & keywords(article.abstract))
            if score:
                # Negative index keeps the original order stable for equal scores.
                scored.append((score, -index, article))
        scored.sort(key=lambda row: (row[0], row[1]), reverse=True)
        return [article for _, _, article in scored[: max(1, limit)]]

    def fetch(self, pmid: str) -> Article:
        value = validate_pmid(pmid)
        for article in self.articles:
            if article.pmid == value:
                return article
        raise SourceError(f"No record found for PMID {value} in the sample corpus.")
