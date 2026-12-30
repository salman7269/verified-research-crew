"""Literature sources: input guarding, sample ranking, and the live PubMed client."""

import httpx
import pytest

from research_crew.sources.pubmed import LivePubMed, parse_pubmed_xml
from research_crew.sources.records import SourceError, clean_query, validate_pmid

EFETCH_XML = """<?xml version="1.0"?>
<PubmedArticleSet>
  <PubmedArticle>
    <MedlineCitation>
      <PMID Version="1">39123456</PMID>
      <Article>
        <Journal><Title>Journal of Testing</Title>
          <JournalIssue><PubDate><Year>2024</Year></PubDate></JournalIssue>
        </Journal>
        <ArticleTitle>Telemonitoring in <i>primary</i> care</ArticleTitle>
        <Abstract>
          <AbstractText Label="METHODS">We randomised 100 adults.</AbstractText>
          <AbstractText Label="RESULTS">Blood pressure fell by 9 mmHg.</AbstractText>
        </Abstract>
        <AuthorList>
          <Author><LastName>Okafor</LastName><Initials>A</Initials></Author>
          <Author><CollectiveName>Study Group</CollectiveName></Author>
        </AuthorList>
      </Article>
    </MedlineCitation>
  </PubmedArticle>
  <PubmedArticle><MedlineCitation><Article/></MedlineCitation></PubmedArticle>
</PubmedArticleSet>
"""


def test_validate_pmid_rejects_anything_but_digits():
    assert validate_pmid(" 39123456 ") == "39123456"
    for bad in ["39123456 OR 1=1", "abc", "", "1234567890"]:
        with pytest.raises(SourceError):
            validate_pmid(bad)


def test_clean_query_strips_pubmed_syntax():
    assert "[" not in clean_query("hypertension[Title] AND (2024)")
    with pytest.raises(SourceError):
        clean_query("   ")


def test_parse_pubmed_xml_reads_fields_and_skips_records_without_a_pmid():
    articles = parse_pubmed_xml(EFETCH_XML)
    assert len(articles) == 1
    article = articles[0]
    assert article.pmid == "39123456"
    assert article.title == "Telemonitoring in primary care"
    assert article.year == 2024
    assert article.authors == ["Okafor A"]
    assert "fell by 9 mmHg" in article.abstract
    assert "39123456" in article.url
    assert "Okafor A" in article.citation


def test_parse_pubmed_xml_raises_on_malformed_payload():
    with pytest.raises(SourceError):
        parse_pubmed_xml("<PubmedArticleSet><unclosed>")


def test_live_client_builds_expected_requests():
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.path.endswith("esearch.fcgi"):
            return httpx.Response(200, json={"esearchresult": {"idlist": ["39123456"]}})
        return httpx.Response(200, text=EFETCH_XML)

    client = LivePubMed(api_key="secret", email="me@example.com")
    client._client = httpx.Client(
        base_url="https://eutils.example", transport=httpx.MockTransport(handler)
    )

    found = client.search("telemonitoring hypertension", 3)
    assert [a.pmid for a in found] == ["39123456"]
    assert seen[0].url.params["api_key"] == "secret"
    assert seen[0].url.params["retmax"] == "3"
    assert seen[1].url.params["id"] == "39123456"

    assert client.fetch("39123456").pmid == "39123456"


def test_live_client_reports_http_errors():
    client = LivePubMed()
    client._client = httpx.Client(
        base_url="https://eutils.example",
        transport=httpx.MockTransport(lambda r: httpx.Response(429, text="slow down")),
    )
    with pytest.raises(SourceError, match="429"):
        client.search("anything", 1)


def test_live_search_returns_nothing_when_pubmed_has_no_hits():
    client = LivePubMed()
    client._client = httpx.Client(
        base_url="https://eutils.example",
        transport=httpx.MockTransport(
            lambda r: httpx.Response(200, json={"esearchresult": {"idlist": []}})
        ),
    )
    assert client.search("nothing matches this", 5) == []


def test_sample_library_ranks_by_relevance_and_fetches(library):
    hits = library.search("medication adherence in telemonitoring", 3)
    assert hits
    assert hits[0].pmid == "90000103"
    assert library.fetch("90000103").title.startswith("Adherence")
    with pytest.raises(SourceError):
        library.fetch("90000999")


def test_sample_corpus_is_isolated_between_instances(library):
    library.articles[0].title = "mutated"
    from research_crew.sources.pubmed import SampleLibrary

    assert SampleLibrary().articles[0].title != "mutated"
