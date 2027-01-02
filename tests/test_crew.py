"""The agent layer: tools, the shared retrieval cache, and a full offline crew run."""

import json

from research_crew.crew import build_agents, build_source, build_tasks, run_crew
from research_crew.llm import build_llm
from research_crew.pipeline import run_pipeline


def run_tool(toolset, name: str, **kwargs):
    tool = next(t for t in toolset.all_tools() if t.name == name)
    return tool.run(**kwargs)


def test_search_tool_fills_the_retrieval_cache(toolset):
    payload = json.loads(run_tool(toolset, "search_literature", query="telemonitoring", limit=3))
    assert payload
    assert {row["pmid"] for row in payload} <= set(toolset.retrieved)


def test_read_tool_returns_the_abstract(toolset):
    payload = json.loads(run_tool(toolset, "read_article", pmid="90000101"))
    assert payload["pmid"] == "90000101"
    assert "11.4 mmHg" in payload["abstract"]


def test_extract_tool_returns_stated_findings(toolset):
    payload = json.loads(run_tool(toolset, "extract_statements", pmid="90000103"))
    assert payload
    assert all(row["pmid"] == "90000103" for row in payload)


def test_verify_tool_rejects_a_claim_about_an_unretrieved_article(toolset):
    payload = json.loads(run_tool(toolset, "verify_claim", claim="Anything.", pmid="90000101"))
    assert payload["verdict"] == "source_not_found"


def test_verify_tool_records_every_check(toolset):
    run_tool(toolset, "search_literature", query="adherence telemonitoring", limit=5)
    run_tool(
        toolset,
        "verify_claim",
        claim="Telemonitoring improved medication adherence significantly.",
        pmid="90000103",
    )
    run_tool(
        toolset,
        "verify_claim",
        claim="Mean adherence was 78 percent in telemonitoring cohorts.",
        pmid="90000103",
    )
    assert [c.verdict.value for c in toolset.checked] == ["unsupported", "supported"]


def test_tools_report_errors_instead_of_raising(toolset):
    assert "Could not read" in run_tool(toolset, "read_article", pmid="90000999")
    assert "not a valid PMID" in run_tool(toolset, "extract_statements", pmid="not-a-pmid")
    assert "No articles matched" in run_tool(toolset, "search_literature", query="zzzzqqqq")


def test_offline_llm_needs_no_key(settings, toolset):
    llm = build_llm(settings, toolset=toolset)
    assert llm.supports_function_calling() is False


def test_agents_and_tasks_are_wired_in_order(settings, toolset):
    agents = build_agents(toolset, build_llm(settings, toolset=toolset))
    tasks = build_tasks("Does it help?", agents, 5)
    assert [a.role for a in agents] == [
        "Literature scout",
        "Evidence analyst",
        "Fact checker",
        "Science writer",
    ]
    assert [t.agent.role for t in tasks] == [a.role for a in agents]
    # Each task after the first builds on the one before it.
    assert tasks[1].context == [tasks[0]] and tasks[3].context == [tasks[2]]
    assert "Does it help?" in tasks[0].description


def test_source_selection_follows_settings(settings):
    from research_crew.sources.pubmed import LivePubMed, SampleLibrary

    assert isinstance(build_source(settings), SampleLibrary)
    assert isinstance(build_source(settings.model_copy(update={"source": "pubmed"})), LivePubMed)


def test_pipeline_produces_a_verified_report(settings):
    report = run_pipeline("Does telemonitoring improve blood pressure control?", settings)
    assert report.articles
    assert report.claims
    assert report.accepted
    assert all(c.claim.pmid in {a.pmid for a in report.articles} for c in report.claims)


def test_full_crew_runs_offline_and_reports_only_what_it_verified(settings):
    report = run_crew("Does telemonitoring improve blood pressure control?", settings)
    assert report.articles, "the scout agent retrieved nothing"
    assert report.claims, "the fact checker verified nothing"
    assert report.summary
    # Every claim in the report came from an article the crew actually retrieved.
    assert all(c.claim.pmid in {a.pmid for a in report.articles} for c in report.claims)
    assert report.accepted


def test_the_offline_model_does_not_warn_about_token_counting(settings, toolset, caplog):
    """A full run made one warning per agent step, burying the report in noise.

    The base class logs whenever it falls back to estimating tokens. There is no
    provider behind the offline model and no native counter to consult, so it counts
    directly instead of announcing the fallback twenty times.
    """
    import logging

    llm = build_llm(settings, toolset=toolset)
    with caplog.at_level(logging.WARNING):
        count = llm.get_input_tokens_count("four chars here")
    assert count > 0
    assert not [r for r in caplog.records if "approximate input token" in r.getMessage()]
