"""The multi-agent crew: four roles, one shared toolset, one verified report."""

from __future__ import annotations

from crewai import Agent, Crew, Process, Task

from .config import Settings
from .llm import build_llm
from .report import Report
from .sources.pubmed import LiteratureSource, LivePubMed, SampleLibrary
from .tools import LiteratureToolset


def build_source(settings: Settings) -> LiteratureSource:
    if settings.source == "sample":
        return SampleLibrary()
    return LivePubMed(api_key=settings.pubmed_api_key, email=settings.pubmed_email)


def build_agents(toolset: LiteratureToolset, llm) -> list[Agent]:  # noqa: ANN001 - any BaseLLM
    search, read, extract, verify = toolset.all_tools()
    common = {"llm": llm, "allow_delegation": False, "verbose": False}

    scout = Agent(
        role="Literature scout",
        goal="Find the publications that actually bear on the research question.",
        backstory=(
            "You search literature for a living. You prefer a few directly relevant papers over "
            "many loosely related ones, and you never cite anything the search did not return."
        ),
        tools=[search, read],
        **common,
    )
    analyst = Agent(
        role="Evidence analyst",
        goal="Pull out exactly what each paper states, with its figures, and nothing more.",
        backstory=(
            "You read abstracts closely. You quote what the authors wrote rather than "
            "paraphrasing it into something stronger, and you keep every number attached to "
            "the paper it came from."
        ),
        tools=[read, extract],
        **common,
    )
    checker = Agent(
        role="Fact checker",
        goal="Verify every claim against the abstract it cites before it can be published.",
        backstory=(
            "You assume a claim is wrong until the cited abstract says otherwise. You care "
            "especially about reversed findings and figures that appear nowhere in the source."
        ),
        tools=[verify],
        **common,
    )
    writer = Agent(
        role="Science writer",
        goal="Write a short, honest summary of what the verified evidence supports.",
        backstory=(
            "You write for a technical reader who wants the state of the evidence, including "
            "where it disagrees with itself. You never add a finding that was not verified."
        ),
        tools=[],
        **common,
    )
    return [scout, analyst, checker, writer]


def build_tasks(question: str, agents: list[Agent], limit: int) -> list[Task]:
    scout, analyst, checker, writer = agents
    find = Task(
        description=(
            f"Research question: {question}\n"
            f"Search the literature and select up to {limit} publications that bear on it "
            "directly. Report the PMID and title of each."
        ),
        expected_output="A list of the selected PMIDs with their titles.",
        agent=scout,
    )
    read = Task(
        description=(
            "For each selected publication, extract the result and conclusion sentences it "
            "states, verbatim, keeping the figures attached to the PMID they came from."
        ),
        expected_output="The stated findings, grouped by PMID.",
        agent=analyst,
        context=[find],
    )
    check = Task(
        description=(
            "Verify each extracted finding against the abstract it cites. Report the verdict "
            "for each. Do not try to rescue a finding that fails; report it as flagged."
        ),
        expected_output="A verdict for each candidate claim.",
        agent=checker,
        context=[read],
    )
    write = Task(
        description=(
            f"Write a short summary answering: {question}\n"
            "Use only findings that were verified. Where the verified evidence disagrees, say "
            "so plainly. Three to six sentences, no bullet points, no invented figures."
        ),
        expected_output="A short prose summary of the verified evidence.",
        agent=writer,
        context=[check],
    )
    return [find, read, check, write]


def run_crew(question: str, settings: Settings) -> Report:
    """Run the four agents and build a report from what they actually verified."""
    source = build_source(settings)
    toolset = LiteratureToolset(source)
    llm = build_llm(settings, toolset=toolset)
    agents = build_agents(toolset, llm)
    tasks = build_tasks(question, agents, settings.max_articles)

    crew = Crew(agents=agents, tasks=tasks, process=Process.sequential, verbose=settings.verbose)
    output = crew.kickoff()

    return Report(
        question=question,
        summary=str(output.raw).strip(),
        source_name="sample corpus" if settings.source == "sample" else "PubMed",
        articles=list(toolset.retrieved.values()),
        claims=toolset.checked,
    )
