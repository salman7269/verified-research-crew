# Verified literature research crew

A four-agent CrewAI pipeline that researches a question against the published literature and **refuses to report a claim it cannot trace back to the abstract it cites**. Agents search, read, extract and write; a verification step sits between them and the report, and anything that fails is flagged rather than quietly dropped.

> **About this repository.** I built multi-agent research and extraction pipelines over scientific publications in a production engagement. That code and its data belong to the client and are not here. This is an independent implementation that I wrote from scratch to show the design. It ships with a small sample corpus so it runs with no API key and no network.

## Why the verification step

An agent that summarises papers will, sooner or later, state something its source does not support. In research work that is the failure that matters, so this pipeline treats it as a first-class concern rather than a prompt instruction. Every candidate claim is checked against the abstract it cites, and the checks are deterministic code, not another model:

| What the model produced | Verdict | Why |
|---|---|---|
| "Systolic blood pressure fell by 11.4 mmHg in the telemonitoring group." | `supported` | Quoted from the cited abstract |
| "Telemonitoring improved medication adherence significantly." | `unsupported` | The abstract says adherence did **not** improve |
| "Blood pressure fell by 28.9 mmHg…" | `partially_supported` | The figure 28.9 appears nowhere in the abstract |
| "Telemonitoring cured hypertension in all patients." | `unsupported` | The abstract never mentions "cured" |
| "Telemonitoring reduces mortality in heart failure." | `unsupported` | Nothing to do with the cited abstract |
| A claim citing a PMID the crew never retrieved | `source_not_found` | Only retrieved articles can be cited |

Four rules produce those verdicts, applied in order:

1. **Provenance.** The cited PMID must be in the set the crew actually retrieved this run.
2. **Verbatim quoting.** A claim that quotes its abstract is accepted outright. It cannot contradict words it is repeating, so the heuristics below never get to second-guess the author.
3. **Vocabulary.** Every content word of the claim must appear in the abstract, allowing for inflection. This is what catches a claim whose nouns all match but whose decisive verb is invented.
4. **Figures and direction.** Numbers must appear in the source, and the claim must not reverse it. Negation is compared clause by clause, because a result sentence often negates something further along ("78 percent …, a difference that was not significant") that the claim never touches.

Each rule exists because a simpler version of this let a wrong claim through during development. The cases are locked in as tests in `tests/test_validation.py`.

## Architecture

```mermaid
flowchart LR
    Q[Research question] --> S[Literature scout]
    S -->|search_literature<br/>read_article| L[(PubMed or sample corpus)]
    S --> A[Evidence analyst]
    A -->|extract_statements| A
    A --> C[Fact checker]
    C -->|verify_claim| V{{Verification rules}}
    C --> W[Science writer]
    W --> R[Report + dataset]
    V -.flagged.-> R
```

Four agents, one shared toolset:

| Agent | Tools | Responsible for |
|---|---|---|
| Literature scout | `search_literature`, `read_article` | Finding publications that bear on the question |
| Evidence analyst | `read_article`, `extract_statements` | Pulling out what each paper states, verbatim, with its figures |
| Fact checker | `verify_claim` | Checking every candidate claim before it can be published |
| Science writer | — | Writing a summary of what survived verification |

The tools share one retrieval cache, which is what makes rule 1 hold: an agent can only cite an article a tool actually returned. Extraction is deterministic too, so a model chooses *what to research* and *how to write it up*, but not *what a paper says*.

There is also a `--mode pipeline` path that runs search, extraction and verification with no model at all. It is the baseline the crew is measured against: anything the crew adds beyond it is the model's contribution, and the same verification applies to both.

## Project structure

```
research_crew/
  crew.py          the four agents, their tasks, and the run
  tools.py         CrewAI tools over the deterministic core, sharing one retrieval cache
  llm.py           provider factory (OpenAI, Anthropic, Azure) and the offline scripted stub
  extraction.py    result and conclusion sentences, taken verbatim from abstracts
  validation.py    the four verification rules
  report.py        markdown report and JSON dataset
  pipeline.py      the no-model baseline
  sources/
    pubmed.py      live E-utilities client and the offline sample library
    corpus.py      the bundled sample corpus
tests/             48 tests, no network and no keys needed
```

## Quick start (no keys needed)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env

python -m research_crew "Does telemonitoring improve blood pressure control and adherence?"
```

That runs the four agents against the bundled corpus with the offline model and writes `reports/<question>.md` and `reports/<question>.json`. Add `--verbose` to watch the agents work, or `--mode pipeline` to run the no-model baseline.

The offline model is a scripted stub, not a language model: it follows a fixed plan per agent role so the crew can be demonstrated and tested anywhere. Judge the agent design by a run against a real provider.

## Using a real model

```bash
LLM_PROVIDER=openai          # or anthropic, or azure
LLM_MODEL=gpt-4o-mini
OPENAI_API_KEY=...
```

For Azure AI Foundry, set `LLM_PROVIDER=azure`, `AZURE_API_KEY` and `AZURE_BASE_URL` to your v1-compatible endpoint, and `LLM_MODEL` to the deployment name.

## Using real PubMed

```bash
SOURCE=pubmed
PUBMED_EMAIL=you@example.com   # optional
PUBMED_API_KEY=...             # optional, raises the NCBI rate limit
```

The client calls NCBI E-utilities (`esearch` + `efetch`). Please read [NCBI's usage policy](https://www.ncbi.nlm.nih.gov/books/NBK25497/) before running it at volume.

## Output

Two files per run:

- **`<question>.md`** — the summary, the verified findings with links to each source, the flagged claims with the reason each one failed, and the full source list.
- **`<question>.json`** — one row per claim with its verdict, term overlap, missing figures and the matching evidence sentence. This is the research-ready artefact: load it into a notebook and sort by verdict to review what the crew rejected.

## Tests

```bash
pytest
```

48 tests, no network and no API keys. They cover the verification rules and the wrong claims they exist to catch, extraction, report rendering, the live PubMed client against a mocked transport, every tool, and a full four-agent crew run end to end.

## Notes on running this for real

- **Telemetry is off by default.** CrewAI reports usage to its vendor; research questions are sensitive, so the package opts out on import. Set `CREWAI_TELEMETRY_OPT_OUT=false` to allow it.
- **The sample corpus is written for this repository.** The PMIDs are in a reserved range PubMed does not issue and the findings are invented, so nothing here can be mistaken for a real result.
- **Verification is lexical, not semantic.** It catches invented figures, invented terms, reversed direction and fabricated sources. It will not catch a claim that is faithful to a single abstract but misleading about the literature as a whole; that still needs a reader.

## License

Copyright (c) 2026 Salman Shaikh. All rights reserved. The code is shared so it can be read and evaluated; any other use needs written permission. See [LICENSE](LICENSE).
