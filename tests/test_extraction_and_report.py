"""Finding extraction and report rendering."""

import json

from research_crew.extraction import classify, extract_all, extract_findings, strip_section_label
from research_crew.report import Report, slugify, to_dataset, to_markdown, write_report
from research_crew.sources.pubmed import BUILD_TAG
from research_crew.validation import Claim, check_all


def test_section_labels_are_stripped():
    assert strip_section_label("Results: pressure fell.") == "pressure fell."
    assert strip_section_label("Conclusions. It worked.") == "It worked."


def test_classify_separates_results_conclusions_and_background():
    assert classify("Results: blood pressure fell by 9 mmHg.") == "result"
    assert classify("We conclude that it helps.") == "conclusion"
    assert classify("Hypertension is common in adults.") is None


def test_extract_findings_puts_conclusions_first_and_keeps_numbers(articles):
    article = next(a for a in articles if a.pmid == "90000101")
    findings = extract_findings(article)
    assert findings[0].kind == "conclusion"
    assert all(f.pmid == "90000101" for f in findings)
    numbers = {n for f in findings for n in f.numbers}
    assert any("11.4" in n for n in numbers)


def test_extract_findings_skips_method_sentences(articles):
    article = next(a for a in articles if a.pmid == "90000101")
    statements = " ".join(f.statement for f in extract_findings(article, 10))
    assert "We randomised 1240 adults" not in statements


def test_hedged_conclusions_are_marked(articles):
    article = next(a for a in articles if a.pmid == "90000106")
    assert any(f.hedged for f in extract_findings(article, 10))


def test_extract_all_covers_every_article(articles):
    findings = extract_all(articles, 2)
    assert {f.pmid for f in findings} == {a.pmid for a in articles}


def test_slugify_is_filesystem_safe():
    assert slugify("Does telemonitoring work? (2024)") == "does-telemonitoring-work-2024"
    assert slugify("???") == "report"


def build_report(articles) -> Report:
    claims = [
        Claim(
            text="Systolic blood pressure fell by 11.4 mmHg in the telemonitoring group.",
            pmid="90000101",
        ),
        Claim(text="Telemonitoring cured hypertension in all patients.", pmid="90000101"),
    ]
    return Report(
        question="Does telemonitoring help?",
        summary="A short summary.",
        articles=articles[:1],
        claims=check_all(claims, articles),
    )


def test_markdown_separates_verified_from_flagged(articles):
    md = to_markdown(build_report(articles))
    assert "## Verified findings" in md and "## Flagged, not verified" in md
    assert "11.4 mmHg" in md
    verified, flagged = md.split("## Flagged, not verified")
    assert "cured hypertension" not in verified
    assert "cured hypertension" in flagged
    assert "pubmed.ncbi.nlm.nih.gov/90000101" in md


def test_markdown_handles_a_report_with_nothing_verified(articles):
    report = Report(
        question="Q",
        articles=articles[:1],
        claims=check_all(
            [Claim(text="Telemonitoring cured everything.", pmid="90000101")], articles
        ),
    )
    assert "_No claim passed verification._" in to_markdown(report)


def test_dataset_has_one_row_per_claim_with_its_verdict(articles):
    rows = to_dataset(build_report(articles))
    assert len(rows) == 2
    assert {r["verdict"] for r in rows} == {"supported", "unsupported"}
    assert all(r["pmid"] == "90000101" for r in rows)


def test_write_report_writes_both_files(tmp_path, articles):
    md_path, json_path = write_report(build_report(articles), tmp_path / "out")
    assert md_path.exists() and json_path.exists()
    assert md_path.name == "does-telemonitoring-help.md"
    assert "Verified findings" in md_path.read_text(encoding="utf-8")
    assert len(json.loads(json_path.read_text(encoding="utf-8"))) == 2


def test_exported_rows_carry_the_build_tag(articles):
    """Provenance has to survive the artifact leaving the machine that made it.

    A dataset found on its own, in a notebook or a spreadsheet, should still say which
    release produced it. Asserted here so a later change to the export shape cannot drop
    it silently.
    """
    report = build_report(articles)
    assert report.build == BUILD_TAG

    rows = to_dataset(report)
    assert rows
    assert all(row["build"] == BUILD_TAG for row in rows)
