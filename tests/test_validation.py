"""The verification rules, including the failures they exist to catch."""

import pytest

from research_crew.validation import Claim, Verdict, check_all, check_claim, unsupported_terms


def verdict_for(text: str, pmid: str, articles) -> Verdict:
    return check_claim(Claim(text=text, pmid=pmid), {a.pmid: a for a in articles}).verdict


@pytest.mark.parametrize(
    ("text", "pmid", "expected"),
    [
        # Stated verbatim by the cited abstract.
        (
            "Systolic blood pressure fell by 11.4 mmHg in the telemonitoring group.",
            "90000101",
            Verdict.SUPPORTED,
        ),
        (
            "Enrolment was 31 percent lower among patients without home broadband.",
            "90000104",
            Verdict.SUPPORTED,
        ),
        # The abstract says adherence did NOT improve.
        (
            "Telemonitoring improved medication adherence significantly.",
            "90000103",
            Verdict.UNSUPPORTED,
        ),
        # Right topic, invented figure.
        (
            "Systolic blood pressure fell by 28.9 mmHg in the telemonitoring group.",
            "90000101",
            Verdict.PARTIAL,
        ),
        # Right nouns, but the decisive word appears nowhere in the source.
        ("Telemonitoring cured hypertension in all patients.", "90000101", Verdict.UNSUPPORTED),
        # Nothing to do with the cited abstract.
        ("Telemonitoring reduces mortality in heart failure.", "90000101", Verdict.UNSUPPORTED),
        # Cites an article that was never retrieved.
        ("Blood pressure control improved.", "99999999", Verdict.NO_SOURCE),
        # Every word is in the abstract, but the direction is reversed.
        (
            "Telemonitoring materially improved medication adherence.",
            "90000103",
            Verdict.UNSUPPORTED,
        ),
    ],
)
def test_verdicts(text, pmid, expected, articles):
    assert verdict_for(text, pmid, articles) is expected


@pytest.mark.parametrize(
    ("text", "pmid"),
    [
        # A sentence quoted from its own abstract must never be called a contradiction, even
        # when it negates something ("did not improve", "was not significant") or hedges.
        (
            "Telemonitoring did not materially improve medication adherence, suggesting that its "
            "blood pressure benefit arises through treatment intensification rather than adherence.",
            "90000103",
        ),
        (
            "Mean adherence was 78 percent in telemonitoring cohorts and 76 percent in comparison "
            "cohorts, a difference that was not statistically significant.",
            "90000103",
        ),
        (
            "Telemonitoring with pharmacist review improved blood pressure control over 12 months, "
            "although the effect on medication adherence was not significant.",
            "90000101",
        ),
        (
            "Shorter sleep was associated with worse glycaemic control within a normal range of "
            "sleep duration, but the observational design does not establish causation.",
            "90000106",
        ),
    ],
)
def test_verbatim_quotes_are_always_supported(text, pmid, articles):
    checked = check_claim(Claim(text=text, pmid=pmid), {a.pmid: a for a in articles})
    assert checked.ok, checked.note
    assert "verbatim" in checked.note


def test_polarity_check_aligns_clauses_before_comparing():
    from research_crew.validation import flipped_polarity

    evidence = (
        "Telemonitoring did not materially improve medication adherence, suggesting that the "
        "benefit arises through treatment intensification."
    )
    assert flipped_polarity("Telemonitoring materially improved medication adherence.", evidence)
    # The trailing clause negates something the claim never mentions.
    assert not flipped_polarity("The benefit arises through treatment intensification.", evidence)


def test_supported_claim_carries_its_evidence_sentence(articles):
    checked = check_claim(
        Claim(
            text="Blood pressure control was achieved in 62 percent of telemonitored patients.",
            pmid="90000101",
        ),
        {a.pmid: a for a in articles},
    )
    assert checked.ok
    assert "62 percent" in checked.evidence
    assert checked.missing_numbers == []


def test_invented_number_is_named_in_the_note(articles):
    checked = check_claim(
        Claim(
            text="Control was achieved in 95 percent of telemonitored patients.", pmid="90000101"
        ),
        {a.pmid: a for a in articles},
    )
    assert checked.verdict is Verdict.PARTIAL
    assert checked.missing_numbers == ["95"]
    assert "95" in checked.note


def test_unsupported_terms_tolerate_inflection(articles):
    article = next(a for a in articles if a.pmid == "90000105")
    # "reduced" is in the abstract; "reduce" and "reduces" must not be reported as absent.
    assert unsupported_terms("The model reduces alert volume.", article) == []
    assert "halved" in unsupported_terms("The model halved alert volume.", article)


def test_check_all_preserves_order(articles):
    claims = [
        Claim(text="Telemonitoring cured hypertension.", pmid="90000101"),
        Claim(text="Systolic blood pressure fell by 11.4 mmHg.", pmid="90000101"),
    ]
    results = check_all(claims, articles)
    assert [c.claim.text for c in results] == [c.text for c in claims]
    assert [c.ok for c in results] == [False, True]
