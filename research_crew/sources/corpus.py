"""Sample literature corpus, so the whole pipeline runs with no network and no keys.

These records are written for this repository. They are not copies of real abstracts: the
PMIDs are in a reserved 90000000+ range that PubMed does not issue, and the findings are
invented. Point the pipeline at the live PubMed client for real records.
"""

from __future__ import annotations

from .records import Article

SAMPLE_ARTICLES: list[Article] = [
    Article(
        pmid="90000101",
        title="Remote blood pressure monitoring and control in primary care",
        journal="Journal of Sample Cardiology",
        year=2024,
        authors=["Okafor A", "Lindqvist M", "Rao S"],
        abstract=(
            "Background: Home blood pressure telemonitoring has been proposed to improve "
            "hypertension control in primary care. Methods: We randomised 1240 adults with "
            "uncontrolled hypertension to telemonitoring with pharmacist review or to usual care, "
            "and followed them for 12 months. Results: Systolic blood pressure fell by 11.4 mmHg "
            "in the telemonitoring group and by 5.2 mmHg in the usual care group. Blood pressure "
            "control was achieved in 62 percent of telemonitored patients compared with 44 percent "
            "of usual care patients. Adherence to medication did not differ between groups. "
            "Conclusions: Telemonitoring with pharmacist review improved blood pressure control "
            "over 12 months, although the effect on medication adherence was not significant."
        ),
    ),
    Article(
        pmid="90000102",
        title="Cost effectiveness of nurse-led hypertension telemonitoring",
        journal="Sample Health Economics Reports",
        year=2023,
        authors=["Breton L", "Haruna K"],
        abstract=(
            "Objective: To estimate the cost effectiveness of nurse-led telemonitoring for "
            "hypertension. Methods: A Markov model compared nurse-led telemonitoring against usual "
            "care over a ten year horizon using trial derived effect sizes. Results: Telemonitoring "
            "cost an additional 410 units per patient and produced 0.06 additional quality adjusted "
            "life years, giving an incremental cost effectiveness ratio of 6833 units per QALY. "
            "Results were most sensitive to the durability of the blood pressure reduction. "
            "Conclusions: Nurse-led telemonitoring was cost effective at conventional thresholds, "
            "provided the blood pressure reduction persists beyond two years."
        ),
    ),
    Article(
        pmid="90000103",
        title="Adherence to antihypertensive therapy in telemonitoring programmes",
        journal="Journal of Sample Primary Care",
        year=2024,
        authors=["Nakamura Y", "Olsen P", "Diallo F"],
        abstract=(
            "Purpose: Telemonitoring programmes assume that feedback improves adherence. We tested "
            "this assumption. Methods: We pooled adherence data from nine telemonitoring cohorts "
            "covering 4800 patients, using pharmacy refill records. Results: Mean adherence was 78 "
            "percent in telemonitoring cohorts and 76 percent in comparison cohorts, a difference "
            "that was not statistically significant. Adherence was lower in patients under 50 years "
            "of age across both groups. Conclusions: Telemonitoring did not materially improve "
            "medication adherence, suggesting that its blood pressure benefit arises through "
            "treatment intensification rather than adherence."
        ),
    ),
    Article(
        pmid="90000104",
        title="Digital inequity in remote monitoring for chronic disease",
        journal="Sample Journal of Public Health Informatics",
        year=2025,
        authors=["Varga I", "Mensah C"],
        abstract=(
            "Background: Remote monitoring may widen health inequities. Methods: We analysed "
            "enrolment and attrition across 22 remote monitoring programmes for chronic disease. "
            "Results: Enrolment was 31 percent lower among patients without home broadband, and "
            "attrition at six months was 1.8 times higher in that group. Programmes that supplied "
            "cellular enabled devices showed no significant enrolment gap. Conclusions: Device and "
            "connectivity provision removed most of the enrolment gap, and should be budgeted as "
            "part of remote monitoring programmes rather than treated as an optional extra."
        ),
    ),
    Article(
        pmid="90000105",
        title="Machine learning triage of telemonitoring alerts",
        journal="Sample Journal of Clinical Informatics",
        year=2025,
        authors=["Ferreira D", "Al-Hassan N", "Petrov V"],
        abstract=(
            "Objective: Telemonitoring generates large alert volumes. We evaluated automated triage. "
            "Methods: A gradient boosted model was trained on 210000 alerts from a regional "
            "telemonitoring service and validated on a held out year. Results: The model reduced "
            "alert volume reaching clinicians by 54 percent while retaining 97 percent of alerts "
            "that led to a treatment change. False negatives were concentrated in patients with "
            "fewer than 20 prior readings. Conclusions: Automated triage substantially reduced "
            "clinician alert burden, but performance degraded for patients with sparse histories, "
            "who should be excluded from automated suppression."
        ),
    ),
    Article(
        pmid="90000106",
        title="Sleep duration and glycaemic control in type 2 diabetes",
        journal="Sample Journal of Metabolic Research",
        year=2023,
        authors=["Iwu B", "Sorensen A"],
        abstract=(
            "Background: Short sleep has been linked to poorer glycaemic control. Methods: We "
            "followed 870 adults with type 2 diabetes for 18 months with wrist actigraphy and "
            "quarterly HbA1c measurement. Results: Each additional hour of mean sleep duration was "
            "associated with a 0.14 percentage point lower HbA1c after adjustment for body mass "
            "index and treatment. The association was not present above 8 hours of sleep. "
            "Conclusions: Shorter sleep was associated with worse glycaemic control within a normal "
            "range of sleep duration, but the observational design does not establish causation."
        ),
    ),
]


def sample_corpus() -> list[Article]:
    """A fresh copy of the sample articles, so callers cannot mutate the module state."""
    return [a.model_copy(deep=True) for a in SAMPLE_ARTICLES]
