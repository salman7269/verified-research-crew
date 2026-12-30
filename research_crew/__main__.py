"""Command line entry point: ``python -m research_crew "your question"``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import Settings, get_settings
from .report import write_report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verified literature research crew")
    parser.add_argument("question", help="The research question, in plain language")
    parser.add_argument(
        "--mode",
        choices=["crew", "pipeline"],
        default="crew",
        help="crew runs the four agents; pipeline runs the deterministic path with no model",
    )
    parser.add_argument("--source", choices=["sample", "pubmed"], help="Override the source")
    parser.add_argument("--limit", type=int, help="Maximum articles to retrieve")
    parser.add_argument("--out", help="Directory for the report and dataset")
    parser.add_argument("--verbose", action="store_true", help="Show agent reasoning")
    args = parser.parse_args(argv)

    settings: Settings = get_settings().model_copy()
    if args.source:
        settings.source = args.source
    if args.limit:
        settings.max_articles = args.limit
    if args.verbose:
        settings.verbose = True

    if args.mode == "crew":
        from .crew import run_crew

        report = run_crew(args.question, settings)
    else:
        from .pipeline import run_pipeline

        report = run_pipeline(args.question, settings)

    md_path, json_path = write_report(report, Path(args.out or settings.report_dir))
    print(
        f"{len(report.articles)} sources, "
        f"{len(report.accepted)} of {len(report.claims)} claims verified."
    )
    print(f"Report:  {md_path}")
    print(f"Dataset: {json_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
