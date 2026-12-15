"""One-command full reproducible pipeline for 'Do Emojis Change AI's Sentiment Predictions?'.

Usage:
    python run_all.py              # Re-runs Stage 1B -> Stage 6 using saved anonymized candidates
    python run_all.py --refetch    # Also re-fetches TweetEval & live Bluesky candidates (Stage 1A)

Notes:
- By default, uses the locked Stage 1 anonymized candidate pools (data/raw/*.csv) and
  curation decisions (data/curation_decisions.json) so re-running produces identical results.
- If teammates fill annotator_1 and annotator_2 in data/annotation_sheet.csv and re-run
  `python run_all.py`, Stage 1B automatically computes Cohen's kappa, flags disagreements,
  substitutes from data/backup_texts.csv (without consulting model outputs), and updates all
  downstream predictions, statistical tests, figures, case studies, and self-checks.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src import (
    analyze,
    build_case_studies,
    build_report,
    build_selected_texts,
    build_test_cases,
    fetch_candidates,
    plot_figures,
    run_inference,
    self_check,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the full reproducible NLP emoji sentiment study.")
    parser.add_argument(
        "--refetch",
        action="store_true",
        help="Re-download TweetEval and live Bluesky candidates before running Stage 1B-6.",
    )
    args = parser.parse_args()

    if args.refetch:
        print("=== Stage 1A: Fetching candidate pools ===")
        fetch_candidates.fetch_tweeteval_candidates(n_per_polarity=140)
        fetch_candidates.fetch_bluesky_candidates(target_count=1100, preserve_existing=True)

    print("=== Stage 1B: Building selected texts & checking annotation agreement ===")
    build_selected_texts.main()

    print("=== Stage 2: Building 600 test cases ===")
    build_test_cases.build_test_cases()

    print("=== Stage 3: Running deterministic CPU sentiment inference ===")
    run_inference.run_inference()

    print("=== Stage 4A: Running statistical analysis ===")
    analyze.analyze()

    print("=== Stage 4B: Generating figures F1-F4 ===")
    plot_figures.main()

    print("=== Stage 5A: Generating case studies ===")
    build_case_studies.build_case_studies()

    print("=== Stage 6: Running automated self-checks ===")
    self_check.run_self_check()

    print("=== Stage 5B: Generating report.md from results/ ===")
    build_report.build_report()

    print("\nPipeline completed successfully.")


if __name__ == "__main__":
    main()
