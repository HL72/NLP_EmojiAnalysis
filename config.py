"""Project configuration for 'Do Emojis Change AI's Sentiment Predictions?'."""

from pathlib import Path

# Reproducibility
RANDOM_SEED = 42
BOOTSTRAP_N = 10_000

# Model configuration (Section 3)
MODEL_NAME = "cardiffnlp/twitter-roberta-base-sentiment-latest"
MODEL_REVISION = "3216a57f2a0d9c45a2e6c20157c20c49fb4bf9c7"

# Dataset configuration (Section 4.1)
TWEETEVAL_REPO = "cardiffnlp/tweet_eval"
TWEETEVAL_SUBSET = "sentiment"
TWEETEVAL_SPLIT = "test"
TWEETEVAL_REVISION = "b3a375baf0f409c77e6bc7aa35102b7b3534f8be"

# Experimental emoji constants (Section 2)
EMOJI_POSITIVE = "\U0001F604"  # 😄 (U+1F604)
EMOJI_NEGATIVE = "\U0001F620"  # 😠 (U+1F620)

EMOJI_BY_POLARITY = {
    "positive": EMOJI_POSITIVE,
    "negative": EMOJI_NEGATIVE,
}

OPPOSITE_POLARITY = {
    "positive": "negative",
    "negative": "positive",
}

# Dataset sizing (Expanded to 100 per dataset = 200 texts / 600 test cases)
N_PER_DATASET_POLARITY = 50
N_BACKUP_TWEETEVAL_PER_POLARITY = 10
N_BACKUP_BLUESKY_PER_POLARITY = 15
N_BACKUP_PER_DATASET_POLARITY = 15
TOTAL_TEXTS = 200
TOTAL_TEST_CASES = 600

# Filtering bounds (Section 4.3)
MIN_WORDS = 5
MAX_WORDS = 25

# Paths
ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
RESULTS_DIR = ROOT_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

TWEETEVAL_CANDIDATES_PATH = RAW_DATA_DIR / "tweeteval_candidates.csv"
BLUESKY_CANDIDATES_PATH = RAW_DATA_DIR / "bluesky_candidates.csv"
USER_SUPPLIED_PATH = RAW_DATA_DIR / "realworld_user_supplied.csv"
CURATION_DECISIONS_PATH = DATA_DIR / "curation_decisions.json"

SELECTED_TEXTS_PATH = DATA_DIR / "selected_texts.csv"
BACKUP_TEXTS_PATH = DATA_DIR / "backup_texts.csv"
ANNOTATION_SHEET_PATH = DATA_DIR / "annotation_sheet.csv"
TEST_CASES_PATH = DATA_DIR / "test_cases.csv"

PREDICTIONS_PATH = RESULTS_DIR / "predictions.csv"
PREDICTIONS_WIDE_PATH = RESULTS_DIR / "predictions_wide.csv"
SUMMARY_METRICS_PATH = RESULTS_DIR / "summary_metrics.csv"
STATS_TESTS_PATH = RESULTS_DIR / "stats_tests.md"
CASE_STUDIES_DATA_PATH = RESULTS_DIR / "case_studies_data.json"
CASE_STUDIES_PATH = RESULTS_DIR / "case_studies.md"
RUN_METADATA_PATH = RESULTS_DIR / "run_metadata.json"
SELF_CHECK_PATH = RESULTS_DIR / "self_check.md"
