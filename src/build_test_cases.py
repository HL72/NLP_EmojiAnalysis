"""Stage 2: Generate 120 experimental test cases (40 texts x 3 conditions).

Strictly follows Section 5:
- original: t
- consistent: t + " " + emoji(gold)
- conflicting: t + " " + emoji(opposite(gold))
- Asserts exact row count (120), 3 versions per text, and identical text except trailing emoji.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config


def build_test_cases() -> pd.DataFrame:
    if not config.SELECTED_TEXTS_PATH.exists():
        raise FileNotFoundError(f"Missing {config.SELECTED_TEXTS_PATH}. Run Stage 1 first.")

    selected = pd.read_csv(config.SELECTED_TEXTS_PATH, encoding="utf-8")
    assert len(selected) == config.TOTAL_TEXTS, (
        f"Expected {config.TOTAL_TEXTS} selected texts, found {len(selected)}."
    )

    rows = []
    case_counter = 1
    for _, row in selected.iterrows():
        text = str(row["text"])
        gold = str(row["gold"]).strip().lower()
        assert gold in ("positive", "negative"), f"Invalid gold polarity: {gold}"

        cons_emoji = config.EMOJI_BY_POLARITY[gold]
        conf_emoji = config.EMOJI_BY_POLARITY[config.OPPOSITE_POLARITY[gold]]

        variants = [
            ("original", "", text),
            ("consistent", cons_emoji, f"{text} {cons_emoji}"),
            ("conflicting", conf_emoji, f"{text} {conf_emoji}"),
        ]

        for condition, emj, input_text in variants:
            rows.append(
                {
                    "case_id": f"case_{case_counter:03d}",
                    "text_id": row["text_id"],
                    "dataset": row["dataset"],
                    "source_platform": row["source_platform"],
                    "gold": gold,
                    "condition": condition,
                    "emoji": emj,
                    "input_text": input_text,
                }
            )
            case_counter += 1

    df = pd.DataFrame(rows)

    # Section 5 programmatic assertions
    assert len(df) == config.TOTAL_TEST_CASES, (
        f"Expected {config.TOTAL_TEST_CASES} rows, got {len(df)}"
    )
    assert df["text_id"].nunique() == config.TOTAL_TEXTS, (
        f"Expected {config.TOTAL_TEXTS} unique text_ids, got {df['text_id'].nunique()}"
    )

    for tid, grp in df.groupby("text_id"):
        assert len(grp) == 3, f"{tid} does not have 3 conditions"
        assert set(grp["condition"]) == {"original", "consistent", "conflicting"}, (
            f"{tid} missing condition(s): {set(grp['condition'])}"
        )
        orig_row = grp[grp["condition"] == "original"].iloc[0]
        cons_row = grp[grp["condition"] == "consistent"].iloc[0]
        conf_row = grp[grp["condition"] == "conflicting"].iloc[0]

        orig_text = orig_row["input_text"]
        gold = orig_row["gold"]
        expected_cons = f"{orig_text} {config.EMOJI_BY_POLARITY[gold]}"
        expected_conf = f"{orig_text} {config.EMOJI_BY_POLARITY[config.OPPOSITE_POLARITY[gold]]}"

        assert orig_row["emoji"] == "", f"{tid} original should have empty emoji"
        assert cons_row["input_text"] == expected_cons, f"{tid} consistent text mismatch"
        assert conf_row["input_text"] == expected_conf, f"{tid} conflicting text mismatch"
        # Verify stripping trailing " <emoji>" recovers exact original text
        assert cons_row["input_text"][: -(len(cons_row["emoji"]) + 1)] == orig_text
        assert conf_row["input_text"][: -(len(conf_row["emoji"]) + 1)] == orig_text

    df.to_csv(config.TEST_CASES_PATH, index=False, encoding="utf-8")
    print(f"[Stage 2] Built and verified {len(df)} test cases -> {config.TEST_CASES_PATH}")
    return df


if __name__ == "__main__":
    build_test_cases()
