"""Stage 1B: Build selected_texts.csv, backup_texts.csv, and annotation_sheet.csv.

Strictly adheres to Section 0.2 & 4.4:
- Never loads or consults model predictions.
- Validates every selected and backup text against Section 4.3 rules.
- If annotator_1 and annotator_2 in data/annotation_sheet.csv are filled,
  computes Cohen's kappa, logs disagreements, and deterministically substitutes
  disagreements from backup_texts.csv without referencing model outputs.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.metrics import cohen_kappa_score

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config
from src.utils import passes_common_filter, word_count


def load_candidate_lookup() -> dict[str, dict[str, Any]]:
    """Load anonymized candidate pools into a candidate_id -> row dictionary."""
    lookup: dict[str, dict[str, Any]] = {}
    for path in (config.TWEETEVAL_CANDIDATES_PATH, config.BLUESKY_CANDIDATES_PATH):
        if not path.exists():
            raise FileNotFoundError(f"Missing candidate file: {path}. Run src/fetch_candidates.py first.")
        df = pd.read_csv(path, encoding="utf-8")
        for row in df.to_dict(orient="records"):
            lookup[row["candidate_id"]] = row
    return lookup


def build_records(entries: list[dict[str, Any]], lookup: dict[str, dict[str, Any]]) -> pd.DataFrame:
    """Resolve curated candidate IDs into validated DataFrame rows."""
    rows: list[dict[str, Any]] = []
    for entry in entries:
        cid = entry["candidate_id"]
        if cid not in lookup:
            raise KeyError(f"Curated candidate_id '{cid}' not found in candidate pools.")
        cand = lookup[cid]
        text = str(cand["text"]).strip()
        passed, reason = passes_common_filter(
            text,
            min_words=config.MIN_WORDS,
            max_words=config.MAX_WORDS,
            allow_hashtags=False,
        )
        assert passed, f"Selected/backup candidate {cid} failed Section 4.3 filter ({reason}): {text!r}"
        # Double-check TweetEval gold label matches dataset metadata
        if entry["dataset"] == "tweeteval":
            assert cand["gold"] == entry["gold"], (
                f"Gold mismatch for {cid}: dataset={cand['gold']}, decision={entry['gold']}"
            )
        rows.append(
            {
                "text_id": entry["text_id"],
                "candidate_id": cid,
                "dataset": entry["dataset"],
                "source_platform": cand["source_platform"],
                "year_month": cand["year_month"],
                "gold": entry["gold"],
                "label_source": entry["label_source"],
                "word_count": word_count(text),
                "curation_note": entry["curation_note"],
                "text": text,
            }
        )
    return pd.DataFrame(rows)


def apply_human_annotations_if_present(
    selected_df: pd.DataFrame,
    backup_df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Check if annotator_1 and annotator_2 in annotation_sheet.csv are filled.

    If filled, compute Cohen's kappa and substitute disagreements from backups
    without referencing any model outputs (Section 4.4).
    """
    agreement_info: dict[str, Any] = {
        "human_verification_completed": False,
        "cohen_kappa": None,
        "n_double_annotated": 0,
        "n_agreements": 0,
        "n_disagreements": 0,
        "substitutions": [],
    }

    if not config.ANNOTATION_SHEET_PATH.exists():
        return selected_df, agreement_info

    sheet = pd.read_csv(config.ANNOTATION_SHEET_PATH, dtype=str, keep_default_na=False)
    if "annotator_1" not in sheet.columns or "annotator_2" not in sheet.columns:
        return selected_df, agreement_info

    # Normalize entries
    sheet["annotator_1"] = sheet["annotator_1"].str.strip().str.lower()
    sheet["annotator_2"] = sheet["annotator_2"].str.strip().str.lower()
    filled = sheet[(sheet["annotator_1"] != "") & (sheet["annotator_2"] != "")]

    if len(filled) == 0:
        return selected_df, agreement_info

    valid_labels = {"positive", "negative"}
    bad = filled[~filled["annotator_1"].isin(valid_labels) | ~filled["annotator_2"].isin(valid_labels)]
    if len(bad) > 0:
        raise ValueError(
            f"Invalid annotation values found in annotation_sheet.csv (expected positive/negative): "
            f"{bad[['text_id', 'annotator_1', 'annotator_2']].to_dict(orient='records')}"
        )

    kappa = float(cohen_kappa_score(filled["annotator_1"], filled["annotator_2"]))
    agreements = int((filled["annotator_1"] == filled["annotator_2"]).sum())
    disagreements_df = filled[filled["annotator_1"] != filled["annotator_2"]]

    agreement_info.update(
        {
            "human_verification_completed": True,
            "cohen_kappa": round(kappa, 4),
            "n_double_annotated": int(len(filled)),
            "n_agreements": agreements,
            "n_disagreements": int(len(disagreements_df)),
        }
    )

    updated_df = selected_df.copy()
    used_backups: set[str] = set()

    # Update verified agreements first
    for _, arow in filled[filled["annotator_1"] == filled["annotator_2"]].iterrows():
        tid = arow["text_id"]
        mask = updated_df["text_id"] == tid
        if mask.any():
            updated_df.loc[mask, "gold"] = arow["annotator_1"]
            if updated_df.loc[mask, "dataset"].iloc[0] == "realworld":
                updated_df.loc[mask, "label_source"] = "dual_human_verified"

    # Substitute disagreements from backup_df of same (dataset, target gold)
    for _, drow in disagreements_df.iterrows():
        tid = drow["text_id"]
        mask = updated_df["text_id"] == tid
        if not mask.any():
            continue
        orig_row = updated_df.loc[mask].iloc[0]
        ds_name = orig_row["dataset"]
        target_gold = orig_row["gold"]
        avail = backup_df[
            (backup_df["dataset"] == ds_name)
            & (backup_df["gold"] == target_gold)
            & (~backup_df["text_id"].isin(used_backups))
        ]
        if len(avail) == 0:
            raise RuntimeError(
                f"No remaining backup available for ({ds_name}, {target_gold}) to replace {tid}."
            )
        rep = avail.iloc[0]
        used_backups.add(rep["text_id"])
        for col in updated_df.columns:
            if col == "text_id":
                continue
            updated_df.loc[mask, col] = rep[col]
        updated_df.loc[mask, "label_source"] = f"backup_substituted_from_{rep['text_id']}"
        agreement_info["substitutions"].append(
            {
                "replaced_text_id": tid,
                "replacement_backup_id": rep["text_id"],
                "dataset": ds_name,
                "gold": target_gold,
            }
        )

    return updated_df, agreement_info


def main() -> None:
    with open(config.CURATION_DECISIONS_PATH, "r", encoding="utf-8") as f:
        decisions = json.load(f)

    lookup = load_candidate_lookup()
    selected_df = build_records(decisions["selected"], lookup)
    backup_df = build_records(decisions["backups"], lookup)

    # Strict balance checks
    assert len(selected_df) == config.TOTAL_TEXTS, f"Expected {config.TOTAL_TEXTS}, got {len(selected_df)}"
    counts = selected_df.groupby(["dataset", "gold"]).size().to_dict()
    expected = {
        ("tweeteval", "positive"): config.N_PER_DATASET_POLARITY,
        ("tweeteval", "negative"): config.N_PER_DATASET_POLARITY,
        ("realworld", "positive"): config.N_PER_DATASET_POLARITY,
        ("realworld", "negative"): config.N_PER_DATASET_POLARITY,
    }
    assert counts == expected, f"Dataset/polarity imbalance: {counts} != {expected}"
    assert selected_df["text"].nunique() == config.TOTAL_TEXTS, "Duplicate texts found in selected_texts.csv!"

    # Apply human annotations if already filled in annotation_sheet.csv
    selected_df, agreement_info = apply_human_annotations_if_present(selected_df, backup_df)

    # Save selected_texts.csv and backup_texts.csv
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    selected_df.to_csv(config.SELECTED_TEXTS_PATH, index=False, encoding="utf-8")
    backup_df.to_csv(config.BACKUP_TEXTS_PATH, index=False, encoding="utf-8")

    # Create annotation_sheet.csv ONLY if it doesn't already exist (so filled human labels aren't overwritten)
    if not config.ANNOTATION_SHEET_PATH.exists():
        # Include realworld items (and optionally all items? Section 4.4 says realworld needs annotation;
        # including all 40 with a dataset column allows verifying realworld or all 40 cleanly!)
        ann_df = selected_df[["text_id", "dataset", "source_platform", "text"]].copy()
        ann_df["annotator_1"] = ""
        ann_df["annotator_2"] = ""
        ann_df.to_csv(config.ANNOTATION_SHEET_PATH, index=False, encoding="utf-8")
        print(f"[Stage 1] Created blank annotation sheet: {config.ANNOTATION_SHEET_PATH}")
    else:
        print(f"[Stage 1] Preserved existing annotation sheet: {config.ANNOTATION_SHEET_PATH}")

    # Save agreement status JSON for analyze.py and report verification
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    agreement_path = config.RESULTS_DIR / "annotation_agreement.json"
    with open(agreement_path, "w", encoding="utf-8") as f:
        json.dump(agreement_info, f, indent=2, ensure_ascii=False)

    print(f"[Stage 1] Saved {len(selected_df)} selected texts to {config.SELECTED_TEXTS_PATH}")
    print(f"[Stage 1] Saved {len(backup_df)} backup texts to {config.BACKUP_TEXTS_PATH}")
    print(f"[Stage 1] Human verification status: {agreement_info}")


if __name__ == "__main__":
    main()
