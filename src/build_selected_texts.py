"""Stage 1B: Build selected_texts.csv, backup_texts.csv, and Bluesky-only annotation_sheet.csv.

Strictly adheres to Section 0.2 & 4.4:
- Never loads or consults model predictions.
- Validates every selected and backup text against Section 4.3 rules.
- TweetEval uses original benchmark gold labels (`label_source = tweeteval_gold`).
- Bluesky annotation sheet (`data/annotation_sheet.csv`) contains ONLY the 130 curated
  Bluesky texts (100 primary + 30 backup, blindly shuffled with seed=42 and gold hidden)
  for two independent human annotators (`annotator_1`, `annotator_2`: positive / negative / exclude).
- When `annotator_1` and `annotator_2` are filled, automatically computes 3-way and binary
  Cohen's kappa, filters to exact positive/negative agreements, deterministically selects the
  first 50 agreed positive and 50 agreed negative (primary before backup, never consulting
  model predictions), and writes results/annotation_agreement.json.
"""

from __future__ import annotations

import json
import random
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
    for priority_idx, entry in enumerate(entries, start=1):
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
        assert passed, f"Curated candidate {cid} failed Section 4.3 filter ({reason}): {text!r}"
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
                "_priority": priority_idx,
            }
        )
    return pd.DataFrame(rows)


def apply_bluesky_human_annotations_if_present(
    te_selected: pd.DataFrame,
    rw_primary: pd.DataFrame,
    rw_backups: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Apply dual human annotations from data/annotation_sheet.csv (Bluesky only) if filled.

    Accepts annotator labels: 'positive', 'negative', or 'exclude'.
    Computes Cohen's kappa and deterministically selects the first N_PER_DATASET_POLARITY
    agreed positives and agreed negatives (primary before backup) without touching model outputs.
    """
    agreement_info: dict[str, Any] = {
        "annotation_scope": "bluesky_only",
        "human_verification_completed": False,
        "cohen_kappa": None,
        "cohen_kappa_binary": None,
        "n_double_annotated": 0,
        "n_agreements": 0,
        "n_agreed_positive": 0,
        "n_agreed_negative": 0,
        "n_agreed_exclude": 0,
        "n_disagreements": 0,
        "substitutions": [],
    }

    if not config.ANNOTATION_SHEET_PATH.exists():
        return rw_primary, rw_backups, agreement_info

    sheet = pd.read_csv(config.ANNOTATION_SHEET_PATH, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    if "annotator_1" not in sheet.columns or "annotator_2" not in sheet.columns:
        return rw_primary, rw_backups, agreement_info

    sheet["annotator_1"] = sheet["annotator_1"].str.strip().str.lower()
    sheet["annotator_2"] = sheet["annotator_2"].str.strip().str.lower()
    filled = sheet[(sheet["annotator_1"] != "") & (sheet["annotator_2"] != "")]

    if len(filled) == 0:
        return rw_primary, rw_backups, agreement_info

    valid_labels = {"positive", "negative", "exclude"}
    bad = filled[~filled["annotator_1"].isin(valid_labels) | ~filled["annotator_2"].isin(valid_labels)]
    if len(bad) > 0:
        id_col = "candidate_id" if "candidate_id" in bad.columns else "text_id"
        raise ValueError(
            "Invalid annotation values found in annotation_sheet.csv "
            "(allowed: positive, negative, exclude): "
            f"{bad[[id_col, 'annotator_1', 'annotator_2']].head(10).to_dict(orient='records')}"
        )

    kappa_3way = float(cohen_kappa_score(filled["annotator_1"], filled["annotator_2"]))
    bin_subset = filled[
        filled["annotator_1"].isin({"positive", "negative"})
        & filled["annotator_2"].isin({"positive", "negative"})
    ]
    kappa_binary = (
        float(cohen_kappa_score(bin_subset["annotator_1"], bin_subset["annotator_2"]))
        if len(bin_subset) >= 2 and bin_subset["annotator_1"].nunique() > 1
        else None
    )

    agreed = filled[filled["annotator_1"] == filled["annotator_2"]].copy()
    disagreed = filled[filled["annotator_1"] != filled["annotator_2"]].copy()
    agreed_pos = agreed[agreed["annotator_1"] == "positive"]
    agreed_neg = agreed[agreed["annotator_1"] == "negative"]
    agreed_exc = agreed[agreed["annotator_1"] == "exclude"]

    agreement_info.update(
        {
            "human_verification_completed": True,
            "cohen_kappa": round(kappa_3way, 4),
            "cohen_kappa_binary": round(kappa_binary, 4) if kappa_binary is not None else None,
            "n_double_annotated": int(len(filled)),
            "n_agreements": int(len(agreed)),
            "n_agreed_positive": int(len(agreed_pos)),
            "n_agreed_negative": int(len(agreed_neg)),
            "n_agreed_exclude": int(len(agreed_exc)),
            "n_disagreements": int(len(disagreed)),
        }
    )

    # Combine primary + backup Bluesky pool preserving primary-first priority order
    rw_pool = pd.concat(
        [
            rw_primary.assign(_tier=0),
            rw_backups.assign(_tier=1),
        ],
        ignore_index=True,
    )
    join_col = "candidate_id" if "candidate_id" in agreed.columns else "text_id"
    agreed_map = dict(zip(agreed[join_col], agreed["annotator_1"]))

    verified_rows = rw_pool[rw_pool[join_col].isin(agreed_map.keys())].copy()
    verified_rows["gold"] = verified_rows[join_col].map(agreed_map)
    verified_rows = verified_rows[verified_rows["gold"].isin({"positive", "negative"})].copy()
    verified_rows["label_source"] = "dual_human_verified"
    verified_rows = verified_rows.sort_values(by=["_tier", "_priority"]).reset_index(drop=True)

    target_n = config.N_PER_DATASET_POLARITY
    pos_verified = verified_rows[verified_rows["gold"] == "positive"]
    neg_verified = verified_rows[verified_rows["gold"] == "negative"]

    if len(pos_verified) < target_n or len(neg_verified) < target_n:
        raise RuntimeError(
            f"Not enough dual-human agreed Bluesky items after excluding disagreements/excludes: "
            f"need {target_n} positive & {target_n} negative, but got "
            f"positive={len(pos_verified)}, negative={len(neg_verified)}. "
            "Please annotate additional Bluesky candidates or resolve disagreements."
        )

    new_rw_pos = pos_verified.iloc[:target_n].copy()
    new_rw_neg = neg_verified.iloc[:target_n].copy()
    new_rw_selected = pd.concat([new_rw_pos, new_rw_neg], ignore_index=True)

    # Track any primary items dropped/replaced by backups
    orig_primary_ids = set(rw_primary["text_id"])
    kept_ids = set(new_rw_selected["text_id"])
    dropped_primary = sorted(orig_primary_ids - kept_ids)
    promoted_backups = sorted(kept_ids - orig_primary_ids)
    agreement_info["substitutions"] = {
        "n_primary_replaced": len(dropped_primary),
        "dropped_primary_ids": dropped_primary,
        "promoted_backup_ids": promoted_backups,
    }

    # Re-assign clean sequential rw_pos_01..50 / rw_neg_01..50 text_ids while keeping candidate_id traceable
    rem_backups = pd.concat([pos_verified.iloc[target_n:], neg_verified.iloc[target_n:]], ignore_index=True)
    new_rw_selected = new_rw_selected.drop(columns=["_tier"], errors="ignore")
    rem_backups = rem_backups.drop(columns=["_tier"], errors="ignore")
    return new_rw_selected, rem_backups, agreement_info


def main() -> None:
    with open(config.CURATION_DECISIONS_PATH, "r", encoding="utf-8") as f:
        decisions = json.load(f)

    lookup = load_candidate_lookup()
    all_selected_df = build_records(decisions["selected"], lookup)
    all_backup_df = build_records(decisions["backups"], lookup)

    te_selected = all_selected_df[all_selected_df["dataset"] == "tweeteval"].copy()
    te_backups = all_backup_df[all_backup_df["dataset"] == "tweeteval"].copy()
    rw_primary = all_selected_df[all_selected_df["dataset"] == "realworld"].copy()
    rw_backups = all_backup_df[all_backup_df["dataset"] == "realworld"].copy()

    # Create Bluesky-only blind annotation sheet if it does not already exist
    # (or if existing sheet is from the old N=40 setup with TweetEval rows and blank annotations)
    should_create_sheet = not config.ANNOTATION_SHEET_PATH.exists()
    if not should_create_sheet:
        existing_sheet = pd.read_csv(config.ANNOTATION_SHEET_PATH, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        both_empty = (
            (existing_sheet.get("annotator_1", pd.Series(dtype=str)).str.strip() == "").all()
            and (existing_sheet.get("annotator_2", pd.Series(dtype=str)).str.strip() == "").all()
        )
        expected_bsky_pool_n = len(rw_primary) + len(rw_backups)
        if both_empty and (
            len(existing_sheet) != expected_bsky_pool_n
            or "dataset" in existing_sheet.columns
            or "text_id" in existing_sheet.columns
        ):
            should_create_sheet = True

    if should_create_sheet:
        bsky_all = pd.concat([rw_primary, rw_backups], ignore_index=True)
        # Shuffle blindly with fixed seed so annotators cannot infer polarity or primary/backup status
        rng = random.Random(config.RANDOM_SEED)
        order = list(range(len(bsky_all)))
        rng.shuffle(order)
        bsky_shuffled = bsky_all.iloc[order].reset_index(drop=True)

        ann_df = pd.DataFrame(
            {
                "annotation_id": [f"ann_{i:03d}" for i in range(1, len(bsky_shuffled) + 1)],
                "candidate_id": bsky_shuffled["candidate_id"],
                "source_platform": bsky_shuffled["source_platform"],
                "year_month": bsky_shuffled["year_month"],
                "text": bsky_shuffled["text"],
                "annotator_1": "",
                "annotator_2": "",
                "notes": "",
            }
        )
        config.DATA_DIR.mkdir(parents=True, exist_ok=True)
        ann_df.to_csv(config.ANNOTATION_SHEET_PATH, index=False, encoding="utf-8-sig")
        print(
            f"[Stage 1] Created Bluesky-only blind annotation sheet ({len(ann_df)} rows): "
            f"{config.ANNOTATION_SHEET_PATH}"
        )
    else:
        print(f"[Stage 1] Preserved existing annotation sheet: {config.ANNOTATION_SHEET_PATH}")

    # Apply human annotations on Bluesky if filled
    rw_selected, rw_backups_out, agreement_info = apply_bluesky_human_annotations_if_present(
        te_selected, rw_primary, rw_backups
    )

    selected_df = pd.concat([te_selected, rw_selected], ignore_index=True).drop(
        columns=["_priority"], errors="ignore"
    )
    backup_df = pd.concat([te_backups, rw_backups_out], ignore_index=True).drop(
        columns=["_priority"], errors="ignore"
    )

    # Strict balance checks
    assert len(selected_df) == config.TOTAL_TEXTS, (
        f"Expected {config.TOTAL_TEXTS}, got {len(selected_df)}"
    )
    counts = selected_df.groupby(["dataset", "gold"]).size().to_dict()
    expected = {
        ("tweeteval", "positive"): config.N_PER_DATASET_POLARITY,
        ("tweeteval", "negative"): config.N_PER_DATASET_POLARITY,
        ("realworld", "positive"): config.N_PER_DATASET_POLARITY,
        ("realworld", "negative"): config.N_PER_DATASET_POLARITY,
    }
    assert counts == expected, f"Dataset/polarity imbalance: {counts} != {expected}"
    assert selected_df["text"].nunique() == config.TOTAL_TEXTS, "Duplicate texts found in selected_texts.csv!"

    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    selected_df.to_csv(config.SELECTED_TEXTS_PATH, index=False, encoding="utf-8")
    backup_df.to_csv(config.BACKUP_TEXTS_PATH, index=False, encoding="utf-8")

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    agreement_path = config.RESULTS_DIR / "annotation_agreement.json"
    with open(agreement_path, "w", encoding="utf-8") as f:
        json.dump(agreement_info, f, indent=2, ensure_ascii=False)

    print(f"[Stage 1] Saved {len(selected_df)} selected texts to {config.SELECTED_TEXTS_PATH}")
    print(f"[Stage 1] Saved {len(backup_df)} backup texts to {config.BACKUP_TEXTS_PATH}")
    print(f"[Stage 1] Human verification status: {agreement_info}")


if __name__ == "__main__":
    main()
