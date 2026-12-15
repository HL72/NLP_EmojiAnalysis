"""Stage 3: Run deterministic CPU inference with cardiffnlp/twitter-roberta-base-sentiment-latest.

Strictly follows Section 3:
- Loads AutoTokenizer + AutoModelForSequenceClassification pinned to MODEL_REVISION.
- Reads class order dynamically from model.config.id2label (never hardcoded).
- Uses model.eval(), torch.no_grad(), and softmax on CPU.
- Applies ONLY the model-card preprocessing (@mention -> @user, http* -> http)
  without removing or demojizing emojis.
- Saves results/predictions.csv (120 rows), results/predictions_wide.csv (40 rows),
  and results/run_metadata.json.
"""

from __future__ import annotations

import importlib
import json
import platform
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config
from src.utils import preprocess_model_card


def set_deterministic(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)


def collect_package_versions() -> dict[str, str]:
    pkgs = [
        "transformers",
        "torch",
        "datasets",
        "pandas",
        "numpy",
        "scipy",
        "matplotlib",
        "gradio",
        "sklearn",
        "emoji",
        "huggingface_hub",
    ]
    versions: dict[str, str] = {}
    for name in pkgs:
        try:
            mod = importlib.import_module(name)
            versions[name] = str(getattr(mod, "__version__", "unknown"))
        except ImportError:
            versions[name] = "not_installed"
    return versions


def load_model_and_tokenizer():
    """Load pinned tokenizer and model locally (prefers local cache if offline)."""
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            config.MODEL_NAME,
            revision=config.MODEL_REVISION,
            local_files_only=True,
        )
        model = AutoModelForSequenceClassification.from_pretrained(
            config.MODEL_NAME,
            revision=config.MODEL_REVISION,
            local_files_only=True,
        )
    except OSError:
        tokenizer = AutoTokenizer.from_pretrained(
            config.MODEL_NAME,
            revision=config.MODEL_REVISION,
        )
        model = AutoModelForSequenceClassification.from_pretrained(
            config.MODEL_NAME,
            revision=config.MODEL_REVISION,
        )
    model.to("cpu")
    model.eval()
    return tokenizer, model


def run_inference() -> tuple[pd.DataFrame, pd.DataFrame]:
    set_deterministic(config.RANDOM_SEED)

    if not config.TEST_CASES_PATH.exists():
        raise FileNotFoundError(f"Missing {config.TEST_CASES_PATH}. Run Stage 2 first.")

    cases_df = pd.read_csv(config.TEST_CASES_PATH, keep_default_na=False, encoding="utf-8")
    assert len(cases_df) == config.TOTAL_TEST_CASES, (
        f"Expected {config.TOTAL_TEST_CASES} test cases, got {len(cases_df)}"
    )

    print(f"[Stage 3] Loading {config.MODEL_NAME} @ {config.MODEL_REVISION}...")
    tokenizer, model = load_model_and_tokenizer()

    # Dynamically read label mapping from model.config.id2label (Section 3)
    id2label = {int(k): str(v).lower() for k, v in model.config.id2label.items()}
    label2id = {v: k for k, v in id2label.items()}
    assert set(label2id.keys()) == {"negative", "neutral", "positive"}, (
        f"Unexpected id2label: {id2label}"
    )
    print(f"[Stage 3] Verified model.config.id2label = {id2label}")

    records = []
    with torch.no_grad():
        for idx_row, (_, row) in enumerate(cases_df.iterrows(), start=1):
            raw_input = str(row["input_text"])
            preprocessed = preprocess_model_card(raw_input)
            encoded = tokenizer(preprocessed, return_tensors="pt", truncation=True, max_length=512)
            outputs = model(**encoded)
            probs = torch.softmax(outputs.logits[0], dim=-1).cpu().numpy().astype(float)

            p_neg = float(probs[label2id["negative"]])
            p_neu = float(probs[label2id["neutral"]])
            p_pos = float(probs[label2id["positive"]])

            prob_sum = p_neg + p_neu + p_pos
            assert abs(prob_sum - 1.0) < 1e-4, f"Probabilities do not sum to 1: {prob_sum}"

            pred_idx = int(np.argmax(probs))
            pred_label = id2label[pred_idx]
            confidence = float(probs[pred_idx])
            sentiment_score = p_pos - p_neg

            records.append(
                {
                    "case_id": row["case_id"],
                    "text_id": row["text_id"],
                    "dataset": row["dataset"],
                    "source_platform": row["source_platform"],
                    "gold": row["gold"],
                    "condition": row["condition"],
                    "emoji": row["emoji"],
                    "input_text": raw_input,
                    "preprocessed_text": preprocessed,
                    "p_negative": round(p_neg, 6),
                    "p_neutral": round(p_neu, 6),
                    "p_positive": round(p_pos, 6),
                    "pred_label": pred_label,
                    "confidence": round(confidence, 6),
                    "sentiment_score": round(sentiment_score, 6),
                }
            )
            if idx_row % 100 == 0 or idx_row == len(cases_df):
                print(f"[Stage 3] Processed {idx_row}/{len(cases_df)} test cases...", flush=True)

    pred_df = pd.DataFrame(records)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pred_df.to_csv(config.PREDICTIONS_PATH, index=False, encoding="utf-8")
    print(f"[Stage 3] Saved {len(pred_df)} predictions -> {config.PREDICTIONS_PATH}")

    # Build wide table (40 rows, side-by-side conditions)
    wide_rows = []
    for tid, grp in pred_df.groupby("text_id", sort=False):
        by_cond = {r["condition"]: r for r in grp.to_dict(orient="records")}
        orig = by_cond["original"]
        cons = by_cond["consistent"]
        conf = by_cond["conflicting"]

        gold = orig["gold"]
        s_sign = 1.0 if gold == "positive" else -1.0
        opp = config.OPPOSITE_POLARITY[gold]

        p_gold_orig = orig[f"p_{gold}"]
        p_gold_cons = cons[f"p_{gold}"]
        p_gold_conf = conf[f"p_{gold}"]

        align_shift_cons = (cons["sentiment_score"] - orig["sentiment_score"]) * s_sign
        align_shift_conf = (conf["sentiment_score"] - orig["sentiment_score"]) * s_sign

        if conf["pred_label"] == gold:
            conf_behavior = "text-following"
        elif conf["pred_label"] == opp:
            conf_behavior = "emoji-following"
        else:
            conf_behavior = "neutral"

        wide_rows.append(
            {
                "text_id": tid,
                "dataset": orig["dataset"],
                "source_platform": orig["source_platform"],
                "gold": gold,
                "text": orig["input_text"],
                "orig_p_negative": orig["p_negative"],
                "orig_p_neutral": orig["p_neutral"],
                "orig_p_positive": orig["p_positive"],
                "orig_pred": orig["pred_label"],
                "orig_conf": orig["confidence"],
                "orig_S": orig["sentiment_score"],
                "orig_correct": orig["pred_label"] == gold,
                "cons_emoji": cons["emoji"],
                "cons_p_negative": cons["p_negative"],
                "cons_p_neutral": cons["p_neutral"],
                "cons_p_positive": cons["p_positive"],
                "cons_pred": cons["pred_label"],
                "cons_conf": cons["confidence"],
                "cons_S": cons["sentiment_score"],
                "cons_changed": cons["pred_label"] != orig["pred_label"],
                "cons_align_shift": round(align_shift_cons, 6),
                "cons_delta_p_gold": round(p_gold_cons - p_gold_orig, 6),
                "cons_delta_conf": round(cons["confidence"] - orig["confidence"], 6),
                "conf_emoji": conf["emoji"],
                "conf_p_negative": conf["p_negative"],
                "conf_p_neutral": conf["p_neutral"],
                "conf_p_positive": conf["p_positive"],
                "conf_pred": conf["pred_label"],
                "conf_conf": conf["confidence"],
                "conf_S": conf["sentiment_score"],
                "conf_changed": conf["pred_label"] != orig["pred_label"],
                "conf_align_shift": round(align_shift_conf, 6),
                "conf_delta_p_gold": round(p_gold_conf - p_gold_orig, 6),
                "conf_behavior": conf_behavior,
            }
        )

    wide_df = pd.DataFrame(wide_rows)
    assert len(wide_df) == config.TOTAL_TEXTS, (
        f"Expected {config.TOTAL_TEXTS} wide rows, got {len(wide_df)}"
    )
    wide_df.to_csv(config.PREDICTIONS_WIDE_PATH, index=False, encoding="utf-8")
    print(f"[Stage 3] Saved {len(wide_df)} wide rows -> {config.PREDICTIONS_WIDE_PATH}")

    # Save reproducibility metadata
    metadata = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "os": platform.platform(),
        "random_seed": config.RANDOM_SEED,
        "model_name": config.MODEL_NAME,
        "model_revision": config.MODEL_REVISION,
        "id2label": id2label,
        "tweeteval_repo": config.TWEETEVAL_REPO,
        "tweeteval_subset": config.TWEETEVAL_SUBSET,
        "tweeteval_split": config.TWEETEVAL_SPLIT,
        "tweeteval_revision": config.TWEETEVAL_REVISION,
        "emojis": {
            "positive": {"char": config.EMOJI_POSITIVE, "codepoint": "U+1F604"},
            "negative": {"char": config.EMOJI_NEGATIVE, "codepoint": "U+1F620"},
        },
        "packages": collect_package_versions(),
    }
    with open(config.RUN_METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    print(f"[Stage 3] Saved run metadata -> {config.RUN_METADATA_PATH}")

    return pred_df, wide_df


if __name__ == "__main__":
    run_inference()
