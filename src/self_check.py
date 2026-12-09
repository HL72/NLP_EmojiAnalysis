"""Stage 6: Automated self-check script covering all Section 9 requirements.

Verifies:
1. selected_texts.csv has exactly 40 rows: 2 datasets x 2 polarities x 10.
2. Zero selected texts contain emojis, emoticons, @mentions, URLs, hashtags, or PII patterns.
3. test_cases.csv has exactly 120 rows, 3 conditions per text differing ONLY by trailing emoji.
4. Every prediction row in results/predictions.csv has probability sum within 1e-4 of 1.0.
5. Output files exist and figures F1-F4 exist.
6. Computes SHA-256 checksum of results/predictions.csv for exact reproducibility verification.
7. Optionally cross-checks report.md existence and records checklist results in results/self_check.md.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config
from src.utils import (
    has_emoji_or_symbol,
    has_emoticon,
    has_hashtag,
    has_mention_or_url_or_pii,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_self_check() -> bool:
    checks: list[tuple[str, bool, str]] = []

    # Check 1: selected_texts.csv structure & balance
    sel = pd.read_csv(config.SELECTED_TEXTS_PATH, encoding="utf-8")
    counts = sel.groupby(["dataset", "gold"]).size().to_dict()
    expected = {
        ("tweeteval", "positive"): 10,
        ("tweeteval", "negative"): 10,
        ("realworld", "positive"): 10,
        ("realworld", "negative"): 10,
    }
    ok1 = len(sel) == 40 and counts == expected and sel["text"].nunique() == 40
    checks.append(
        (
            "1. `data/selected_texts.csv` 恰 40 列（2 資料集 × 2 極性 × 10，無重複文本）",
            ok1,
            f"rows={len(sel)}, counts={counts}, unique_texts={sel['text'].nunique()}",
        )
    )

    # Check 2: Zero emoji, emoticon, @, URL, hashtag, PII in selected texts
    violations = []
    for _, row in sel.iterrows():
        t = str(row["text"])
        if has_emoji_or_symbol(t):
            violations.append((row["text_id"], "emoji"))
        if has_emoticon(t):
            violations.append((row["text_id"], "emoticon"))
        if has_mention_or_url_or_pii(t):
            violations.append((row["text_id"], "mention/url/pii"))
        if has_hashtag(t):
            violations.append((row["text_id"], "hashtag"))
    ok2 = len(violations) == 0
    checks.append(
        (
            "2. 無任何文本含 emoji、文字表情、@帳號、連結、hashtag 或個資模式",
            ok2,
            "violations=0" if ok2 else f"violations={violations}",
        )
    )

    # Check 3: test_cases.csv exactly 120 rows, 3 conditions differing ONLY by trailing emoji
    tc = pd.read_csv(config.TEST_CASES_PATH, keep_default_na=False, encoding="utf-8")
    tc_errors = []
    if len(tc) != 120:
        tc_errors.append(f"rows={len(tc)}")
    for tid, grp in tc.groupby("text_id"):
        if set(grp["condition"]) != {"original", "consistent", "conflicting"}:
            tc_errors.append(f"{tid}:missing_cond")
            continue
        by_c = {r["condition"]: r for r in grp.to_dict(orient="records")}
        orig = by_c["original"]["input_text"]
        gold = by_c["original"]["gold"]
        exp_cons = f"{orig} {config.EMOJI_BY_POLARITY[gold]}"
        exp_conf = f"{orig} {config.EMOJI_BY_POLARITY[config.OPPOSITE_POLARITY[gold]]}"
        if by_c["consistent"]["input_text"] != exp_cons:
            tc_errors.append(f"{tid}:cons_mismatch")
        if by_c["conflicting"]["input_text"] != exp_conf:
            tc_errors.append(f"{tid}:conf_mismatch")
    ok3 = len(tc_errors) == 0
    checks.append(
        (
            "3. `data/test_cases.csv` 恰 120 列，每則 3 版本僅差結尾半形空格與指定 emoji（😄/😠）",
            ok3,
            f"rows={len(tc)}, unique_texts={tc['text_id'].nunique()}, errors={len(tc_errors)}",
        )
    )

    # Check 4: Probability sums within 1e-4 of 1.0
    pred = pd.read_csv(config.PREDICTIONS_PATH, encoding="utf-8")
    prob_sums = pred["p_negative"] + pred["p_neutral"] + pred["p_positive"]
    max_err = float((prob_sums - 1.0).abs().max())
    ok4 = len(pred) == 120 and max_err < 1e-4
    checks.append(
        (
            "4. `results/predictions.csv` 恰 120 列，每列三類機率總和 ≈ 1（誤差 < 1e-4）",
            ok4,
            f"rows={len(pred)}, max_abs_error={max_err:.2e}",
        )
    )

    # Check 5: Required artifacts & figures exist
    required_files = [
        config.SELECTED_TEXTS_PATH,
        config.TEST_CASES_PATH,
        config.ANNOTATION_SHEET_PATH,
        config.PREDICTIONS_PATH,
        config.PREDICTIONS_WIDE_PATH,
        config.SUMMARY_METRICS_PATH,
        config.STATS_TESTS_PATH,
        config.CASE_STUDIES_PATH,
        config.RUN_METADATA_PATH,
        config.FIGURES_DIR / "F1_change_rate.png",
        config.FIGURES_DIR / "F2_consistent_confidence.png",
        config.FIGURES_DIR / "F3_conflicting_behavior.png",
        config.FIGURES_DIR / "F4_sentiment_shift.png",
        config.ROOT_DIR / "demo" / "app.py",
    ]
    missing = [str(p.relative_to(config.ROOT_DIR)) for p in required_files if not p.exists()]
    ok5 = len(missing) == 0
    checks.append(
        (
            "5. 所有必要資料、推論表、統計檢定、案例研究、4 張圖表與 demo 腳本均已產出",
            ok5,
            f"checked={len(required_files)}, missing={len(missing)}",
        )
    )

    # Check 6: SHA-256 fingerprint for reproducibility check
    pred_sha = sha256_file(config.PREDICTIONS_PATH)
    checks.append(
        (
            "6. `results/predictions.csv` SHA-256 雜湊值（用於重跑一致性驗證）",
            True,
            f"`{pred_sha}`",
        )
    )

    # Check 7: Verify no PII columns in raw/selected files
    pii_cols = {"author", "handle", "did", "username", "url", "uri", "link", "email", "display_name"}
    pii_found = []
    for p in (
        config.TWEETEVAL_CANDIDATES_PATH,
        config.BLUESKY_CANDIDATES_PATH,
        config.SELECTED_TEXTS_PATH,
        config.TEST_CASES_PATH,
        config.ANNOTATION_SHEET_PATH,
    ):
        if p.exists():
            cols = set(pd.read_csv(p, nrows=1).columns.str.lower())
            overlap = cols & pii_cols
            if overlap:
                pii_found.append((p.name, sorted(overlap)))
    ok7 = len(pii_found) == 0
    checks.append(
        (
            "7. 所有資料檔皆不含帳號、連結、DID、姓名等個資欄位",
            ok7,
            "pii_columns_found=0" if ok7 else f"pii_found={pii_found}",
        )
    )

    all_passed = all(c[1] for c in checks)

    lines = [
        "# Stage 6 Self-Check Report (`results/self_check.md`)",
        "",
        f"Overall status: **{'PASS' if all_passed else 'FAIL'}**",
        "",
        "| 檢查項目 | 結果 | 細節 |",
        "| :--- | :---: | :--- |",
    ]
    for desc, ok, detail in checks:
        lines.append(f"| {desc} | {'PASS' if ok else 'FAIL'} | {detail} |")
    lines.append("")

    config.SELF_CHECK_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"[Stage 6] Self-check {'PASSED' if all_passed else 'FAILED'} -> {config.SELF_CHECK_PATH}")
    print(f"[Stage 6] predictions.csv SHA-256 = {pred_sha}")
    if not all_passed:
        sys.exit(1)
    return all_passed


if __name__ == "__main__":
    run_self_check()
