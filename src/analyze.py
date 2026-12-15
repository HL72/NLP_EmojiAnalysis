"""Stage 4A: Statistical analysis for RQ1-RQ4, sensitivity analysis, and ceiling checks.

Strictly follows Section 6:
- Computes baseline accuracy, prediction distribution, and sensitivity subset (orig_correct == True).
- RQ1: Prediction change rates by dataset x polarity (Wilson 95% CI) + Wilcoxon on align_shift with effective n.
- RQ2: Paired Wilcoxon on delta_p_gold and delta_conf + 10,000-resample bootstrap 95% CI + ceiling effect checks.
- RQ3: Conflicting outcomes (text-following / emoji-following / neutral) + exact binomial test (excl. neutral)
  + polarity asymmetry description.
- RQ4: Dataset comparison (TweetEval vs Bluesky) via Fisher's exact & Mann-Whitney U with effect sizes and 95% CIs.
- Outputs results/summary_metrics.csv, results/stats_tests.md, and results/case_studies_data.json.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float, float]:
    """Return (proportion, ci_low, ci_high) using Wilson score interval."""
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return p, max(0.0, center - half), min(1.0, center + half)


def bootstrap_ci_1sample(
    values: np.ndarray,
    stat_fn=np.median,
    n_boot: int = config.BOOTSTRAP_N,
    seed: int = config.RANDOM_SEED,
) -> tuple[float, float, float]:
    """Return (point_est, ci_low, ci_high) via percentile bootstrap."""
    arr = np.asarray(values, dtype=float)
    if len(arr) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    boot_stats = stat_fn(arr[idx], axis=1)
    est = float(stat_fn(arr))
    lo, hi = np.percentile(boot_stats, [2.5, 97.5])
    return est, float(lo), float(hi)


def bootstrap_diff_2sample(
    a: np.ndarray,
    b: np.ndarray,
    stat_fn=np.median,
    n_boot: int = config.BOOTSTRAP_N,
    seed: int = config.RANDOM_SEED,
) -> tuple[float, float, float]:
    """Return (stat(a)-stat(b), ci_low, ci_high) via two-sample bootstrap."""
    arr_a = np.asarray(a, dtype=float)
    arr_b = np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    idx_a = rng.integers(0, len(arr_a), size=(n_boot, len(arr_a)))
    idx_b = rng.integers(0, len(arr_b), size=(n_boot, len(arr_b)))
    diffs = stat_fn(arr_a[idx_a], axis=1) - stat_fn(arr_b[idx_b], axis=1)
    est = float(stat_fn(arr_a) - stat_fn(arr_b))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return est, float(lo), float(hi)


def wilcoxon_against_zero(values: np.ndarray, seed: int = config.RANDOM_SEED) -> dict[str, Any]:
    """Two-sided Wilcoxon signed-rank test against 0, plus rank-biserial r and bootstrap CIs."""
    arr = np.asarray(values, dtype=float)
    nonzero = arr[arr != 0.0]
    eff_n = int(len(nonzero))
    med, med_lo, med_hi = bootstrap_ci_1sample(arr, np.median, seed=seed)
    mean, mean_lo, mean_hi = bootstrap_ci_1sample(arr, np.mean, seed=seed + 1)
    iqr = float(np.percentile(arr, 75) - np.percentile(arr, 25)) if len(arr) > 0 else float("nan")

    if eff_n == 0:
        return {
            "n": int(len(arr)),
            "effective_n": 0,
            "n_positive": 0,
            "n_negative": 0,
            "median": med,
            "median_ci_low": med_lo,
            "median_ci_high": med_hi,
            "mean": mean,
            "mean_ci_low": mean_lo,
            "mean_ci_high": mean_hi,
            "iqr": iqr,
            "W": float("nan"),
            "p_value": float("nan"),
            "rank_biserial_r": float("nan"),
        }

    res = stats.wilcoxon(nonzero, alternative="two-sided", zero_method="wilcox")
    # Matched-pairs rank-biserial correlation: r = (W+ - W-) / (n*(n+1)/2)
    ranks = stats.rankdata(np.abs(nonzero))
    w_plus = float(ranks[nonzero > 0].sum())
    w_minus = float(ranks[nonzero < 0].sum())
    total_rank_sum = eff_n * (eff_n + 1) / 2.0
    r_rb = (w_plus - w_minus) / total_rank_sum

    return {
        "n": int(len(arr)),
        "effective_n": eff_n,
        "n_positive": int((nonzero > 0).sum()),
        "n_negative": int((nonzero < 0).sum()),
        "median": round(med, 6),
        "median_ci_low": round(med_lo, 6),
        "median_ci_high": round(med_hi, 6),
        "mean": round(mean, 6),
        "mean_ci_low": round(mean_lo, 6),
        "mean_ci_high": round(mean_hi, 6),
        "iqr": round(iqr, 6),
        "W": float(res.statistic),
        "p_value": float(res.pvalue),
        "rank_biserial_r": round(float(r_rb), 4),
    }


def mannwhitney_comparison(
    a: np.ndarray,
    b: np.ndarray,
    seed: int = config.RANDOM_SEED,
) -> dict[str, Any]:
    """Compare two independent samples (a = tweeteval, b = realworld) via Mann-Whitney U."""
    arr_a = np.asarray(a, dtype=float)
    arr_b = np.asarray(b, dtype=float)
    res = stats.mannwhitneyu(arr_a, arr_b, alternative="two-sided")
    # Cliff's delta / rank-biserial correlation in direction (a > b): (2*U)/(n1*n2) - 1
    n1, n2 = len(arr_a), len(arr_b)
    rank_biserial_a_gt_b = (2.0 * float(res.statistic)) / (n1 * n2) - 1.0
    med_diff, ci_lo, ci_hi = bootstrap_diff_2sample(arr_a, arr_b, np.median, seed=seed)
    return {
        "n_tweeteval": n1,
        "n_realworld": n2,
        "median_tweeteval": round(float(np.median(arr_a)), 6),
        "median_realworld": round(float(np.median(arr_b)), 6),
        "median_diff_te_minus_rw": round(med_diff, 6),
        "diff_ci_low": round(ci_lo, 6),
        "diff_ci_high": round(ci_hi, 6),
        "U_statistic": float(res.statistic),
        "p_value": float(res.pvalue),
        "rank_biserial_r": round(rank_biserial_a_gt_b, 4),
    }


def fisher_comparison(
    k1: int,
    n1: int,
    k2: int,
    n2: int,
    seed: int = config.RANDOM_SEED,
) -> dict[str, Any]:
    """Compare binary rates (1 = tweeteval, 2 = realworld) via Fisher's exact test."""
    table = [[k1, n1 - k1], [k2, n2 - k2]]
    odds_ratio, p_val = stats.fisher_exact(table, alternative="two-sided")
    a = np.array([1.0] * k1 + [0.0] * (n1 - k1))
    b = np.array([1.0] * k2 + [0.0] * (n2 - k2))
    diff, ci_lo, ci_hi = bootstrap_diff_2sample(a, b, np.mean, seed=seed)
    return {
        "k_tweeteval": k1,
        "n_tweeteval": n1,
        "rate_tweeteval": round(k1 / n1, 6),
        "k_realworld": k2,
        "n_realworld": n2,
        "rate_realworld": round(k2 / n2, 6),
        "diff_te_minus_rw": round(diff, 6),
        "diff_ci_low": round(ci_lo, 6),
        "diff_ci_high": round(ci_hi, 6),
        "odds_ratio": float(odds_ratio) if np.isfinite(odds_ratio) else "inf",
        "p_value": float(p_val),
    }


def fmt_p(p: float) -> str:
    if math.isnan(p):
        return "NA"
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"


def fmt_pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def analyze() -> None:
    if not config.PREDICTIONS_WIDE_PATH.exists():
        raise FileNotFoundError(f"Missing {config.PREDICTIONS_WIDE_PATH}. Run Stage 3 first.")

    wide = pd.read_csv(config.PREDICTIONS_WIDE_PATH, encoding="utf-8")
    assert len(wide) == config.TOTAL_TEXTS, (
        f"Expected {config.TOTAL_TEXTS} rows, found {len(wide)}"
    )

    # Load annotation agreement status if available
    agreement_path = config.RESULTS_DIR / "annotation_agreement.json"
    agreement_info = (
        json.loads(agreement_path.read_text(encoding="utf-8"))
        if agreement_path.exists()
        else {"human_verification_completed": False, "cohen_kappa": None}
    )

    # Add orig_p_gold column for ceiling effect checks
    wide["orig_p_gold"] = np.where(
        wide["gold"] == "positive", wide["orig_p_positive"], wide["orig_p_negative"]
    )
    wide["cons_p_gold"] = np.where(
        wide["gold"] == "positive", wide["cons_p_positive"], wide["cons_p_negative"]
    )

    sens = wide[wide["orig_correct"]].copy()

    summary_rows: list[dict[str, Any]] = []

    def add_metric(
        section: str,
        subset: str,
        metric: str,
        value: float,
        n: int,
        k: int | str = "",
        ci_low: float | str = "",
        ci_high: float | str = "",
        p_value: float | str = "",
        effect_size: float | str = "",
        note: str = "",
    ) -> None:
        summary_rows.append(
            {
                "section": section,
                "subset": subset,
                "metric": metric,
                "k": k,
                "n": n,
                "value": round(float(value), 6) if isinstance(value, (int, float, np.floating)) and not math.isnan(float(value)) else value,
                "ci_low": round(float(ci_low), 6) if isinstance(ci_low, (int, float, np.floating)) and not math.isnan(float(ci_low)) else ci_low,
                "ci_high": round(float(ci_high), 6) if isinstance(ci_high, (int, float, np.floating)) and not math.isnan(float(ci_high)) else ci_high,
                "p_value": float(p_value) if isinstance(p_value, (int, float, np.floating)) and not math.isnan(float(p_value)) else p_value,
                "effect_size": round(float(effect_size), 4) if isinstance(effect_size, (int, float, np.floating)) and not math.isnan(float(effect_size)) else effect_size,
                "note": note,
            }
        )

    # ------------------------------------------------------------------
    # (a) Baseline accuracy & prediction distribution
    # ------------------------------------------------------------------
    baseline_summary = {}
    for label, df_sub in [
        ("overall", wide),
        ("tweeteval", wide[wide["dataset"] == "tweeteval"]),
        ("realworld", wide[wide["dataset"] == "realworld"]),
    ]:
        k_corr = int(df_sub["orig_correct"].sum())
        n_sub = int(len(df_sub))
        acc, lo, hi = wilson_ci(k_corr, n_sub)
        dist = df_sub["orig_pred"].value_counts().to_dict()
        baseline_summary[label] = {
            "k_correct": k_corr,
            "n": n_sub,
            "accuracy": acc,
            "ci_low": lo,
            "ci_high": hi,
            "pred_negative": int(dist.get("negative", 0)),
            "pred_neutral": int(dist.get("neutral", 0)),
            "pred_positive": int(dist.get("positive", 0)),
        }
        add_metric("Baseline", label, "original_accuracy", acc, n_sub, k_corr, lo, hi, note="neutral counts as wrong")

    # ------------------------------------------------------------------
    # (b) RQ1: Prediction change rates & align_shift Wilcoxon
    # ------------------------------------------------------------------
    rq1_rates = []
    subsets_for_rq1 = [
        ("overall", wide),
        ("tweeteval", wide[wide["dataset"] == "tweeteval"]),
        ("realworld", wide[wide["dataset"] == "realworld"]),
        ("tweeteval_positive", wide[(wide["dataset"] == "tweeteval") & (wide["gold"] == "positive")]),
        ("tweeteval_negative", wide[(wide["dataset"] == "tweeteval") & (wide["gold"] == "negative")]),
        ("realworld_positive", wide[(wide["dataset"] == "realworld") & (wide["gold"] == "positive")]),
        ("realworld_negative", wide[(wide["dataset"] == "realworld") & (wide["gold"] == "negative")]),
        ("sensitivity_orig_correct", sens),
    ]
    for sub_name, df_sub in subsets_for_rq1:
        n_sub = int(len(df_sub))
        for cond, col in [("consistent", "cons_changed"), ("conflicting", "conf_changed")]:
            k_chg = int(df_sub[col].sum())
            rate, lo, hi = wilson_ci(k_chg, n_sub)
            rq1_rates.append(
                {
                    "subset": sub_name,
                    "condition": cond,
                    "k": k_chg,
                    "n": n_sub,
                    "rate": rate,
                    "ci_low": lo,
                    "ci_high": hi,
                }
            )
            add_metric("RQ1", sub_name, f"change_rate_{cond}", rate, n_sub, k_chg, lo, hi, note="Wilson 95% CI")

    rq1_shifts = {}
    for sub_name, df_sub in [
        ("overall", wide),
        ("tweeteval", wide[wide["dataset"] == "tweeteval"]),
        ("realworld", wide[wide["dataset"] == "realworld"]),
        ("sensitivity_orig_correct", sens),
    ]:
        for cond, col in [("consistent", "cons_align_shift"), ("conflicting", "conf_align_shift")]:
            res = wilcoxon_against_zero(df_sub[col].to_numpy())
            rq1_shifts[f"{sub_name}_{cond}"] = res
            add_metric(
                "RQ1",
                sub_name,
                f"align_shift_{cond}_median",
                res["median"],
                res["n"],
                res["effective_n"],
                res["median_ci_low"],
                res["median_ci_high"],
                res["p_value"],
                res["rank_biserial_r"],
                note=f"Wilcoxon W={res['W']}, eff_n={res['effective_n']}, mean={res['mean']:.4f}",
            )

    # ------------------------------------------------------------------
    # (c) RQ2: Consistent condition delta_p_gold, delta_conf, ceiling effect
    # ------------------------------------------------------------------
    rq2_tests = {}
    ceiling_summary = {}
    for sub_name, df_sub in [
        ("overall", wide),
        ("tweeteval", wide[wide["dataset"] == "tweeteval"]),
        ("realworld", wide[wide["dataset"] == "realworld"]),
        ("sensitivity_orig_correct", sens),
    ]:
        res_pg = wilcoxon_against_zero(df_sub["cons_delta_p_gold"].to_numpy(), seed=config.RANDOM_SEED)
        res_cf = wilcoxon_against_zero(df_sub["cons_delta_conf"].to_numpy(), seed=config.RANDOM_SEED + 10)
        rq2_tests[f"{sub_name}_delta_p_gold"] = res_pg
        rq2_tests[f"{sub_name}_delta_conf"] = res_cf

        add_metric(
            "RQ2",
            sub_name,
            "cons_delta_p_gold_median",
            res_pg["median"],
            res_pg["n"],
            res_pg["effective_n"],
            res_pg["median_ci_low"],
            res_pg["median_ci_high"],
            res_pg["p_value"],
            res_pg["rank_biserial_r"],
            note=f"Wilcoxon W={res_pg['W']}, mean={res_pg['mean']:.4f}",
        )
        add_metric(
            "RQ2",
            sub_name,
            "cons_delta_conf_median",
            res_cf["median"],
            res_cf["n"],
            res_cf["effective_n"],
            res_cf["median_ci_low"],
            res_cf["median_ci_high"],
            res_cf["p_value"],
            res_cf["rank_biserial_r"],
            note=f"Wilcoxon W={res_cf['W']}, mean={res_cf['mean']:.4f}",
        )

        # Ceiling effect check
        n_sub = int(len(df_sub))
        k_pg90 = int((df_sub["orig_p_gold"] >= 0.90).sum())
        k_pg95 = int((df_sub["orig_p_gold"] >= 0.95).sum())
        k_cf90 = int((df_sub["orig_conf"] >= 0.90).sum())
        k_cf95 = int((df_sub["orig_conf"] >= 0.95).sum())
        ceiling_summary[sub_name] = {
            "n": n_sub,
            "orig_p_gold_ge_090_k": k_pg90,
            "orig_p_gold_ge_090_rate": k_pg90 / n_sub,
            "orig_p_gold_ge_095_k": k_pg95,
            "orig_p_gold_ge_095_rate": k_pg95 / n_sub,
            "orig_conf_ge_090_k": k_cf90,
            "orig_conf_ge_090_rate": k_cf90 / n_sub,
            "orig_conf_ge_095_k": k_cf95,
            "orig_conf_ge_095_rate": k_cf95 / n_sub,
            "median_delta_p_gold_below_090": float(df_sub.loc[df_sub["orig_p_gold"] < 0.90, "cons_delta_p_gold"].median())
            if (df_sub["orig_p_gold"] < 0.90).any()
            else float("nan"),
            "median_delta_p_gold_ge_090": float(df_sub.loc[df_sub["orig_p_gold"] >= 0.90, "cons_delta_p_gold"].median())
            if (df_sub["orig_p_gold"] >= 0.90).any()
            else float("nan"),
        }
        add_metric(
            "RQ2_Ceiling",
            sub_name,
            "orig_p_gold_ge_090",
            k_pg90 / n_sub,
            n_sub,
            k_pg90,
            *wilson_ci(k_pg90, n_sub)[1:],
            note="Ceiling proportion (orig p_gold >= 0.90)",
        )
        add_metric(
            "RQ2_Ceiling",
            sub_name,
            "orig_p_gold_ge_095",
            k_pg95 / n_sub,
            n_sub,
            k_pg95,
            *wilson_ci(k_pg95, n_sub)[1:],
            note="Ceiling proportion (orig p_gold >= 0.95)",
        )

    # ------------------------------------------------------------------
    # (d) RQ3: Conflicting condition behavior + exact binomial + asymmetry
    # ------------------------------------------------------------------
    rq3_summary = {}
    for sub_name, df_sub in [
        ("overall", wide),
        ("tweeteval", wide[wide["dataset"] == "tweeteval"]),
        ("realworld", wide[wide["dataset"] == "realworld"]),
        ("sensitivity_orig_correct", sens),
    ]:
        n_sub = int(len(df_sub))
        k_text = int((df_sub["conf_behavior"] == "text-following").sum())
        k_emoji = int((df_sub["conf_behavior"] == "emoji-following").sum())
        k_neu = int((df_sub["conf_behavior"] == "neutral").sum())
        n_non_neu = k_text + k_emoji
        binom_res = stats.binomtest(k_text, n_non_neu, p=0.5, alternative="two-sided")
        binom_ci = binom_res.proportion_ci(confidence_level=0.95, method="exact")

        r_text, lo_t, hi_t = wilson_ci(k_text, n_sub)
        r_emoji, lo_e, hi_e = wilson_ci(k_emoji, n_sub)
        r_neu, lo_n, hi_n = wilson_ci(k_neu, n_sub)

        rq3_summary[sub_name] = {
            "n": n_sub,
            "text_following_k": k_text,
            "text_following_rate": r_text,
            "text_following_ci": (lo_t, hi_t),
            "emoji_following_k": k_emoji,
            "emoji_following_rate": r_emoji,
            "emoji_following_ci": (lo_e, hi_e),
            "neutral_k": k_neu,
            "neutral_rate": r_neu,
            "neutral_ci": (lo_n, hi_n),
            "non_neutral_n": n_non_neu,
            "text_among_non_neutral": k_text / n_non_neu if n_non_neu > 0 else float("nan"),
            "binom_ci_low": float(binom_ci.low),
            "binom_ci_high": float(binom_ci.high),
            "binom_p_value": float(binom_res.pvalue),
        }
        add_metric("RQ3", sub_name, "conf_text_following_rate", r_text, n_sub, k_text, lo_t, hi_t)
        add_metric("RQ3", sub_name, "conf_emoji_following_rate", r_emoji, n_sub, k_emoji, lo_e, hi_e)
        add_metric("RQ3", sub_name, "conf_neutral_rate", r_neu, n_sub, k_neu, lo_n, hi_n)
        add_metric(
            "RQ3",
            sub_name,
            "conf_text_vs_emoji_excl_neutral",
            k_text / n_non_neu,
            n_non_neu,
            k_text,
            float(binom_ci.low),
            float(binom_ci.high),
            float(binom_res.pvalue),
            note="Exact two-sided binomial test vs p=0.5 (Clopper-Pearson 95% CI)",
        )

    # Polarity asymmetry under conflict (descriptive)
    asymmetry = {}
    for grp_name, df_sub in [
        ("pos_text_plus_angry_all", wide[wide["gold"] == "positive"]),
        ("neg_text_plus_happy_all", wide[wide["gold"] == "negative"]),
        ("pos_text_plus_angry_tweeteval", wide[(wide["dataset"] == "tweeteval") & (wide["gold"] == "positive")]),
        ("neg_text_plus_happy_tweeteval", wide[(wide["dataset"] == "tweeteval") & (wide["gold"] == "negative")]),
        ("pos_text_plus_angry_realworld", wide[(wide["dataset"] == "realworld") & (wide["gold"] == "positive")]),
        ("neg_text_plus_happy_realworld", wide[(wide["dataset"] == "realworld") & (wide["gold"] == "negative")]),
    ]:
        n_sub = int(len(df_sub))
        med, med_lo, med_hi = bootstrap_ci_1sample(df_sub["conf_align_shift"].to_numpy(), np.median)
        mean_val = float(df_sub["conf_align_shift"].mean())
        asymmetry[grp_name] = {
            "n": n_sub,
            "text_following_k": int((df_sub["conf_behavior"] == "text-following").sum()),
            "emoji_following_k": int((df_sub["conf_behavior"] == "emoji-following").sum()),
            "neutral_k": int((df_sub["conf_behavior"] == "neutral").sum()),
            "changed_k": int(df_sub["conf_changed"].sum()),
            "median_align_shift": round(med, 6),
            "median_ci_low": round(med_lo, 6),
            "median_ci_high": round(med_hi, 6),
            "mean_align_shift": round(mean_val, 6),
        }
        add_metric(
            "RQ3_Asymmetry",
            grp_name,
            "conf_align_shift_median",
            med,
            n_sub,
            int(df_sub["conf_changed"].sum()),
            med_lo,
            med_hi,
            note=f"mean={mean_val:.4f}, text={asymmetry[grp_name]['text_following_k']}, emoji={asymmetry[grp_name]['emoji_following_k']}, neu={asymmetry[grp_name]['neutral_k']}",
        )

    # ------------------------------------------------------------------
    # (e) RQ4: Dataset comparison (TweetEval vs Bluesky / realworld)
    # ------------------------------------------------------------------
    te = wide[wide["dataset"] == "tweeteval"]
    rw = wide[wide["dataset"] == "realworld"]

    rq4_binary = {
        "baseline_accuracy": fisher_comparison(
            int(te["orig_correct"].sum()), len(te), int(rw["orig_correct"].sum()), len(rw), seed=config.RANDOM_SEED + 1
        ),
        "change_rate_consistent": fisher_comparison(
            int(te["cons_changed"].sum()), len(te), int(rw["cons_changed"].sum()), len(rw), seed=config.RANDOM_SEED + 2
        ),
        "change_rate_conflicting": fisher_comparison(
            int(te["conf_changed"].sum()), len(te), int(rw["conf_changed"].sum()), len(rw), seed=config.RANDOM_SEED + 3
        ),
        "conf_text_following_rate": fisher_comparison(
            int((te["conf_behavior"] == "text-following").sum()),
            len(te),
            int((rw["conf_behavior"] == "text-following").sum()),
            len(rw),
            seed=config.RANDOM_SEED + 4,
        ),
        "conf_emoji_following_rate": fisher_comparison(
            int((te["conf_behavior"] == "emoji-following").sum()),
            len(te),
            int((rw["conf_behavior"] == "emoji-following").sum()),
            len(rw),
            seed=config.RANDOM_SEED + 5,
        ),
    }

    for metric_name, res in rq4_binary.items():
        add_metric(
            "RQ4_Binary",
            "tweeteval_vs_realworld",
            metric_name,
            res["diff_te_minus_rw"],
            res["n_tweeteval"] + res["n_realworld"],
            f"{res['k_tweeteval']}/{res['n_tweeteval']} vs {res['k_realworld']}/{res['n_realworld']}",
            res["diff_ci_low"],
            res["diff_ci_high"],
            res["p_value"],
            note=f"Fisher exact OR={res['odds_ratio']}",
        )

    rq4_continuous = {
        "cons_align_shift": mannwhitney_comparison(
            te["cons_align_shift"].to_numpy(), rw["cons_align_shift"].to_numpy(), seed=config.RANDOM_SEED + 21
        ),
        "conf_align_shift": mannwhitney_comparison(
            te["conf_align_shift"].to_numpy(), rw["conf_align_shift"].to_numpy(), seed=config.RANDOM_SEED + 22
        ),
        "cons_delta_p_gold": mannwhitney_comparison(
            te["cons_delta_p_gold"].to_numpy(), rw["cons_delta_p_gold"].to_numpy(), seed=config.RANDOM_SEED + 23
        ),
        "cons_delta_conf": mannwhitney_comparison(
            te["cons_delta_conf"].to_numpy(), rw["cons_delta_conf"].to_numpy(), seed=config.RANDOM_SEED + 24
        ),
    }

    for metric_name, res in rq4_continuous.items():
        add_metric(
            "RQ4_Continuous",
            "tweeteval_vs_realworld",
            metric_name,
            res["median_diff_te_minus_rw"],
            res["n_tweeteval"] + res["n_realworld"],
            "",
            res["diff_ci_low"],
            res["diff_ci_high"],
            res["p_value"],
            res["rank_biserial_r"],
            note=f"Mann-Whitney U={res['U_statistic']}, te_med={res['median_tweeteval']:.4f}, rw_med={res['median_realworld']:.4f}",
        )

    # Save summary_metrics.csv
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(config.SUMMARY_METRICS_PATH, index=False, encoding="utf-8")
    print(f"[Stage 4] Saved summary metrics -> {config.SUMMARY_METRICS_PATH}")

    # ------------------------------------------------------------------
    # Select Case Studies Data (Section 7: 3-5 cases, largest |align_shift|
    # & prediction flips across both datasets + 1 clear text-following control)
    # ------------------------------------------------------------------
    wide["max_abs_shift"] = np.maximum(wide["cons_align_shift"].abs(), wide["conf_align_shift"].abs())
    wide["any_flip"] = wide["cons_changed"] | wide["conf_changed"]

    te_top = wide[wide["dataset"] == "tweeteval"].sort_values(
        by=["any_flip", "max_abs_shift"], ascending=[False, False]
    ).head(2)
    rw_top = wide[wide["dataset"] == "realworld"].sort_values(
        by=["any_flip", "max_abs_shift"], ascending=[False, False]
    ).head(2)
    # Control: text-following under conflict with minimal shift (strong text dominance)
    control_pool = wide[
        (wide["orig_correct"])
        & (~wide["any_flip"])
        & (wide["conf_behavior"] == "text-following")
    ].sort_values(by="max_abs_shift", ascending=True)
    # Pick a clear everyday Bluesky negative or TweetEval positive with tiny shift
    control_row = control_pool.iloc[0:1]

    case_studies_payload = {
        "tweeteval_top_shifted": te_top.to_dict(orient="records"),
        "realworld_top_shifted": rw_top.to_dict(orient="records"),
        "text_following_control": control_row.to_dict(orient="records"),
        "notable_additional_high_shift": wide[
            ~wide["text_id"].isin(
                list(te_top["text_id"]) + list(rw_top["text_id"]) + list(control_row["text_id"])
            )
        ]
        .sort_values(by="max_abs_shift", ascending=False)
        .head(3)
        .to_dict(orient="records"),
    }
    with open(config.CASE_STUDIES_DATA_PATH, "w", encoding="utf-8") as f:
        json.dump(case_studies_payload, f, indent=2, ensure_ascii=False)
    print(f"[Stage 4] Saved case study data -> {config.CASE_STUDIES_DATA_PATH}")

    # ------------------------------------------------------------------
    # Write detailed results/stats_tests.md
    # ------------------------------------------------------------------
    lines: list[str] = []
    n_te_total = int(len(te))
    n_rw_total = int(len(rw))
    n_all_total = int(len(wide))
    lines.append("# Statistical Analysis & Hypothesis Tests (`results/stats_tests.md`)")
    lines.append("")
    lines.append(
        f"> **Note on exploratory inference & annotation status**: Sample size is $n = {n_te_total}$ for TweetEval and "
        f"$n = {n_rw_total}$ for Bluesky ($N = {n_all_total}$ total, {n_all_total * 3} test cases). All p-values are "
        "**exploratory**; interpretation emphasizes effect sizes and 95% confidence intervals (Wilson score for "
        "proportions, 10,000-resample percentile bootstrap with seed 42 for continuous quantities and differences, "
        "exact Clopper-Pearson for binomial). Softmax probabilities are uncalibrated model outputs, not calibrated human confidence."
    )
    lines.append("")
    if agreement_info.get("human_verification_completed"):
        lines.append(
            f"- **Annotation status**: Dual human verification completed on Bluesky "
            f"(n={agreement_info['n_double_annotated']}, 3-way Cohen's kappa = {agreement_info['cohen_kappa']:.4f}, "
            f"binary pos/neg kappa = {agreement_info.get('cohen_kappa_binary', 'NA')}, "
            f"agreements = {agreement_info['n_agreements']} "
            f"[pos={agreement_info.get('n_agreed_positive', 0)}, neg={agreement_info.get('n_agreed_negative', 0)}, "
            f"exclude={agreement_info.get('n_agreed_exclude', 0)}], "
            f"disagreements = {agreement_info['n_disagreements']}); "
            "TweetEval retains `tweeteval_gold`."
        )
    else:
        lines.append(
            "- **Annotation status**: Preliminary results (`tweeteval`: `tweeteval_gold`; "
            "`realworld` / Bluesky: `agent_preliminary`). Dual human annotation on Bluesky via `data/annotation_sheet.csv` "
            "is pending; Cohen's kappa will be computed automatically upon re-running `python run_all.py`."
        )
    lines.append("")

    # Section (a) Baseline
    lines.append("## (a) Baseline Performance (`original` condition)")
    lines.append("")
    lines.append("| Subset | Correct / n | Accuracy | 95% Wilson CI | Pred Negative | Pred Neutral | Pred Positive |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for lbl in ("overall", "tweeteval", "realworld"):
        b = baseline_summary[lbl]
        lines.append(
            f"| {lbl} | {b['k_correct']}/{b['n']} | {fmt_pct(b['accuracy'])} | "
            f"[{fmt_pct(b['ci_low'])}, {fmt_pct(b['ci_high'])}] | "
            f"{b['pred_negative']} | {b['pred_neutral']} | {b['pred_positive']} |"
        )
    lines.append("")
    n_wrong_orig = int(len(wide) - len(sens))
    lines.append(
        f"Sensitivity subset (`orig_correct == True`): **n = {len(sens)}** "
        f"(TweetEval n = {int((sens['dataset']=='tweeteval').sum())}, "
        f"Bluesky n = {int((sens['dataset']=='realworld').sum())}). "
        f"{n_wrong_orig} text(s) were misclassified in the `original` condition."
    )
    lines.append("")

    # Section (b) RQ1
    lines.append("## (b) RQ1: Prediction Change Rate & Continuous Sentiment Shift (`align_shift`)")
    lines.append("")
    lines.append("### Prediction Change Rate (`pred_emoji != pred_original`)")
    lines.append("")
    lines.append("| Subset | Condition | Changed / n | Rate | 95% Wilson CI |")
    lines.append("| :--- | :--- | :---: | :---: | :---: |")
    for r in rq1_rates:
        lines.append(
            f"| {r['subset']} | {r['condition']} | {r['k']}/{r['n']} | "
            f"{fmt_pct(r['rate'])} | [{fmt_pct(r['ci_low'])}, {fmt_pct(r['ci_high'])}] |"
        )
    lines.append("")
    lines.append("### Continuous `align_shift` vs 0 (Two-sided Wilcoxon Signed-Rank Test)")
    lines.append("")
    lines.append("| Subset | Condition | n (eff. n) | Pos / Neg | Median [95% Boot CI] | Mean | Wilcoxon W | p-value | Rank-biserial r |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for sub_name in ("overall", "tweeteval", "realworld", "sensitivity_orig_correct"):
        for cond in ("consistent", "conflicting"):
            s = rq1_shifts[f"{sub_name}_{cond}"]
            lines.append(
                f"| {sub_name} | {cond} | {s['n']} ({s['effective_n']}) | "
                f"{s['n_positive']}/{s['n_negative']} | "
                f"{s['median']:+.4f} [{s['median_ci_low']:+.4f}, {s['median_ci_high']:+.4f}] | "
                f"{s['mean']:+.4f} | {s['W']:.1f} | {fmt_p(s['p_value'])} | {s['rank_biserial_r']:+.4f} |"
            )
    lines.append("")

    # Section (c) RQ2
    lines.append("## (c) RQ2: Confidence & Gold-Class Probability Under `consistent` Emojis")
    lines.append("")
    lines.append("| Subset | Metric | n (eff. n) | Pos / Neg | Median Δ [95% Boot CI] | Mean Δ | Wilcoxon W | p-value | Rank-biserial r |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for sub_name in ("overall", "tweeteval", "realworld", "sensitivity_orig_correct"):
        for metric_key, disp in [("delta_p_gold", "Δp_gold"), ("delta_conf", "Δconfidence")]:
            s = rq2_tests[f"{sub_name}_{metric_key}"]
            lines.append(
                f"| {sub_name} | {disp} | {s['n']} ({s['effective_n']}) | "
                f"{s['n_positive']}/{s['n_negative']} | "
                f"{s['median']:+.4f} [{s['median_ci_low']:+.4f}, {s['median_ci_high']:+.4f}] | "
                f"{s['mean']:+.4f} | {s['W']:.1f} | {fmt_p(s['p_value'])} | {s['rank_biserial_r']:+.4f} |"
            )
    lines.append("")
    lines.append("### Ceiling Effect Diagnostics (`original` probabilities near 1.0)")
    lines.append("")
    lines.append("| Subset | n | `orig p_gold >= 0.90` | `orig p_gold >= 0.95` | `orig conf >= 0.90` | Median Δp_gold (`orig < 0.90`) | Median Δp_gold (`orig >= 0.90`) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for sub_name in ("overall", "tweeteval", "realworld", "sensitivity_orig_correct"):
        c = ceiling_summary[sub_name]
        lines.append(
            f"| {sub_name} | {c['n']} | "
            f"{c['orig_p_gold_ge_090_k']}/{c['n']} ({fmt_pct(c['orig_p_gold_ge_090_rate'])}) | "
            f"{c['orig_p_gold_ge_095_k']}/{c['n']} ({fmt_pct(c['orig_p_gold_ge_095_rate'])}) | "
            f"{c['orig_conf_ge_090_k']}/{c['n']} ({fmt_pct(c['orig_conf_ge_090_rate'])}) | "
            f"{c['median_delta_p_gold_below_090']:+.4f} | {c['median_delta_p_gold_ge_090']:+.4f} |"
        )
    lines.append("")

    # Section (d) RQ3
    lines.append("## (d) RQ3: Text vs. Emoji Under `conflicting` Condition")
    lines.append("")
    lines.append("| Subset | n | Text-following | Emoji-following | Neutral | Text / Non-neutral [95% Exact CI] | Exact Binomial p |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for sub_name in ("overall", "tweeteval", "realworld", "sensitivity_orig_correct"):
        q = rq3_summary[sub_name]
        lines.append(
            f"| {sub_name} | {q['n']} | "
            f"{q['text_following_k']}/{q['n']} ({fmt_pct(q['text_following_rate'])}) | "
            f"{q['emoji_following_k']}/{q['n']} ({fmt_pct(q['emoji_following_rate'])}) | "
            f"{q['neutral_k']}/{q['n']} ({fmt_pct(q['neutral_rate'])}) | "
            f"{q['text_following_k']}/{q['non_neutral_n']} ({fmt_pct(q['text_among_non_neutral'])}) "
            f"[{fmt_pct(q['binom_ci_low'])}, {fmt_pct(q['binom_ci_high'])}] | {fmt_p(q['binom_p_value'])} |"
        )
    lines.append("")
    lines.append("### Polarity Asymmetry Under Conflict (Descriptive Only; Small n)")
    lines.append("")
    lines.append("| Group | n | Text-following | Emoji-following | Neutral | Changed | Median `align_shift` [95% Boot CI] | Mean `align_shift` |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for gname in (
        "pos_text_plus_angry_all",
        "neg_text_plus_happy_all",
        "pos_text_plus_angry_tweeteval",
        "neg_text_plus_happy_tweeteval",
        "pos_text_plus_angry_realworld",
        "neg_text_plus_happy_realworld",
    ):
        a = asymmetry[gname]
        lines.append(
            f"| {gname} | {a['n']} | {a['text_following_k']} | {a['emoji_following_k']} | "
            f"{a['neutral_k']} | {a['changed_k']} | "
            f"{a['median_align_shift']:+.4f} [{a['median_ci_low']:+.4f}, {a['median_ci_high']:+.4f}] | "
            f"{a['mean_align_shift']:+.4f} |"
        )
    lines.append("")

    # Section (e) RQ4
    lines.append("## (e) RQ4: Dataset Comparison (TweetEval vs. Bluesky `realworld`)")
    lines.append("")
    lines.append("### Binary Rates (Two-sided Fisher's Exact Test)")
    lines.append("")
    lines.append(f"| Metric | TweetEval (n={n_te_total}) | Bluesky (n={n_rw_total}) | Diff (TE − RW) [95% Boot CI] | Odds Ratio | Fisher p-value |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for mname, r in rq4_binary.items():
        or_str = f"{r['odds_ratio']:.3f}" if isinstance(r["odds_ratio"], float) else str(r["odds_ratio"])
        lines.append(
            f"| {mname} | {r['k_tweeteval']}/{r['n_tweeteval']} ({fmt_pct(r['rate_tweeteval'])}) | "
            f"{r['k_realworld']}/{r['n_realworld']} ({fmt_pct(r['rate_realworld'])}) | "
            f"{r['diff_te_minus_rw']*100:+.1f} pp [{r['diff_ci_low']*100:+.1f}, {r['diff_ci_high']*100:+.1f}] | "
            f"{or_str} | {fmt_p(r['p_value'])} |"
        )
    lines.append("")
    lines.append("### Continuous Metrics (Two-sided Mann-Whitney U Test)")
    lines.append("")
    lines.append("| Metric | TweetEval Median | Bluesky Median | Median Diff (TE − RW) [95% Boot CI] | Mann-Whitney U | Rank-biserial r | p-value |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for mname, r in rq4_continuous.items():
        lines.append(
            f"| {mname} | {r['median_tweeteval']:+.4f} | {r['median_realworld']:+.4f} | "
            f"{r['median_diff_te_minus_rw']:+.4f} [{r['diff_ci_low']:+.4f}, {r['diff_ci_high']:+.4f}] | "
            f"{r['U_statistic']:.1f} | {r['rank_biserial_r']:+.4f} | {fmt_p(r['p_value'])} |"
        )
    lines.append("")

    config.STATS_TESTS_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"[Stage 4] Saved statistical test report -> {config.STATS_TESTS_PATH}")


if __name__ == "__main__":
    analyze()
