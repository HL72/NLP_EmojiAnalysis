"""Stage 4B: Generate publication-quality figures F1-F4 in results/figures/.

Dynamic for any balanced sample size (N=40, N=200, etc.):
- All labels in English to avoid CJK font rendering issues.
- Sample sizes (n) dynamically shown on every chart.
- Error bars represent 95% confidence intervals (Wilson for proportions, bootstrap for medians).
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config
from src.analyze import bootstrap_ci_1sample, wilson_ci

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 300,
    }
)

COLORS = {
    "tweeteval": "#2B6CB0",
    "realworld": "#DD6B20",
    "overall": "#4A5568",
    "consistent": "#2F855A",
    "conflicting": "#C53030",
    "text_following": "#2B6CB0",
    "neutral": "#A0AEC0",
    "emoji_following": "#E53E3E",
}


def plot_f1_change_rate(wide: pd.DataFrame) -> None:
    """F1: Prediction change rate across conditions by dataset with 95% Wilson CI."""
    fig, ax = plt.subplots(figsize=(8.2, 4.9))

    te_df = wide[wide["dataset"] == "tweeteval"]
    rw_df = wide[wide["dataset"] == "realworld"]
    groups = [
        (f"TweetEval\n(n={len(te_df)})", te_df),
        (f"Bluesky\n(n={len(rw_df)})", rw_df),
        (f"Overall\n(n={len(wide)})", wide),
    ]
    x = np.arange(len(groups))
    width = 0.34
    max_y = 25.0

    for idx, (cond, col, color, label) in enumerate(
        [
            ("consistent", "cons_changed", COLORS["consistent"], "Consistent emoji"),
            ("conflicting", "conf_changed", COLORS["conflicting"], "Conflicting emoji"),
        ]
    ):
        rates, err_lo, err_hi, ks, ns = [], [], [], [], []
        for _, df_g in groups:
            k = int(df_g[col].sum())
            n = len(df_g)
            p, lo, hi = wilson_ci(k, n)
            rates.append(p * 100)
            err_lo.append((p - lo) * 100)
            err_hi.append((hi - p) * 100)
            ks.append(k)
            ns.append(n)
            max_y = max(max_y, hi * 100 + 8.0)

        offset = (-width / 2) if idx == 0 else (width / 2)
        bars = ax.bar(
            x + offset,
            rates,
            width,
            label=label,
            color=color,
            alpha=0.88,
            edgecolor="white",
            linewidth=0.8,
        )
        ax.errorbar(
            x + offset,
            rates,
            yerr=[err_lo, err_hi],
            fmt="none",
            ecolor="#1A202C",
            elinewidth=1.2,
            capsize=4,
            capthick=1.2,
        )
        for bar, r, ehi, k, n in zip(bars, rates, err_hi, ks, ns):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                r + ehi + 1.2,
                f"{r:.1f}%\n({k}/{n})",
                ha="center",
                va="bottom",
                fontsize=9,
                color="#1A202C",
            )

    ax.set_xticks(x)
    ax.set_xticklabels([g[0] for g in groups])
    ax.set_ylabel("Prediction Change Rate (%)")
    ax.set_ylim(0, min(105.0, max_y))
    ax.yaxis.grid(True, linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.set_title("F1. Prediction Change Rate by Condition and Dataset (95% Wilson CI)")
    ax.legend(frameon=False, loc="upper right")

    fig.tight_layout()
    out = config.FIGURES_DIR / "F1_change_rate.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"[Stage 4] Saved {out}")


def plot_f2_consistent_confidence(wide: pd.DataFrame) -> None:
    """F2: Consistent condition delta_p_gold and delta_confidence by dataset (95% bootstrap CI)."""
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.9), sharey=True)
    rng = np.random.default_rng(config.RANDOM_SEED)

    te_df = wide[wide["dataset"] == "tweeteval"].copy()
    rw_df = wide[wide["dataset"] == "realworld"].copy()
    datasets = [
        (f"TweetEval\n(n={len(te_df)})", te_df, COLORS["tweeteval"]),
        (f"Bluesky\n(n={len(rw_df)})", rw_df, COLORS["realworld"]),
    ]

    panels = [
        (axes[0], "cons_delta_p_gold", "Change in Gold-Class Probability (Δp_gold)"),
        (axes[1], "cons_delta_conf", "Change in Model Confidence (Δconfidence)"),
    ]

    for ax, col, title in panels:
        ax.axhline(0.0, color="#718096", linestyle="--", linewidth=1.0, zorder=1)
        for i, (lbl, df_g, color) in enumerate(datasets):
            vals = df_g[col].to_numpy()
            med, lo, hi = bootstrap_ci_1sample(vals, np.median, seed=config.RANDOM_SEED)
            jitter = rng.uniform(-0.14, 0.14, size=len(vals))
            ax.scatter(
                np.full(len(vals), i) + jitter,
                vals,
                color=color,
                alpha=0.45 if len(vals) > 30 else 0.55,
                s=28 if len(vals) > 30 else 38,
                edgecolor="white",
                linewidth=0.4,
                zorder=2,
            )
            ax.errorbar(
                i + 0.28,
                med,
                yerr=[[med - lo], [hi - med]],
                fmt="D",
                color="#1A202C",
                markersize=6.5,
                elinewidth=1.6,
                capsize=5,
                zorder=4,
            )
            ax.text(
                i + 0.28,
                hi + 0.02,
                f"Med: {med:+.3f}\n[{lo:+.3f}, {hi:+.3f}]",
                fontsize=8.2,
                va="bottom",
                ha="center",
                color="#1A202C",
                bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="none", alpha=0.85),
                zorder=5,
            )

        ax.set_xticks([0, 1])
        ax.set_xticklabels([d[0] for d in datasets])
        ax.set_xlim(-0.38, 1.72)
        ax.set_title(title, fontsize=11)
        ax.yaxis.grid(True, linestyle="--", alpha=0.35)
        ax.set_axisbelow(True)

    # Dynamic ceiling note
    te_pg = np.where(te_df["gold"] == "positive", te_df["orig_p_positive"], te_df["orig_p_negative"])
    rw_pg = np.where(rw_df["gold"] == "positive", rw_df["orig_p_positive"], rw_df["orig_p_negative"])
    te_c90 = int((te_pg >= 0.90).sum())
    rw_c90 = int((rw_pg >= 0.90).sum())

    axes[0].set_ylabel("Consistent − Original Probability Change")
    fig.suptitle(
        f"F2. Probability & Confidence Shifts Under Consistent Emojis (Median & 95% Bootstrap CI, N={len(wide)})",
        fontsize=12,
        fontweight="bold",
        y=1.02,
    )
    fig.text(
        0.5,
        -0.02,
        f"Ceiling check: {te_c90}/{len(te_df)} ({te_c90/len(te_df)*100:.1f}%) TweetEval and "
        f"{rw_c90}/{len(rw_df)} ({rw_c90/len(rw_df)*100:.1f}%) Bluesky texts already had original p_gold >= 0.90.",
        ha="center",
        fontsize=9,
        color="#4A5568",
        style="italic",
    )
    fig.tight_layout()
    out = config.FIGURES_DIR / "F2_consistent_confidence.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Stage 4] Saved {out}")


def plot_f3_conflicting_behavior(wide: pd.DataFrame) -> None:
    """F3: Stacked bar chart of conflicting condition outcomes by dataset and polarity direction."""
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.9), sharey=True, gridspec_kw={"width_ratios": [1.3, 1.0]})

    te_df = wide[wide["dataset"] == "tweeteval"]
    rw_df = wide[wide["dataset"] == "realworld"]
    pos_df = wide[wide["gold"] == "positive"]
    neg_df = wide[wide["gold"] == "negative"]

    left_groups = [
        (f"TweetEval\n(n={len(te_df)})", te_df),
        (f"Bluesky\n(n={len(rw_df)})", rw_df),
        (f"Overall\n(n={len(wide)})", wide),
    ]
    right_groups = [
        (f"Pos text + angry\n(n={len(pos_df)})", pos_df),
        (f"Neg text + happy\n(n={len(neg_df)})", neg_df),
    ]

    categories = [
        ("text-following", "Text-following", COLORS["text_following"]),
        ("neutral", "Neutral", COLORS["neutral"]),
        ("emoji-following", "Emoji-following", COLORS["emoji_following"]),
    ]

    for ax, grps, subtitle in [
        (axes[0], left_groups, "By Dataset"),
        (axes[1], right_groups, "By Polarity Direction (Exploratory)"),
    ]:
        x = np.arange(len(grps))
        bottoms = np.zeros(len(grps))
        for cat_key, cat_label, color in categories:
            heights = []
            counts = []
            for _, df_g in grps:
                k = int((df_g["conf_behavior"] == cat_key).sum())
                heights.append(k / len(df_g) * 100.0)
                counts.append(k)
            heights_arr = np.array(heights)
            ax.bar(
                x,
                heights_arr,
                bottom=bottoms,
                width=0.56,
                color=color,
                label=cat_label,
                edgecolor="white",
                linewidth=0.8,
            )
            for xi, btm, h, k in zip(x, bottoms, heights_arr, counts):
                if h >= 3.5:
                    txt_color = "white" if cat_key != "neutral" else "#1A202C"
                    fsize = 8.8 if h >= 6.0 else 7.6
                    ax.text(
                        xi - 0.04,
                        btm + h / 2.0,
                        f"{h:.0f}% ({k})",
                        ha="center",
                        va="center",
                        fontsize=fsize,
                        fontweight="bold",
                        color=txt_color,
                    )
            bottoms += heights_arr

        tf_rates, tf_lo, tf_hi = [], [], []
        for _, df_g in grps:
            k = int((df_g["conf_behavior"] == "text-following").sum())
            p, lo, hi = wilson_ci(k, len(df_g))
            tf_rates.append(p * 100)
            tf_lo.append((p - lo) * 100)
            tf_hi.append((hi - p) * 100)
        ax.errorbar(
            x + 0.24,
            tf_rates,
            yerr=[tf_lo, tf_hi],
            fmt="o",
            markersize=3.5,
            color="#1A202C",
            ecolor="#1A202C",
            elinewidth=1.2,
            capsize=3.5,
            zorder=5,
        )

        ax.set_xticks(x)
        ax.set_xticklabels([g[0] for g in grps])
        ax.set_ylim(0, 108)
        ax.set_title(subtitle, fontsize=11)
        ax.yaxis.grid(True, linestyle="--", alpha=0.35)
        ax.set_axisbelow(True)

    axes[0].set_ylabel("Share of Conflicting Cases (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.96), ncol=3, frameon=False)
    fig.suptitle(
        "F3. Model Predictions Under Conflicting Emojis (Error Bars: 95% Wilson CI on Text-Following Rate)",
        fontsize=11.5,
        fontweight="bold",
        y=1.03,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    out = config.FIGURES_DIR / "F3_conflicting_behavior.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Stage 4] Saved {out}")


def plot_f4_sentiment_shift(wide: pd.DataFrame) -> None:
    """F4: Paired slope plot of S = p_pos - p_neg across Consistent <- Original -> Conflicting."""
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.4), sharex=True, sharey=True)
    panels = [
        ("tweeteval", "positive", "TweetEval — Positive Texts", axes[0, 0]),
        ("realworld", "positive", "Bluesky — Positive Texts", axes[0, 1]),
        ("tweeteval", "negative", "TweetEval — Negative Texts", axes[1, 0]),
        ("realworld", "negative", "Bluesky — Negative Texts", axes[1, 1]),
    ]
    x_pos = [0, 1, 2]
    x_labels = ["Consistent\nEmoji", "Original\n(No Emoji)", "Conflicting\nEmoji"]

    for ds_name, gold, base_title, ax in panels:
        sub = wide[(wide["dataset"] == ds_name) & (wide["gold"] == gold)].copy()
        n_panel = len(sub)
        ax.axhline(0.0, color="#718096", linestyle="--", linewidth=1.0, zorder=1)

        # Pick at most 3 largest-shift flipped texts and spread y-positions to avoid label overlap
        flipped_sub = sub[sub["cons_changed"] | sub["conf_changed"]].copy()
        flipped_sub["abs_shift"] = np.maximum(
            flipped_sub["cons_align_shift"].abs(), flipped_sub["conf_align_shift"].abs()
        )
        top_ann = flipped_sub.sort_values("abs_shift", ascending=False).head(3).sort_values("conf_S")
        ann_y_map: dict[str, float] = {}
        min_gap = 0.12
        prev_y = -1.15
        for _, arow in top_ann.iterrows():
            target_y = max(float(arow["conf_S"]), prev_y + min_gap)
            ann_y_map[str(arow["text_id"])] = min(target_y, 1.02)
            prev_y = ann_y_map[str(arow["text_id"])]

        for _, row in sub.iterrows():
            ys = [row["cons_S"], row["orig_S"], row["conf_S"]]
            flipped = bool(row["cons_changed"] or row["conf_changed"])
            color = "#C53030" if flipped else "#4A5568"
            alpha = 0.85 if flipped else (0.22 if n_panel > 20 else 0.45)
            lw = 1.8 if flipped else (0.85 if n_panel > 20 else 1.1)
            ms = 3.8 if n_panel > 20 else 4.5
            z = 4 if flipped else 2
            ax.plot(x_pos, ys, marker="o", markersize=ms, color=color, alpha=alpha, linewidth=lw, zorder=z)
            if str(row["text_id"]) in ann_y_map:
                y_txt = ann_y_map[str(row["text_id"])]
                ax.annotate(
                    row["text_id"],
                    xy=(2, row["conf_S"]),
                    xytext=(2.06, y_txt),
                    fontsize=7.8,
                    fontweight="bold",
                    color="#C53030",
                    va="center",
                    arrowprops=dict(arrowstyle="-", color="#C53030", lw=0.6, alpha=0.65)
                    if abs(y_txt - float(row["conf_S"])) > 0.04
                    else None,
                )

        meds, lo_errs, hi_errs = [], [], []
        for col in ("cons_S", "orig_S", "conf_S"):
            m, lo, hi = bootstrap_ci_1sample(sub[col].to_numpy(), np.median, seed=config.RANDOM_SEED)
            meds.append(m)
            lo_errs.append(m - lo)
            hi_errs.append(hi - m)
        ax.errorbar(
            x_pos,
            meds,
            yerr=[lo_errs, hi_errs],
            color="#1A365D",
            marker="D",
            markersize=6,
            linewidth=2.3,
            capsize=4,
            zorder=5,
        )

        ax.set_title(f"{base_title} (n={n_panel})", fontsize=11)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(x_labels)
        ax.set_xlim(-0.25, 2.48)
        ax.set_ylim(-1.08, 1.08)
        ax.yaxis.grid(True, linestyle="--", alpha=0.3)
        ax.set_axisbelow(True)

    axes[0, 0].set_ylabel("Sentiment Score S = p_pos − p_neg")
    axes[1, 0].set_ylabel("Sentiment Score S = p_pos − p_neg")

    from matplotlib.lines import Line2D
    legend_handles = [
        Line2D([0], [0], color="#4A5568", alpha=0.6, lw=1.3, marker="o", label="Individual text (no label flip)"),
        Line2D([0], [0], color="#C53030", lw=1.8, marker="o", label="Individual text (label flipped)"),
        Line2D([0], [0], color="#1A365D", lw=2.3, marker="D", label="Group median with 95% bootstrap CI"),
    ]
    fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 0.96), ncol=3, frameon=False)
    n_each = len(wide) // 4
    fig.suptitle(
        f"F4. Per-Text Sentiment Score Trajectory Across Emoji Conditions (N={len(wide)}, {n_each} per Panel)",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out = config.FIGURES_DIR / "F4_sentiment_shift.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Stage 4] Saved {out}")


def main() -> None:
    if not config.PREDICTIONS_WIDE_PATH.exists():
        raise FileNotFoundError(f"Missing {config.PREDICTIONS_WIDE_PATH}. Run Stage 3 first.")

    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    wide = pd.read_csv(config.PREDICTIONS_WIDE_PATH, encoding="utf-8")

    plot_f1_change_rate(wide)
    plot_f2_consistent_confidence(wide)
    plot_f3_conflicting_behavior(wide)
    plot_f4_sentiment_shift(wide)


if __name__ == "__main__":
    main()
