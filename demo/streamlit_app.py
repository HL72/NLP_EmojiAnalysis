"""Local & cloud Streamlit app for 'Do Emojis Change AI's Sentiment Predictions?'.

Uses the exact same pinned pretrained model and model-card preprocessing as the main study:
- cardiffnlp/twitter-roberta-base-sentiment-latest (revision 3216a57f2a0d9c45a2e6c20157c20c49fb4bf9c7)
- Displays Original, +😄, +😠 (and optional custom emoji) side-by-side with 3-class probabilities.
- Includes a Study Results & Figures tab and a Bluesky 資料標註 tab for members A/B/C/D (145 rows incl. 15 supplemental).

Run locally:
    streamlit run demo/streamlit_app.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import streamlit as st
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

torch.set_num_threads(1)

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config
from demo.annotate_page import render_annotation_page
from src.utils import preprocess_model_card

PRESET_EXAMPLES = {
    "Case 1 — TweetEval flip (pos → neg)": (
        "30 Min into the Westworld-Finale and I’m already like Holy Shit!",
        "😂",
    ),
    "Case 2 — TweetEval flip (neg → pos)": (
        "Ughhhhhh. The RNC is the decider here.",
        "😢",
    ),
    "Case 3 — Bluesky flip (neg → neutral)": (
        "“And honestly” is the phrase that makes me instantly click away from a YouTube video in 2026.",
        "🙄",
    ),
    "Case 4 — Bluesky large drop (no flip)": (
        "It’s a hell of a time to be a Godzilla fan, we are feasting right now",
        "🔥",
    ),
    "Case 5 — Control (text-dominant)": (
        "Appreciating Bob Dylan right now. I love my dad haha",
        "💔",
    ),
}

LABEL_COLORS = {
    "positive": "#2F855A",
    "neutral": "#718096",
    "negative": "#C53030",
}


@st.cache_resource(show_spinner="Loading cardiffnlp/twitter-roberta-base-sentiment-latest (CPU)...")
def load_model_bundle():
    """Load pinned tokenizer and model once per Streamlit server process."""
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
    id2label = {int(k): str(v).lower() for k, v in model.config.id2label.items()}
    label2id = {v: k for k, v in id2label.items()}
    return tokenizer, model, id2label, label2id


@st.cache_data(show_spinner=False, max_entries=256)
def predict_single(text: str) -> dict[str, float | str]:
    tokenizer, model, id2label, label2id = load_model_bundle()
    preprocessed = preprocess_model_card(text)
    with torch.no_grad():
        encoded = tokenizer(preprocessed, return_tensors="pt", truncation=True, max_length=512)
        logits = model(**encoded).logits[0]
        probs = torch.softmax(logits, dim=-1).cpu().numpy().astype(float)

    p_neg = float(probs[label2id["negative"]])
    p_neu = float(probs[label2id["neutral"]])
    p_pos = float(probs[label2id["positive"]])
    pred_label = id2label[int(np.argmax(probs))]
    return {
        "negative": p_neg,
        "neutral": p_neu,
        "positive": p_pos,
        "pred": pred_label,
        "confidence": max(p_neg, p_neu, p_pos),
        "S": p_pos - p_neg,
        "preprocessed": preprocessed,
    }


def render_condition_card(col, title: str, variant_text: str, res: dict[str, float | str], orig_s: float | None = None):
    pred = str(res["pred"])
    badge_color = LABEL_COLORS.get(pred, "#4A5568")
    delta_s_str = ""
    if orig_s is not None:
        delta_s = float(res["S"]) - orig_s
        delta_s_str = f" (ΔS = {delta_s:+.4f})"

    with col:
        st.markdown(f"#### {title}")
        st.caption(variant_text)
        st.markdown(
            f"<div style='display:inline-block;padding:4px 10px;border-radius:6px;"
            f"background:{badge_color};color:white;font-weight:600;margin-bottom:8px;'>"
            f"{pred.upper()} · {float(res['confidence']) * 100:.1f}%</div>",
            unsafe_allow_html=True,
        )
        st.metric(
            label="Sentiment Score S (p_pos − p_neg)",
            value=f"{float(res['S']):+.4f}",
            delta=f"{float(res['S']) - orig_s:+.4f}" if orig_s is not None else None,
        )
        for cls_name in ("positive", "neutral", "negative"):
            prob = float(res[cls_name])
            st.markdown(f"**{cls_name.capitalize()}**: `{prob:.4f}`")
            st.progress(min(max(prob, 0.0), 1.0))
        if delta_s_str:
            st.caption(f"Shift vs Original:{delta_s_str}")


def render_live_tester() -> None:
    st.subheader("Interactive Sentiment Shift Tester")
    st.write(
        "Enter any short English sentence (without a trailing emoji) to compare model predictions "
        f"side-by-side across **Original**, **+ {config.EMOJI_POSITIVE}**, **+ {config.EMOJI_NEGATIVE}**, "
        "and an optional **Custom Emoji**."
    )

    if "input_text" not in st.session_state:
        first_text, first_emoji = next(iter(PRESET_EXAMPLES.values()))
        st.session_state["input_text"] = first_text
        st.session_state["custom_emoji"] = first_emoji

    def apply_preset() -> None:
        choice = st.session_state.get("preset_choice", "(Custom input)")
        if choice in PRESET_EXAMPLES:
            p_text, p_emj = PRESET_EXAMPLES[choice]
            st.session_state["input_text"] = p_text
            st.session_state["custom_emoji"] = p_emj

    st.selectbox(
        "Load a study case-study example (optional):",
        options=["(Custom input)"] + list(PRESET_EXAMPLES.keys()),
        index=0,
        key="preset_choice",
        on_change=apply_preset,
    )

    col_text, col_emj = st.columns([4, 1])
    with col_text:
        base_text = st.text_area(
            "Input Text (English)",
            key="input_text",
            height=80,
            placeholder="Type or paste a short English sentence...",
        )
    with col_emj:
        custom_emoji = st.text_input(
            "Custom Emoji (optional)",
            key="custom_emoji",
            placeholder="e.g. 😂 or 💔",
        )

    cleaned = base_text.strip()
    if not cleaned:
        st.info("Enter an English sentence above to run sentiment inference.")
        return

    variants = [
        ("Original (No Emoji)", cleaned),
        (f"Plus {config.EMOJI_POSITIVE} (U+1F604)", f"{cleaned} {config.EMOJI_POSITIVE}"),
        (f"Plus {config.EMOJI_NEGATIVE} (U+1F620)", f"{cleaned} {config.EMOJI_NEGATIVE}"),
    ]
    custom_clean = custom_emoji.strip()
    if custom_clean:
        variants.append((f"Plus Custom ({custom_clean})", f"{cleaned} {custom_clean}"))

    results = [(title, vtext, predict_single(vtext)) for title, vtext in variants]
    orig_s = float(results[0][2]["S"])

    cols = st.columns(len(results))
    for idx, (col, (title, vtext, res)) in enumerate(zip(cols, results)):
        render_condition_card(col, title, vtext, res, orig_s=None if idx == 0 else orig_s)

    st.markdown("---")
    st.markdown("#### Detailed Probability Comparison Table")
    rows = []
    for idx, (title, vtext, res) in enumerate(results):
        rows.append(
            {
                "Condition": title,
                "Input Text": vtext,
                "Pred": res["pred"],
                "p_negative": round(float(res["negative"]), 4),
                "p_neutral": round(float(res["neutral"]), 4),
                "p_positive": round(float(res["positive"]), 4),
                "Confidence": round(float(res["confidence"]), 4),
                "S (p_pos - p_neg)": round(float(res["S"]), 4),
                "ΔS vs Original": 0.0 if idx == 0 else round(float(res["S"]) - orig_s, 4),
            }
        )
    st.table(pd.DataFrame(rows))


def render_experiment_explorer() -> None:
    if not config.PREDICTIONS_WIDE_PATH.exists():
        st.subheader("Study Results Explorer")
        st.warning("Results not found yet. Run `python run_all.py` first.")
        return

    wide = pd.read_csv(config.PREDICTIONS_WIDE_PATH, encoding="utf-8")
    st.subheader(f"Study Results Explorer ({len(wide)} Texts × 3 Conditions = {len(wide) * 3} Cases)")

    # Filter controls
    fcol1, fcol2, fcol3 = st.columns(3)
    with fcol1:
        ds_filter = st.multiselect(
            "Dataset",
            options=["tweeteval", "realworld"],
            default=["tweeteval", "realworld"],
        )
    with fcol2:
        gold_filter = st.multiselect(
            "Gold Polarity",
            options=["positive", "negative"],
            default=["positive", "negative"],
        )
    with fcol3:
        only_flipped = st.checkbox("Show only label-flipped cases", value=False)

    sub = wide[wide["dataset"].isin(ds_filter) & wide["gold"].isin(gold_filter)].copy()
    if only_flipped:
        sub = sub[sub["cons_changed"] | sub["conf_changed"]]

    st.caption(f"Showing {len(sub)} of {len(wide)} texts.")
    display_cols = [
        "text_id",
        "dataset",
        "source_platform",
        "gold",
        "orig_pred",
        "cons_pred",
        "conf_pred",
        "conf_behavior",
        "cons_align_shift",
        "conf_align_shift",
        "text",
    ]
    st.table(sub[display_cols].reset_index(drop=True))

    st.markdown("---")
    st.markdown("#### Generated Study Figures (F1–F4)")
    fig_specs = [
        ("F1. Prediction Change Rate", config.FIGURES_DIR / "F1_change_rate.png"),
        ("F2. Consistent Probability & Confidence Shifts", config.FIGURES_DIR / "F2_consistent_confidence.png"),
        ("F3. Conflicting Emoji Behavior", config.FIGURES_DIR / "F3_conflicting_behavior.png"),
        ("F4. Per-Text Sentiment Score Trajectory", config.FIGURES_DIR / "F4_sentiment_shift.png"),
    ]
    for i in range(0, len(fig_specs), 2):
        c1, c2 = st.columns(2)
        for col, (caption, path) in zip((c1, c2), fig_specs[i : i + 2]):
            if path.exists():
                col.image(str(path), caption=caption, width="stretch")


def main() -> None:
    st.set_page_config(
        page_title="Do Emojis Change AI's Sentiment Predictions?",
        layout="wide",
    )
    st.title("Do Emojis Change AI's Sentiment Predictions?")
    st.caption(
        f"Model: `{config.MODEL_NAME}` (revision `{config.MODEL_REVISION[:8]}`) · "
        "Model-card preprocessing (`@mention → @user`, `http* → http`); emojis preserved as-is. "
        "Softmax probabilities are uncalibrated model scores, not calibrated human confidence."
    )

    tab_live, tab_results, tab_annotate = st.tabs(
        ["Live Demo", "Study Results & Figures", "Bluesky 資料標註"]
    )
    with tab_live:
        render_live_tester()
    with tab_results:
        render_experiment_explorer()
    with tab_annotate:
        render_annotation_page()


if __name__ == "__main__":
    main()
