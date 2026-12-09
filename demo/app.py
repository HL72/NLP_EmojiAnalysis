"""Local Gradio live demo for 'Do Emojis Change AI's Sentiment Predictions?'.

Uses the exact same pinned pretrained model and model-card preprocessing as the main study:
- cardiffnlp/twitter-roberta-base-sentiment-latest (revision 3216a57f2a0d9c45a2e6c20157c20c49fb4bf9c7)
- Displays original, +😄, +😠 (and optional custom emoji) side-by-side with 3-class probabilities.

Run locally:
    python demo/app.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import gradio as gr

torch.set_num_threads(1)

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config
from src.utils import preprocess_model_card

_TOKENIZER = None
_MODEL = None
_ID2LABEL = None
_LABEL2ID = None


def get_model():
    global _TOKENIZER, _MODEL, _ID2LABEL, _LABEL2ID
    if _MODEL is None:
        try:
            _TOKENIZER = AutoTokenizer.from_pretrained(
                config.MODEL_NAME,
                revision=config.MODEL_REVISION,
                local_files_only=True,
            )
            _MODEL = AutoModelForSequenceClassification.from_pretrained(
                config.MODEL_NAME,
                revision=config.MODEL_REVISION,
                local_files_only=True,
            )
        except OSError:
            _TOKENIZER = AutoTokenizer.from_pretrained(
                config.MODEL_NAME,
                revision=config.MODEL_REVISION,
            )
            _MODEL = AutoModelForSequenceClassification.from_pretrained(
                config.MODEL_NAME,
                revision=config.MODEL_REVISION,
            )
        _MODEL.to("cpu")
        _MODEL.eval()
        _ID2LABEL = {int(k): str(v).lower() for k, v in _MODEL.config.id2label.items()}
        _LABEL2ID = {v: k for k, v in _ID2LABEL.items()}
    return _TOKENIZER, _MODEL, _ID2LABEL, _LABEL2ID


def predict_single(text: str) -> dict[str, float | str]:
    tokenizer, model, id2label, label2id = get_model()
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
    }


def analyze_text(base_text: str, custom_emoji: str):
    cleaned = base_text.strip()
    if not cleaned:
        empty = {"negative": 0.0, "neutral": 0.0, "positive": 0.0}
        empty_df = pd.DataFrame(
            columns=["Condition", "Input Text", "Pred", "p_negative", "p_neutral", "p_positive", "S (p_pos - p_neg)"]
        )
        return empty, empty, empty, empty, empty_df

    variants = [
        ("Original (no emoji)", cleaned),
        (f"Plus {config.EMOJI_POSITIVE} (U+1F604)", f"{cleaned} {config.EMOJI_POSITIVE}"),
        (f"Plus {config.EMOJI_NEGATIVE} (U+1F620)", f"{cleaned} {config.EMOJI_NEGATIVE}"),
    ]
    custom_clean = custom_emoji.strip()
    if custom_clean:
        variants.append((f"Plus Custom ({custom_clean})", f"{cleaned} {custom_clean}"))

    results = []
    table_rows = []
    for cond_name, variant_text in variants:
        res = predict_single(variant_text)
        label_dict = {
            "positive": round(res["positive"], 4),
            "neutral": round(res["neutral"], 4),
            "negative": round(res["negative"], 4),
        }
        results.append(label_dict)
        table_rows.append(
            {
                "Condition": cond_name,
                "Input Text": variant_text,
                "Pred": res["pred"],
                "p_negative": round(res["negative"], 4),
                "p_neutral": round(res["neutral"], 4),
                "p_positive": round(res["positive"], 4),
                "S (p_pos - p_neg)": round(res["S"], 4),
            }
        )

    custom_label = results[3] if len(results) == 4 else {"positive": 0.0, "neutral": 0.0, "negative": 0.0}
    return results[0], results[1], results[2], custom_label, pd.DataFrame(table_rows)


def build_demo() -> gr.Blocks:
    examples = [
        ["30 Min into the Westworld-Finale and I’m already like Holy Shit!", "😂"],
        ["Ughhhhhh. The RNC is the decider here.", "😢"],
        ["“And honestly” is the phrase that makes me instantly click away from a YouTube video in 2026.", "🙄"],
        ["It’s a hell of a time to be a Godzilla fan, we are feasting right now", "🔥"],
        ["Appreciating Bob Dylan right now. I love my dad haha", "💔"],
    ]

    with gr.Blocks(title="Do Emojis Change AI's Sentiment Predictions?") as demo:
        gr.Markdown(
            "# Do Emojis Change AI's Sentiment Predictions?\n"
            f"Interactive comparison using `{config.MODEL_NAME}` (revision `{config.MODEL_REVISION[:8]}`). "
            "Enter any English text to compare its 3-class sentiment probabilities across **Original**, "
            f"**+ {config.EMOJI_POSITIVE}**, **+ {config.EMOJI_NEGATIVE}**, and an optional **custom emoji**."
        )

        with gr.Row():
            text_input = gr.Textbox(
                label="Input Text (English, without trailing emoji)",
                placeholder="Type or paste a short English sentence...",
                lines=2,
                scale=4,
            )
            custom_input = gr.Textbox(
                label="Optional Custom Emoji",
                placeholder="e.g. 😂 or 💔",
                value="",
                scale=1,
            )

        run_btn = gr.Button("Analyze Sentiment", variant="primary")

        with gr.Row():
            out_orig = gr.Label(label="Original (No Emoji)", num_top_classes=3)
            out_pos = gr.Label(label=f"+ {config.EMOJI_POSITIVE} (Positive Emoji)", num_top_classes=3)
            out_neg = gr.Label(label=f"+ {config.EMOJI_NEGATIVE} (Negative Emoji)", num_top_classes=3)
            out_custom = gr.Label(label="+ Custom Emoji", num_top_classes=3)

        out_table = gr.Dataframe(
            label="Detailed Probability Comparison",
            interactive=False,
        )

        gr.Examples(
            examples=examples,
            inputs=[text_input, custom_input],
            outputs=[out_orig, out_pos, out_neg, out_custom, out_table],
            fn=analyze_text,
            cache_examples=False,
        )

        run_btn.click(
            fn=analyze_text,
            inputs=[text_input, custom_input],
            outputs=[out_orig, out_pos, out_neg, out_custom, out_table],
        )

    return demo


if __name__ == "__main__":
    app = build_demo()
    app.launch(server_name="127.0.0.1", server_port=7860, share=False)
