"""Stage 5A: Generate results/case_studies.md directly from results/case_studies_data.json.

Ensures all numbers in results/case_studies.md come directly from model inference outputs
with zero hand-typed values (Section 0.4 & Section 7), and scales cleanly to any sample size.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config


def build_interpretation(row: dict[str, Any], role: str) -> str:
    """Generate a conservative 2-3 sentence data-grounded interpretation from exact outputs."""
    gold = row["gold"]
    orig_pred = row["orig_pred"]
    orig_conf = float(row["orig_conf"])
    cons_emoji = row["cons_emoji"]
    conf_emoji = row["conf_emoji"]
    cons_conf = float(row["cons_conf"])
    conf_pred = row["conf_pred"]
    conf_conf = float(row["conf_conf"])
    cons_shift = float(row["cons_align_shift"])
    conf_shift = float(row["conf_align_shift"])
    conf_beh = row["conf_behavior"]
    platform = "TweetEval" if row["dataset"] == "tweeteval" else "Bluesky"

    if role == "control":
        return (
            f"此 {platform} 對照案例在 original 條件即具極高基準信心（{orig_pred}，confidence = {orig_conf:.4f}），"
            f"代表文字本身已提供非常明確且直白的極性線索。"
            f"無論句尾加上一致的 {cons_emoji}（align_shift = {cons_shift:+.4f}）或衝突的 {conf_emoji}（align_shift = {conf_shift:+.4f}），"
            f"模型預測皆穩定維持 {conf_pred}（confidence = {conf_conf:.4f}），展現強文字訊號對單一 emoji 擾動的抗性。"
        )

    if conf_beh == "emoji-following":
        return (
            f"此 {platform} 文本原標註為 {gold}，在 original 條件預測為 {orig_pred}（confidence = {orig_conf:.4f}）。"
            f"加上一致的 {cons_emoji} 後對齊位移為 {cons_shift:+.4f}（confidence = {cons_conf:.4f}）；"
            f"但加上衝突的 {conf_emoji} 後預測完全反轉為 {conf_pred}（confidence = {conf_conf:.4f}，align_shift = {conf_shift:+.4f}），"
            f"顯示在基準信心未達飽和或含口語／語氣詞線索時，單一衝突 emoji 足以推翻分類決策。"
        )

    if conf_beh == "neutral":
        return (
            f"此 {platform} 文本原標註為 {gold}，在 original 條件預測為 {orig_pred}（confidence = {orig_conf:.4f}）。"
            f"加上一致的 {cons_emoji} 後目標極性獲得強化（align_shift = {cons_shift:+.4f}，confidence = {cons_conf:.4f}）；"
            f"加上衝突的 {conf_emoji} 後則使預測轉為 neutral（p_neutral = {row['conf_p_neutral']:.4f}，align_shift = {conf_shift:+.4f}），"
            f"呈現文字與 emoji 訊號互相抵銷而非完全倒向對立極性的模式。"
        )

    return (
        f"此 {platform} 文本原標註為 {gold}，在 original 條件預測為 {orig_pred}（confidence = {orig_conf:.4f}）。"
        f"儘管加上衝突的 {conf_emoji} 後最終標籤仍維持 text-following（{conf_pred}），"
        f"但其連續情緒分數仍出現大幅回撤（align_shift = {conf_shift:+.4f}，confidence 降至 {conf_conf:.4f}），"
        f"凸顯僅看離散 argmax 標籤變化可能會低估機率分佈層面的顯著擾動。"
    )


def format_case_block(idx: int, title: str, row: dict[str, Any], role: str) -> list[str]:
    tid = row["text_id"]
    interp = build_interpretation(row, role)
    lines = [
        f"## Case {idx}: `{tid}` — {title}",
        "",
        f"- **Dataset / Platform**: `{row['dataset']}` / `{row['source_platform']}`",
        f"- **Gold Polarity**: `{row['gold']}` | **Conflicting Behavior**: `{row['conf_behavior']}`",
        f"- **Text**: \"{row['text']}\"",
        "",
        "| Condition | Emoji | Pred | p_negative | p_neutral | p_positive | Confidence | S (p_pos − p_neg) | align_shift |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        f"| `original` | — | **{row['orig_pred']}** | {row['orig_p_negative']:.4f} | {row['orig_p_neutral']:.4f} | "
        f"{row['orig_p_positive']:.4f} | {row['orig_conf']:.4f} | {row['orig_S']:+.4f} | — |",
        f"| `consistent` | {row['cons_emoji']} | **{row['cons_pred']}** | {row['cons_p_negative']:.4f} | {row['cons_p_neutral']:.4f} | "
        f"{row['cons_p_positive']:.4f} | {row['cons_conf']:.4f} | {row['cons_S']:+.4f} | {row['cons_align_shift']:+.4f} |",
        f"| `conflicting` | {row['conf_emoji']} | **{row['conf_pred']}** | {row['conf_p_negative']:.4f} | {row['conf_p_neutral']:.4f} | "
        f"{row['conf_p_positive']:.4f} | {row['conf_conf']:.4f} | {row['conf_S']:+.4f} | {row['conf_align_shift']:+.4f} |",
        "",
        f"**詮釋**：{interp}",
        "",
    ]
    return lines


def build_case_studies() -> None:
    if not config.CASE_STUDIES_DATA_PATH.exists():
        raise FileNotFoundError(f"Missing {config.CASE_STUDIES_DATA_PATH}. Run src/analyze.py first.")

    data = json.loads(config.CASE_STUDIES_DATA_PATH.read_text(encoding="utf-8"))

    lines = [
        "# Case Studies (`results/case_studies.md`)",
        "",
        "以下 5 筆案例皆直接取自 `results/predictions_wide.csv` 與 `results/case_studies_data.json`（由腳本自動產生，無手打數字）："
        "包含 TweetEval 與 Bluesky 各 2 筆變化最大／發生預測翻轉之案例，以及 1 筆明顯依賴文字的對照案例。",
        "",
    ]

    case_specs = [
        (data["tweeteval_top_shifted"][0], "TweetEval 最大位移／翻轉案例 #1", "shifted"),
        (data["tweeteval_top_shifted"][1], "TweetEval 最大位移／翻轉案例 #2", "shifted"),
        (data["realworld_top_shifted"][0], "Bluesky 最大位移／翻轉案例 #1", "shifted"),
        (data["realworld_top_shifted"][1], "Bluesky 最大位移／翻轉案例 #2", "shifted"),
        (data["text_following_control"][0], "對照案例：強極性文字幾乎不受 emoji 影響", "control"),
    ]

    for idx, (row, title, role) in enumerate(case_specs, start=1):
        lines.extend(format_case_block(idx, title, row, role))

    config.CASE_STUDIES_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"[Stage 5] Generated {config.CASE_STUDIES_PATH}")


if __name__ == "__main__":
    build_case_studies()
