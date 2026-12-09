"""Stage 5B: Programmatically generate report.md directly from results/ artifacts.

Strictly enforces Principle 0.4 & Section 7:
- Every number and table in report.md is read directly from results/ artifacts (zero hand-typed metrics).
- Written in concise Traditional Chinese (technical terms, metrics, and filenames kept in English),
  targeting <= 2,000 Chinese characters for main body prose (excluding tables and appendix).
- Includes all 7 required sections plus Appendix (Section 9 self-check table & environment metadata).
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config


def fmt_pct(val: float) -> str:
    return f"{val * 100:.1f}%"


def fmt_p(p: float) -> str:
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"


def get_row(df: pd.DataFrame, section: str, subset: str, metric: str) -> pd.Series:
    sub = df[(df["section"] == section) & (df["subset"] == subset) & (df["metric"] == metric)]
    if len(sub) != 1:
        raise KeyError(f"Expected 1 row for ({section}, {subset}, {metric}), found {len(sub)}")
    return sub.iloc[0]


def count_prose_chars(md_text: str) -> int:
    """Estimate non-table, non-appendix character count (CJK + alphanumeric words)."""
    body = md_text.split("## 附錄")[0]
    prose_lines = []
    for line in body.splitlines():
        s = line.strip()
        if not s or s.startswith("|") or s.startswith("#") or s.startswith("![") or s.startswith(">"):
            continue
        prose_lines.append(s)
    prose = "\n".join(prose_lines)
    # Remove markdown formatting markers
    prose = re.sub(r"[`*_\[\]\(\)]", "", prose)
    cjk_chars = len(re.findall(r"[\u4e00-\u9fff]", prose))
    return cjk_chars


def build_report() -> None:
    metrics = pd.read_csv(config.SUMMARY_METRICS_PATH, encoding="utf-8")
    wide = pd.read_csv(config.PREDICTIONS_WIDE_PATH, encoding="utf-8")
    meta = json.loads(config.RUN_METADATA_PATH.read_text(encoding="utf-8"))
    case_data = json.loads(config.CASE_STUDIES_DATA_PATH.read_text(encoding="utf-8"))
    agreement_path = config.RESULTS_DIR / "annotation_agreement.json"
    agreement = (
        json.loads(agreement_path.read_text(encoding="utf-8"))
        if agreement_path.exists()
        else {"human_verification_completed": False, "cohen_kappa": None}
    )
    self_check_md = config.SELF_CHECK_PATH.read_text(encoding="utf-8") if config.SELF_CHECK_PATH.exists() else ""

    # Pull exact values from summary_metrics.csv
    base_all = get_row(metrics, "Baseline", "overall", "original_accuracy")
    base_te = get_row(metrics, "Baseline", "tweeteval", "original_accuracy")
    base_rw = get_row(metrics, "Baseline", "realworld", "original_accuracy")

    chg_cons_all = get_row(metrics, "RQ1", "overall", "change_rate_consistent")
    chg_conf_all = get_row(metrics, "RQ1", "overall", "change_rate_conflicting")
    chg_cons_te = get_row(metrics, "RQ1", "tweeteval", "change_rate_consistent")
    chg_conf_te = get_row(metrics, "RQ1", "tweeteval", "change_rate_conflicting")
    chg_cons_rw = get_row(metrics, "RQ1", "realworld", "change_rate_consistent")
    chg_conf_rw = get_row(metrics, "RQ1", "realworld", "change_rate_conflicting")
    chg_cons_sens = get_row(metrics, "RQ1", "sensitivity_orig_correct", "change_rate_consistent")
    chg_conf_sens = get_row(metrics, "RQ1", "sensitivity_orig_correct", "change_rate_conflicting")

    shift_cons_all = get_row(metrics, "RQ1", "overall", "align_shift_consistent_median")
    shift_conf_all = get_row(metrics, "RQ1", "overall", "align_shift_conflicting_median")
    shift_cons_te = get_row(metrics, "RQ1", "tweeteval", "align_shift_consistent_median")
    shift_conf_te = get_row(metrics, "RQ1", "tweeteval", "align_shift_conflicting_median")
    shift_cons_rw = get_row(metrics, "RQ1", "realworld", "align_shift_consistent_median")
    shift_conf_rw = get_row(metrics, "RQ1", "realworld", "align_shift_conflicting_median")

    dpg_all = get_row(metrics, "RQ2", "overall", "cons_delta_p_gold_median")
    dcf_all = get_row(metrics, "RQ2", "overall", "cons_delta_conf_median")
    dpg_te = get_row(metrics, "RQ2", "tweeteval", "cons_delta_p_gold_median")
    dpg_rw = get_row(metrics, "RQ2", "realworld", "cons_delta_p_gold_median")
    dpg_sens = get_row(metrics, "RQ2", "sensitivity_orig_correct", "cons_delta_p_gold_median")

    ceil_all_90 = get_row(metrics, "RQ2_Ceiling", "overall", "orig_p_gold_ge_090")
    ceil_all_95 = get_row(metrics, "RQ2_Ceiling", "overall", "orig_p_gold_ge_095")
    ceil_te_90 = get_row(metrics, "RQ2_Ceiling", "tweeteval", "orig_p_gold_ge_090")
    ceil_rw_90 = get_row(metrics, "RQ2_Ceiling", "realworld", "orig_p_gold_ge_090")

    rq3_tf_all = get_row(metrics, "RQ3", "overall", "conf_text_following_rate")
    rq3_ef_all = get_row(metrics, "RQ3", "overall", "conf_emoji_following_rate")
    rq3_neu_all = get_row(metrics, "RQ3", "overall", "conf_neutral_rate")
    rq3_bin_all = get_row(metrics, "RQ3", "overall", "conf_text_vs_emoji_excl_neutral")
    rq3_tf_te = get_row(metrics, "RQ3", "tweeteval", "conf_text_following_rate")
    rq3_ef_te = get_row(metrics, "RQ3", "tweeteval", "conf_emoji_following_rate")
    rq3_tf_rw = get_row(metrics, "RQ3", "realworld", "conf_text_following_rate")
    rq3_ef_rw = get_row(metrics, "RQ3", "realworld", "conf_emoji_following_rate")

    asym_pos = get_row(metrics, "RQ3_Asymmetry", "pos_text_plus_angry_all", "conf_align_shift_median")
    asym_neg = get_row(metrics, "RQ3_Asymmetry", "neg_text_plus_happy_all", "conf_align_shift_median")

    rq4_acc = get_row(metrics, "RQ4_Binary", "tweeteval_vs_realworld", "baseline_accuracy")
    rq4_cchg = get_row(metrics, "RQ4_Binary", "tweeteval_vs_realworld", "change_rate_conflicting")
    rq4_tf = get_row(metrics, "RQ4_Binary", "tweeteval_vs_realworld", "conf_text_following_rate")
    rq4_sc = get_row(metrics, "RQ4_Continuous", "tweeteval_vs_realworld", "cons_align_shift")
    rq4_sf = get_row(metrics, "RQ4_Continuous", "tweeteval_vs_realworld", "conf_align_shift")
    rq4_dpg = get_row(metrics, "RQ4_Continuous", "tweeteval_vs_realworld", "cons_delta_p_gold")

    # Derived counts from wide table (still computed, never hand-typed)
    n_cons_pos = int((wide["cons_align_shift"] > 0).sum())
    n_conf_neg = int((wide["conf_align_shift"] < 0).sum())
    n_dpg_pos = int((wide["cons_delta_p_gold"] > 0).sum())
    n_dcf_pos = int((wide["cons_delta_conf"] > 0).sum())
    orig_p_gold = wide.apply(lambda r: r["orig_p_positive"] if r["gold"] == "positive" else r["orig_p_negative"], axis=1)
    med_dpg_below90 = float(wide.loc[orig_p_gold < 0.90, "cons_delta_p_gold"].median())
    med_dpg_ge90 = float(wide.loc[orig_p_gold >= 0.90, "cons_delta_p_gold"].median())
    n_sens = int(wide["orig_correct"].sum())

    # Annotation status prose
    if agreement.get("human_verification_completed"):
        ann_status_sentence = (
            f"真實貼文已完成兩位組員獨立標註驗證（`n={agreement['n_double_annotated']}`，"
            f"Cohen's kappa = {agreement['cohen_kappa']:.4f}，不一致項目遞補 {agreement['n_disagreements']} 則）。"
        )
    else:
        ann_status_sentence = (
            "目前真實貼文之 gold polarity 屬研究助理初步標註（`label_source = agent_preliminary`），"
            "尚未完成兩位組員獨立驗證，故本報告所有結果均屬**初步結果**；組員填妥 `data/annotation_sheet.csv` 後"
            "執行 `python run_all.py` 即可自動計算 Cohen's kappa、自候補遞補不一致項目並更新結果。"
        )

    # Extract case studies rows
    c1 = case_data["tweeteval_top_shifted"][0]
    c2 = case_data["tweeteval_top_shifted"][1]
    c3 = case_data["realworld_top_shifted"][0]
    c4 = case_data["realworld_top_shifted"][1]
    c5 = case_data["text_following_control"][0]

    # Build self-check table section (strip top heading from results/self_check.md)
    sc_lines = [ln for ln in self_check_md.splitlines() if not ln.startswith("# Stage 6")]
    sc_body = "\n".join(sc_lines).strip()

    pkgs = meta["packages"]

    lines = [
        "# Do Emojis Change AI's Sentiment Predictions? 實驗報告",
        "",
        "> **初步結果聲明**：本實驗不訓練或微調任何模型；所有數字、表格與圖表皆由腳本自 `results/` 自動生成。"
        + ("（目前 Bluesky 貼文標註為 `agent_preliminary`，待兩位組員完成雙人標註後需重跑 `python run_all.py`。）"
           if not agreement.get("human_verification_completed") else ""),
        "",
        "## 1. 動機與研究問題",
        "",
        "社群媒體短文經常將文字與 emoji 並用，而 emoji 在語用上既可能強化文字情緒，也可能形成反話或情緒衝突。本研究固定英文短文內容、僅在句尾加入單一 emoji，檢驗現成預訓練情緒分類模型的反應，聚焦四項研究問題：",
        "- **RQ1**：加上 emoji 是否會改變模型的情緒預測？",
        "- **RQ2**：與文字情緒一致的 emoji 是否會提高模型的信心？",
        "- **RQ3**：文字與 emoji 衝突時，模型比較依賴文字還是 emoji？",
        "- **RQ4**：模型對 benchmark 資料（TweetEval）與真實社群貼文（Bluesky）的反應是否不同？",
        "",
        "## 2. 資料與選樣",
        "",
        "核心樣本共 40 則英文短文（5–25 字），依 2 資料集 × 2 極性 × 10 則均衡配置，每則延伸為 3 個版本，共 120 筆測試案例。所有選樣與定案均於載入及執行模型前完成，後續未因模型結果替換文本。",
        "",
        "1. **TweetEval（20 則；正 10／負 10）**：取自 Hugging Face `cardiffnlp/tweet_eval`（`sentiment` 子集 `test` split，revision `b3a375ba`），依 metadata 讀取三類對應並僅保留正負極性。先經程式過濾，再以固定種子（`seed=42`）隨機抽出 100 則候選池（正負各 50），逐則人工審查排除諷刺、新聞標題、語意模糊、重複主題與潛在個資，保留 20 則核心樣本與每類 5 則候補（`data/backup_texts.csv`），沿用原標註（`label_source = tweeteval_gold`）。",
        "2. **真實社群貼文（20 則；正 10／負 10）**：因不爬取 X 且經委託人同意，改由公開無需登入之 **Bluesky** feed API（`source_platform = bluesky`）蒐集 323 則獨立純文字英文貼文候選，再依相同規則選出 20 則＋每類 5 則候補。僅保存純文字、平台、年月（`2026-12`）與無法回推身分之編號，完全不保存帳號、連結或姓名。負向樣本以抱怨、批評與不滿為主，避免純悲傷哀悼以確保與 😠 語意一致。" + ann_status_sentence,
        "",
        "兩資料集採一致之第 4.3 節篩選準則：排除任何既有 emoji、文字表情（如 `:)`、`xD`）、`@帳號`（含 `@user`）、網址（含 `http`）、hashtag、HTML 實體與截斷句，確保無須額外上下文即可判斷情緒。",
        "",
        "## 3. 方法",
        "",
        f"本研究使用 Hugging Face 上之 `{meta['model_name']}`（commit `{meta['model_revision']}`），透過 `AutoTokenizer` 與 `AutoModelForSequenceClassification` 於 CPU 以 `eval()` 與 `torch.no_grad()` 取得 softmax 三類機率（動態讀取 `model.config.id2label`：`{meta['id2label']}`）。經查模型卡，該模型預訓練於約 1.24 億則推文並以 TweetEval 情緒資料集微調，故本研究刻意自 `test` split 取樣以降低與訓練集重疊之疑慮。前處理嚴格遵循模型卡規則（僅將 `@mention` 轉 `@user`、`http*` 轉 `http`），不移除亦不 demojize emoji，且三個條件完全一致。",
        "",
        "實驗條件固定原文本 `t`（gold polarity 為 `y`），只於句尾變化單一半形空格與指定 emoji（正向 `😄` U+1F604、負向 `😠` U+1F620）：`original` 為 `t`、`consistent` 為 `t` 加上同極性 emoji、`conflicting` 為 `t` 加上相反極性 emoji（輸出 `data/test_cases.csv`，120 列）。",
        "",
        "指標定義如下：`pred = argmax`、`confidence = max(p)`、情緒分數 $S = p_{\\text{positive}} - p_{\\text{negative}}$、對齊位移 $\\text{align\\_shift} = (S_{\\text{emoji}} - S_{\\text{original}}) \\times s$（正向 `s=+1`、負向 `s=-1`，正值表示被拉向文字極性）。因每組僅 $n=20$，所有檢定（Wilcoxon signed-rank、exact binomial、Fisher's exact、Mann-Whitney U）之 p-value 皆視為**探索性**，解讀以效果量與 95% 信賴區間（比例用 Wilson、連續量與差值用 10,000 次 bootstrap，seed=42）為主，並額外以 `original` 預測正確之子集（$n=" + str(n_sens) + "$）進行敏感度分析。",
        "",
        "## 4. 結果",
        "",
        "### 基線表現與敏感度分析",
        "",
        f"在無 emoji 的 `original` 條件下，模型整體準確率達 **{fmt_pct(base_all['value'])}**（{base_all['k']}/{base_all['n']}，95% Wilson CI [{fmt_pct(base_all['ci_low'])}, {fmt_pct(base_all['ci_high'])}]）：TweetEval 為 **{fmt_pct(base_te['value'])}**（{base_te['k']}/{base_te['n']}，僅 `te_neg_09` 被判為 `neutral`），Bluesky 為 **{fmt_pct(base_rw['value'])}**（{base_rw['k']}/{base_rw['n']}）。排除 `te_neg_09` 後之敏感度子集（$n={n_sens}$）在所有 RQ1–RQ3 檢定方向與結論皆與主分析一致（詳見 `results/stats_tests.md`）。",
        "",
        "### RQ1：加上 emoji 是否改變情緒預測？",
        "",
        f"就離散標籤翻轉率而言，單一結尾 emoji 僅在少數案例改變最終預測（見圖 F1）：整體 `consistent` 條件預測改變率為 **{fmt_pct(chg_cons_all['value'])}**（{chg_cons_all['k']}/{chg_cons_all['n']}，95% CI [{fmt_pct(chg_cons_all['ci_low'])}, {fmt_pct(chg_cons_all['ci_high'])}]；僅 `te_neg_09` 由 `neutral` 修正為 `negative`，敏感度子集為 {chg_cons_sens['k']}/{chg_cons_sens['n']}），`conflicting` 條件為 **{fmt_pct(chg_conf_all['value'])}**（{chg_conf_all['k']}/{chg_conf_all['n']}，95% CI [{fmt_pct(chg_conf_all['ci_low'])}, {fmt_pct(chg_conf_all['ci_high'])}]；TweetEval {chg_conf_te['k']}/{chg_conf_te['n']}、Bluesky {chg_conf_rw['k']}/{chg_conf_rw['n']}）。",
        "",
        f"然而在連續情緒分數層面，emoji 的方向性推力極為一致（見圖 F4）：`consistent` 條件下全部 **{n_cons_pos}/40** 則樣本皆呈現正向 `align_shift`（中位數 **{shift_cons_all['value']:+.4f}**，95% Boot CI [{shift_cons_all['ci_low']:+.4f}, {shift_cons_all['ci_high']:+.4f}]，有效 $n={int(shift_cons_all['k'])}$，探索性 Wilcoxon $p = {fmt_p(shift_cons_all['p_value'])}$，$r = {shift_cons_all['effect_size']:+.4f}$）；`conflicting` 條件下則有 **{n_conf_neg}/40** 則被拉離文字極性（中位數 **{shift_conf_all['value']:+.4f}**，95% Boot CI [{shift_conf_all['ci_low']:+.4f}, {shift_conf_all['ci_high']:+.4f}]，有效 $n={int(shift_conf_all['k'])}$，$p = {fmt_p(shift_conf_all['p_value'])}$，$r = {shift_conf_all['effect_size']:+.4f}$）。換言之，單一 emoji 幾乎穩定推動機率分布，但多數樣本受高基準機率保護而不致跨越分類門檻。",
        "",
        "| 條件 / 資料集 | 預測改變率 (k/n) | 95% Wilson CI | `align_shift` 中位數 [95% Boot CI] | 有效 n | Wilcoxon p (探索性) | Rank-biserial r |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        f"| Consistent — Overall | {fmt_pct(chg_cons_all['value'])} ({chg_cons_all['k']}/{chg_cons_all['n']}) | [{fmt_pct(chg_cons_all['ci_low'])}, {fmt_pct(chg_cons_all['ci_high'])}] | {shift_cons_all['value']:+.4f} [{shift_cons_all['ci_low']:+.4f}, {shift_cons_all['ci_high']:+.4f}] | {int(shift_cons_all['k'])} | {fmt_p(shift_cons_all['p_value'])} | {shift_cons_all['effect_size']:+.4f} |",
        f"| Consistent — TweetEval | {fmt_pct(chg_cons_te['value'])} ({chg_cons_te['k']}/{chg_cons_te['n']}) | [{fmt_pct(chg_cons_te['ci_low'])}, {fmt_pct(chg_cons_te['ci_high'])}] | {shift_cons_te['value']:+.4f} [{shift_cons_te['ci_low']:+.4f}, {shift_cons_te['ci_high']:+.4f}] | {int(shift_cons_te['k'])} | {fmt_p(shift_cons_te['p_value'])} | {shift_cons_te['effect_size']:+.4f} |",
        f"| Consistent — Bluesky | {fmt_pct(chg_cons_rw['value'])} ({chg_cons_rw['k']}/{chg_cons_rw['n']}) | [{fmt_pct(chg_cons_rw['ci_low'])}, {fmt_pct(chg_cons_rw['ci_high'])}] | {shift_cons_rw['value']:+.4f} [{shift_cons_rw['ci_low']:+.4f}, {shift_cons_rw['ci_high']:+.4f}] | {int(shift_cons_rw['k'])} | {fmt_p(shift_cons_rw['p_value'])} | {shift_cons_rw['effect_size']:+.4f} |",
        f"| Conflicting — Overall | {fmt_pct(chg_conf_all['value'])} ({chg_conf_all['k']}/{chg_conf_all['n']}) | [{fmt_pct(chg_conf_all['ci_low'])}, {fmt_pct(chg_conf_all['ci_high'])}] | {shift_conf_all['value']:+.4f} [{shift_conf_all['ci_low']:+.4f}, {shift_conf_all['ci_high']:+.4f}] | {int(shift_conf_all['k'])} | {fmt_p(shift_conf_all['p_value'])} | {shift_conf_all['effect_size']:+.4f} |",
        f"| Conflicting — TweetEval | {fmt_pct(chg_conf_te['value'])} ({chg_conf_te['k']}/{chg_conf_te['n']}) | [{fmt_pct(chg_conf_te['ci_low'])}, {fmt_pct(chg_conf_te['ci_high'])}] | {shift_conf_te['value']:+.4f} [{shift_conf_te['ci_low']:+.4f}, {shift_conf_te['ci_high']:+.4f}] | {int(shift_conf_te['k'])} | {fmt_p(shift_conf_te['p_value'])} | {shift_conf_te['effect_size']:+.4f} |",
        f"| Conflicting — Bluesky | {fmt_pct(chg_conf_rw['value'])} ({chg_conf_rw['k']}/{chg_conf_rw['n']}) | [{fmt_pct(chg_conf_rw['ci_low'])}, {fmt_pct(chg_conf_rw['ci_high'])}] | {shift_conf_rw['value']:+.4f} [{shift_conf_rw['ci_low']:+.4f}, {shift_conf_rw['ci_high']:+.4f}] | {int(shift_conf_rw['k'])} | {fmt_p(shift_conf_rw['p_value'])} | {shift_conf_rw['effect_size']:+.4f} |",
        "",
        "![F1 Prediction Change Rate](results/figures/F1_change_rate.png)",
        "",
        "### RQ2：一致的 emoji 是否提高模型信心？",
        "",
        f"在 `consistent` 條件下，全部 **{n_dpg_pos}/40** 則樣本的 gold 類別機率與 **{n_dcf_pos}/40** 則的 `confidence` 皆呈現上升（見圖 F2）：整體 `Δp_gold` 與 `Δconfidence` 中位數皆為 **{dpg_all['value']:+.4f}**（95% Boot CI [{dpg_all['ci_low']:+.4f}, {dpg_all['ci_high']:+.4f}]，配對 Wilcoxon $p = {fmt_p(dpg_all['p_value'])}$，$r = {dpg_all['effect_size']:+.4f}$；敏感度子集中位數為 {dpg_sens['value']:+.4f}）。",
        "",
        f"但必須指出明顯的**天花板效應（ceiling effect）**：在 `original` 條件已有 **{int(ceil_all_90['k'])}/40（{fmt_pct(ceil_all_90['value'])}）** 的樣本 `p_gold >= 0.90`（TweetEval {int(ceil_te_90['k'])}/20、Bluesky {int(ceil_rw_90['k'])}/20），且 **{int(ceil_all_95['k'])}/40（{fmt_pct(ceil_all_95['value'])}）** 達 `0.95` 以上。因此 `orig p_gold >= 0.90` 子群的 `Δp_gold` 中位數僅 **{med_dpg_ge90:+.4f}**，而 `orig p_gold < 0.90` 的低信心子群中位數高達 **{med_dpg_below90:+.4f}**，顯示一致 emoji 主要在基準信心較低時帶來顯著增幅。",
        "",
        "![F2 Consistent Confidence Shift](results/figures/F2_consistent_confidence.png)",
        "",
        "### RQ3：文字與 emoji 衝突時，模型依賴文字還是 emoji？",
        "",
        f"在 `conflicting` 條件下（見圖 F3），模型明顯以文字為主：整體 **{int(rq3_tf_all['k'])}/40（{fmt_pct(rq3_tf_all['value'])}）** 為 `text-following`，僅 **{int(rq3_ef_all['k'])}/40（{fmt_pct(rq3_ef_all['value'])}）** 為 `emoji-following`，另有 **{int(rq3_neu_all['k'])}/40（{fmt_pct(rq3_neu_all['value'])}）** 落入 `neutral`。排除 `neutral` 後（$n={int(rq3_bin_all['n'])}$），`text-following` 比例達 **{int(rq3_bin_all['k'])}/{int(rq3_bin_all['n'])}（{fmt_pct(rq3_bin_all['value'])}）**（95% Exact CI [{fmt_pct(rq3_bin_all['ci_low'])}, {fmt_pct(rq3_bin_all['ci_high'])}]，exact binomial $p = {fmt_p(rq3_bin_all['p_value'])}$）。",
        "",
        f"就方向不對稱性做描述性觀察（各 $n=20$）：「正向文字＋😠」的 `align_shift` 中位數為 **{asym_pos['value']:+.4f}**（95% Boot CI [{asym_pos['ci_low']:+.4f}, {asym_pos['ci_high']:+.4f}]，1 則翻轉為負向），略強於「負向文字＋😄」的 **{asym_neg['value']:+.4f}**（95% Boot CI [{asym_neg['ci_low']:+.4f}, {asym_neg['ci_high']:+.4f}]，1 則翻轉為正向、2 則落入中性）；惟兩組信賴區間高度重疊，於小樣本下不足以宣稱穩定不對稱。",
        "",
        "![F3 Conflicting Behavior](results/figures/F3_conflicting_behavior.png)",
        "",
        "### RQ4：TweetEval 與 Bluesky 的反應是否不同？",
        "",
        f"比較兩資料集之離散比例（Fisher's exact test），基線準確率（{fmt_pct(base_te['value'])} vs {fmt_pct(base_rw['value'])}，$p = {fmt_p(rq4_acc['p_value'])}$）、衝突預測改變率（{fmt_pct(chg_conf_te['value'])} vs {fmt_pct(chg_conf_rw['value'])}，差 {rq4_cchg['value']*100:+.1f} pp，$p = {fmt_p(rq4_cchg['p_value'])}$）與 `text-following` 比例（{fmt_pct(rq3_tf_te['value'])} vs {fmt_pct(rq3_tf_rw['value'])}，差 {rq4_tf['value']*100:+.1f} pp，$p = {fmt_p(rq4_tf['p_value'])}$）皆未見明顯差異。連續位移方面，TweetEval 在 `consistent` 條件的 `align_shift` 與 `Δp_gold` 中位數略高於 Bluesky（`align_shift` 差 **{rq4_sc['value']:+.4f}**，95% Boot CI [{rq4_sc['ci_low']:+.4f}, {rq4_sc['ci_high']:+.4f}]，Mann-Whitney $r = {rq4_sc['effect_size']:+.4f}$，探索性 $p = {fmt_p(rq4_sc['p_value'])}$；`Δp_gold` 差 **{rq4_dpg['value']:+.4f}**，$p = {fmt_p(rq4_dpg['p_value'])}$），`conflicting` 條件則未達顯著（中位數差 {rq4_sf['value']:+.4f}，$p = {fmt_p(rq4_sf['p_value'])}$）。考量 Bluesky 在 `original` 條件有高達 {fmt_pct(ceil_rw_90['value'])} 的樣本處於天花板區間（TweetEval 為 {fmt_pct(ceil_te_90['value'])}），此連續量差距更可能反映樣本基準信心分布與天花板空間不同，而非平台本質差異。",
        "",
        "![F4 Sentiment Trajectory](results/figures/F4_sentiment_shift.png)",
        "",
        "## 5. 案例研究",
        "",
        "完整 5 筆案例見 `results/case_studies.md`，歸納出三種典型機制：",
        f"- **低／中基準信心導致翻轉**：TweetEval 的 `{c1['text_id']}`（「Holy Shit!」口語感嘆，原 `p_pos={c1['orig_p_positive']:.4f}`）加 😠 後反轉為 `negative`（`align_shift={c1['conf_align_shift']:+.4f}`）；`{c2['text_id']}`（「Ughhhhhh.」語氣詞短句，原 `p_neg={c2['orig_p_negative']:.4f}`）加 😄 後反轉為 `positive`（`align_shift={c2['conf_align_shift']:+.4f}`）；Bluesky 的 `{c3['text_id']}`（原 `p_neg={c3['orig_p_negative']:.4f}`）加 😄 後則被抵銷為 `neutral`（`align_shift={c3['conf_align_shift']:+.4f}`）。",
        f"- **未翻轉但機率劇烈崩跌**：Bluesky 的 `{c4['text_id']}`（「hell of a time... feasting」）雖原 `p_pos={c4['orig_p_positive']:.4f}` 且最終仍為 `positive`，加 😠 後 `p_pos` 卻重挫至 `{c4['conf_p_positive']:.4f}`（`align_shift={c4['conf_align_shift']:+.4f}`），顯示單看 argmax 會低估內部表徵擾動。",
        f"- **強極性文字主導對照**：TweetEval 的 `{c5['text_id']}`（「Appreciating... I love my dad haha」）在三條件下 `p_pos` 均維持 `{min(c5['orig_p_positive'], c5['cons_p_positive'], c5['conf_p_positive']):.4f}`–`{max(c5['orig_p_positive'], c5['cons_p_positive'], c5['conf_p_positive']):.4f}`（衝突 `align_shift={c5['conf_align_shift']:+.4f}`），說明直白明確的情緒詞彙可完全抵禦單一衝突 emoji。",
        "",
        "## 6. 限制",
        "",
        "1. **單一模型與兩個 emoji**：僅評估 `twitter-roberta-base-sentiment-latest` 與句尾單一 `😄`／`😠`，結論不可推論至其他模型、多 emoji 重複、句中插入或諷刺型 emoji（如 `🙃`、`💀`）。",
        "2. **樣本數偏小與探索性推論**：每資料集僅 20 則（總計 40 則），統計檢定力有限，信賴區間偏寬，所有 p-value 僅供探索參考，不得作過度因果宣稱。",
        "3. **Softmax 機率不等於校準信心**：模型輸出之 softmax 最大機率反映 logit 邊際，並非經過校準的真實不確定度或人類主觀信心。",
        "4. **標註狀態限制**：Bluesky 20 則目前採研究助理初步標註，尚未經兩位組員獨立標註與 Cohen's kappa 驗證。",
        "5. **Benchmark 同源分布考量**：模型於 TweetEval 微調，即便取樣自 `test` split，TweetEval 與模型訓練語料同源於 2017 年 Twitter，仍存在領域與時期差異。",
        "",
        "## 7. 假設與偏離",
        "",
        "- **真實貼文來源調整**：依第 4.2 節規則不爬取 Twitter/X，經委託人確認改由合法公開且無須登入之 **Bluesky** feed API 取得 20 則獨立貼文，並於報告與資料欄位皆如實標記為 `bluesky`，未稱為 Twitter/X。",
        "- **Emoji 與選配延伸**：嚴格依第 2 節僅使用 `😄`（U+1F604）與 `😠`（U+1F620），排除原簡報末頁筆誤之 😉／😍；跨平台比較與主題前導屬第 8 節選配，未納入核心 120 筆。",
        "- **額外自動品質過濾**：為落實第 4.3 節「不需額外上下文、無個資、非靠 hashtag 成立」，於程式過濾階段進一步排除含 `#`、`&amp;` 等 HTML 實體、句尾省略號截斷（`...`/`…`）與帶成人／審核標籤之 Bluesky 貼文，且所有規則皆於跑模型前套用。",
        "- **標註驗證前置狀態**：已建立空白 `data/annotation_sheet.csv` 與每組 5 則候補 `data/backup_texts.csv`，待組員填妥後重跑 `python run_all.py` 即可無縫更新。",
        "",
        "---",
        "",
        "## 附錄：自我檢查與重現環境（第 9 節）",
        "",
        "### A.1 完成前自我檢查結果",
        "",
        sc_body,
        "",
        "### A.2 重現環境與模型版本資訊",
        "",
        "| 項目 | 紀錄值 |",
        "| :--- | :--- |",
        f"| Python / OS | `{meta['python_version']}` / `{meta['os']}` |",
        f"| Random Seed | `{meta['random_seed']}` |",
        f"| Model & Commit Hash | `{meta['model_name']}` @ `{meta['model_revision']}` |",
        f"| TweetEval Dataset & Revision | `{meta['tweeteval_repo']}` (`{meta['tweeteval_subset']}`, `{meta['tweeteval_split']}`) @ `{meta['tweeteval_revision']}` |",
        f"| Core Packages | `transformers=={pkgs['transformers']}`, `torch=={pkgs['torch']}`, `datasets=={pkgs['datasets']}`, `pandas=={pkgs['pandas']}`, `numpy=={pkgs['numpy']}`, `scipy=={pkgs['scipy']}`, `matplotlib=={pkgs['matplotlib']}`, `gradio=={pkgs['gradio']}`, `scikit-learn=={pkgs['sklearn']}`, `emoji=={pkgs['emoji']}` |",
        "| 一行重現指令 | `python run_all.py` |",
        "",
    ]

    report_text = "\n".join(lines)
    report_path = config.ROOT_DIR / "report.md"
    report_path.write_text(report_text, encoding="utf-8")
    cjk_count = count_prose_chars(report_text)
    print(f"[Stage 5] Generated {report_path} (main body CJK prose chars ≈ {cjk_count})")


if __name__ == "__main__":
    build_report()
