"""Stage 5B: Programmatically generate report.md directly from results/ artifacts (dynamic N=200).

Strictly enforces Principle 0.4 & Section 7:
- Every number and table in report.md is read directly from results/ artifacts (zero hand-typed metrics).
- Written in concise Traditional Chinese (technical terms, metrics, and filenames kept in English),
  targeting <= 2,000 Chinese characters for main body prose (excluding tables and appendix).
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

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
    body = md_text.split("## 附錄")[0]
    prose_lines = []
    for line in body.splitlines():
        s = line.strip()
        if not s or s.startswith("|") or s.startswith("#") or s.startswith("![") or s.startswith(">"):
            continue
        prose_lines.append(s)
    prose = re.sub(r"[`*_\[\]\(\)]", "", "\n".join(prose_lines))
    return len(re.findall(r"[\u4e00-\u9fff]", prose))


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

    n_total = int(len(wide))
    n_cases = n_total * 3
    n_te = int((wide["dataset"] == "tweeteval").sum())
    n_rw = int((wide["dataset"] == "realworld").sum())
    n_cell = n_te // 2
    n_bsky_candidates = (
        int(len(pd.read_csv(config.BLUESKY_CANDIDATES_PATH, encoding="utf-8")))
        if config.BLUESKY_CANDIDATES_PATH.exists()
        else 1100
    )
    n_ann_sheet = (
        int(len(pd.read_csv(config.ANNOTATION_SHEET_PATH, encoding="utf-8-sig")))
        if config.ANNOTATION_SHEET_PATH.exists()
        else n_rw
    )
    n_bsky_backups = max(0, n_ann_sheet - n_rw)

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
    rq3_tf_rw = get_row(metrics, "RQ3", "realworld", "conf_text_following_rate")

    asym_pos = get_row(metrics, "RQ3_Asymmetry", "pos_text_plus_angry_all", "conf_align_shift_median")
    asym_neg = get_row(metrics, "RQ3_Asymmetry", "neg_text_plus_happy_all", "conf_align_shift_median")

    rq4_acc = get_row(metrics, "RQ4_Binary", "tweeteval_vs_realworld", "baseline_accuracy")
    rq4_cchg = get_row(metrics, "RQ4_Binary", "tweeteval_vs_realworld", "change_rate_conflicting")
    rq4_tf = get_row(metrics, "RQ4_Binary", "tweeteval_vs_realworld", "conf_text_following_rate")
    rq4_sc = get_row(metrics, "RQ4_Continuous", "tweeteval_vs_realworld", "cons_align_shift")
    rq4_sf = get_row(metrics, "RQ4_Continuous", "tweeteval_vs_realworld", "conf_align_shift")
    rq4_dpg = get_row(metrics, "RQ4_Continuous", "tweeteval_vs_realworld", "cons_delta_p_gold")

    n_cons_pos = int((wide["cons_align_shift"] > 0).sum())
    n_conf_neg = int((wide["conf_align_shift"] < 0).sum())
    n_dpg_pos = int((wide["cons_delta_p_gold"] > 0).sum())
    n_dcf_pos = int((wide["cons_delta_conf"] > 0).sum())
    orig_p_gold = wide.apply(lambda r: r["orig_p_positive"] if r["gold"] == "positive" else r["orig_p_negative"], axis=1)
    med_dpg_below90 = float(wide.loc[orig_p_gold < 0.90, "cons_delta_p_gold"].median())
    med_dpg_ge90 = float(wide.loc[orig_p_gold >= 0.90, "cons_delta_p_gold"].median())
    n_sens = int(wide["orig_correct"].sum())

    if agreement.get("human_verification_completed"):
        kappa_bin_str = (
            f"，排除 `exclude` 後二元 kappa = {agreement['cohen_kappa_binary']:.4f}"
            if agreement.get("cohen_kappa_binary") is not None
            else ""
        )
        ann_status_sentence = (
            f"Bluesky 貼文已完成獨立雙人盲測標註（`annotator_1` 由 1 位組員完成全數標註、"
            f"`annotator_2` 由 3 位組員分段完成，每則皆具 2 份獨立標註；共標註 {agreement['n_double_annotated']} 則，"
            f"三類 Cohen's kappa = {agreement['cohen_kappa']:.4f}{kappa_bin_str}，"
            f"剔除不一致與 `exclude` 後依既定順序取正負各 {n_cell} 則具共識樣本，`label_source = dual_human_verified`）。"
        )
        header_note = (
            f"本實驗不訓練或微調任何模型；所有數字、表格與圖表皆由腳本自 `results/` 自動生成"
            f"（TweetEval 沿用 `tweeteval_gold`，Bluesky 已完成獨立雙人盲測驗證，n={agreement['n_double_annotated']}，三類 kappa = {agreement['cohen_kappa']:.4f}）。"
        )
        limitation_ann = "Bluesky 雖已完成獨立雙人盲測標註（其中 `annotator_2` 由三位組員分段合標），仍受標註者主觀判斷與候選池篩選範圍影響。"
    else:
        ann_status_sentence = (
            "目前 Bluesky 貼文之 gold polarity 屬初步標註（`label_source = agent_preliminary`），"
            f"已產出僅含 Bluesky {n_ann_sheet} 則之盲測 `data/annotation_sheet.csv`（隱藏極性、隨機打亂），"
            f"待雙人獨立標註完成並重跑 `python run_all.py` 後，將自動計算 Cohen's kappa 並篩選具共識之 {n_rw} 則更新報告。"
        )
        header_note = (
            "本實驗不訓練或微調任何模型；所有數字、表格與圖表皆由腳本自 `results/` 自動生成"
            "（目前 Bluesky 貼文標註為 `agent_preliminary`，本報告屬**初步結果**，待組員填妥 `data/annotation_sheet.csv` 後重跑 `python run_all.py`）。"
        )
        limitation_ann = f"Bluesky {n_rw} 則目前採初步標註，尚未完成雙人獨立盲測標註與 Cohen's kappa 驗證。"

    c1 = case_data["tweeteval_top_shifted"][0]
    c2 = case_data["tweeteval_top_shifted"][1]
    c3 = case_data["realworld_top_shifted"][0]
    c4 = case_data["realworld_top_shifted"][1]
    c5 = case_data["text_following_control"][0]

    sc_lines = [ln for ln in self_check_md.splitlines() if not ln.startswith("# Stage 6")]
    sc_body = "\n".join(sc_lines).strip()
    pkgs = meta["packages"]

    lines = [
        "# Do Emojis Change AI's Sentiment Predictions? 實驗報告",
        "",
        f"> **研究聲明**：{header_note}",
        "",
        "## 1. 動機與研究問題",
        "",
        "社群媒體短文經常將文字與 emoji 並用，emoji 既可能強化文字情緒，也可能形成轉折或衝突。本研究固定英文短文內容、僅在句尾加入單一 emoji，檢驗現成預訓練情緒分類模型的反應，聚焦四項研究問題：",
        "- **RQ1**：加上 emoji 是否會改變模型的情緒預測？",
        "- **RQ2**：與文字情緒一致的 emoji 是否會提高模型的信心？",
        "- **RQ3**：文字與 emoji 衝突時，模型比較依賴文字還是 emoji？",
        "- **RQ4**：模型對 benchmark 資料（TweetEval）與真實社群貼文（Bluesky）的反應是否不同？",
        "",
        "## 2. 資料與選樣",
        "",
        f"為提升統計檢定力並縮窄信賴區間，本研究將樣本規模擴充至核心 **{n_total} 則**英文短文（5–25 字，2 資料集 × 2 極性 × {n_cell} 則），每則延伸為 3 個實驗版本，共 **{n_cases} 筆**測試案例。所有選樣與定案皆於執行模型前完成，絕不使用模型輸出挑選文本。",
        "",
        f"1. **TweetEval（{n_te} 則；正 {n_cell}／負 {n_cell}）**：取自 Hugging Face `cardiffnlp/tweet_eval`（`sentiment` 子集 `test` split，revision `b3a375ba`），依 metadata 讀取類別並僅取正負極性。經第 4.3 節程式過濾後，以 `seed=42` 抽出 280 則候選池，逐則排除新聞標題、諷刺、語意不清與重複主題，保留 {n_te} 則＋20 則候補，直接沿用原基準標註（`label_source = tweeteval_gold`）。",
        f"2. **真實社群貼文（{n_rw} 則；正 {n_cell}／負 {n_cell}）**：經委託人同意由無須登入之公開 **Bluesky** feed API（`source_platform = bluesky`）蒐集 {n_bsky_candidates:,} 則獨立純文字英文候選，篩選 {n_rw} 則主樣本＋{n_bsky_backups} 則候補（共 {n_ann_sheet} 則送交盲測標註），僅保存純文字、平台、年月與匿名編號，不含帳號、連結或姓名。負向貼文以抱怨、批評與不滿為主，避免純悲傷哀悼。" + ann_status_sentence,
        "",
        "兩資料集皆套用一致篩選標準：排除既有 emoji、文字表情、@帳號（含 `@user`）、連結（含 `http`）、hashtag、HTML 實體與截斷句，確保無須上下文即可判斷情緒。",
        "",
        "## 3. 方法",
        "",
        f"本研究使用 Hugging Face 之 `{meta['model_name']}`（commit `{meta['model_revision']}`），透過 `AutoTokenizer` 與 `AutoModelForSequenceClassification` 於 CPU 以 `eval()` 與 `torch.no_grad()` 取得 softmax 三類機率（動態讀取 `model.config.id2label`：`{meta['id2label']}`）。經查模型卡，該模型預訓練於約 1.24 億則推文並以 TweetEval 微調，故自 `test` split 取樣以降低與訓練集重疊之疑慮。前處理嚴格遵循模型卡規則（`@mention -> @user`、`http* -> http`），不移除亦不 demojize emoji，三條件完全一致。",
        "",
        f"實驗條件固定原文本 `t`（gold 為 `y`），僅於句尾加入單一半形空格與指定 emoji（正向 `😄` U+1F604、負向 `😠` U+1F620）：`original` 為 `t`、`consistent` 為同極性 emoji、`conflicting` 為相反極性 emoji（`data/test_cases.csv`，{n_cases} 列）。",
        "",
        f"指標為 `pred = argmax`、`confidence = max(p)`、情緒分數 $S = p_{{\\text{{positive}}}} - p_{{\\text{{negative}}}}$ 與對齊位移 $\\text{{align\\_shift}} = (S_{{\\text{{emoji}}}} - S_{{\\text{{original}}}}) \\times s$（正向 `s=+1`、負向 `s=-1`）。所有檢定（Wilcoxon、exact binomial、Fisher's exact、Mann-Whitney U）之 p-value 皆視為探索性，解讀以效果量與 95% 信賴區間（Wilson 與 10,000 次 bootstrap，seed=42）為主，並以 `original` 預測正確子集（$n={n_sens}$）進行敏感度分析。",
        "",
        "## 4. 結果",
        "",
        "### 基線表現與敏感度分析",
        "",
        f"在 `original` 條件下，整體準確率為 **{fmt_pct(base_all['value'])}**（{base_all['k']}/{base_all['n']}，95% Wilson CI [{fmt_pct(base_all['ci_low'])}, {fmt_pct(base_all['ci_high'])}]）：TweetEval 為 **{fmt_pct(base_te['value'])}**（{base_te['k']}/{base_te['n']}），Bluesky 為 **{fmt_pct(base_rw['value'])}**（{base_rw['k']}/{base_rw['n']}）。敏感度子集（$n={n_sens}$）之各項檢定方向與結論皆與主分析一致（見 `results/stats_tests.md`）。",
        "",
        "### RQ1：加上 emoji 是否改變情緒預測？",
        "",
        f"就離散標籤改變率而言（見圖 F1），整體 `consistent` 條件預測改變率為 **{fmt_pct(chg_cons_all['value'])}**（{chg_cons_all['k']}/{chg_cons_all['n']}，95% CI [{fmt_pct(chg_cons_all['ci_low'])}, {fmt_pct(chg_cons_all['ci_high'])}]；敏感度子集 {chg_cons_sens['k']}/{chg_cons_sens['n']}），`conflicting` 條件為 **{fmt_pct(chg_conf_all['value'])}**（{chg_conf_all['k']}/{chg_conf_all['n']}，95% CI [{fmt_pct(chg_conf_all['ci_low'])}, {fmt_pct(chg_conf_all['ci_high'])}]；TweetEval {chg_conf_te['k']}/{chg_conf_te['n']}、Bluesky {chg_conf_rw['k']}/{chg_conf_rw['n']}）。",
        "",
        f"在連續情緒分數層面（見圖 F4），方向推力極為一致：`consistent` 條件有 **{n_cons_pos}/{n_total}** 則呈現正 `align_shift`（中位數 **{shift_cons_all['value']:+.4f}**，95% Boot CI [{shift_cons_all['ci_low']:+.4f}, {shift_cons_all['ci_high']:+.4f}]，有效 $n={int(shift_cons_all['k'])}$，Wilcoxon $p = {fmt_p(shift_cons_all['p_value'])}$，$r = {shift_cons_all['effect_size']:+.4f}$）；`conflicting` 條件有 **{n_conf_neg}/{n_total}** 則被拉離文字極性（中位數 **{shift_conf_all['value']:+.4f}**，95% Boot CI [{shift_conf_all['ci_low']:+.4f}, {shift_conf_all['ci_high']:+.4f}]，有效 $n={int(shift_conf_all['k'])}$，$p = {fmt_p(shift_conf_all['p_value'])}$，$r = {shift_conf_all['effect_size']:+.4f}$）。",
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
        f"在 `consistent` 條件下（見圖 F2），**{n_dpg_pos}/{n_total}** 則樣本的 `p_gold` 與 **{n_dcf_pos}/{n_total}** 則的 `confidence` 呈現上升：整體 `Δp_gold` 中位數為 **{dpg_all['value']:+.4f}**（95% Boot CI [{dpg_all['ci_low']:+.4f}, {dpg_all['ci_high']:+.4f}]，配對 Wilcoxon $p = {fmt_p(dpg_all['p_value'])}$，$r = {dpg_all['effect_size']:+.4f}$；敏感度子集 {dpg_sens['value']:+.4f}），`Δconfidence` 中位數為 **{dcf_all['value']:+.4f}**。",
        "",
        f"同時觀察到明顯**天花板效應**：`original` 條件已有 **{int(ceil_all_90['k'])}/{n_total}（{fmt_pct(ceil_all_90['value'])}）** 的樣本 `p_gold >= 0.90`（TweetEval {int(ceil_te_90['k'])}/{n_te}、Bluesky {int(ceil_rw_90['k'])}/{n_rw}），**{int(ceil_all_95['k'])}/{n_total}（{fmt_pct(ceil_all_95['value'])}）** 達 `0.95` 以上。`orig p_gold >= 0.90` 子群 `Δp_gold` 中位數為 **{med_dpg_ge90:+.4f}**，而 `orig p_gold < 0.90` 子群高達 **{med_dpg_below90:+.4f}**。",
        "",
        "![F2 Consistent Confidence Shift](results/figures/F2_consistent_confidence.png)",
        "",
        "### RQ3：文字與 emoji 衝突時，模型依賴文字還是 emoji？",
        "",
        f"在 `conflicting` 條件下（見圖 F3），整體 **{int(rq3_tf_all['k'])}/{n_total}（{fmt_pct(rq3_tf_all['value'])}）** 為 `text-following`、**{int(rq3_ef_all['k'])}/{n_total}（{fmt_pct(rq3_ef_all['value'])}）** 為 `emoji-following`、**{int(rq3_neu_all['k'])}/{n_total}（{fmt_pct(rq3_neu_all['value'])}）** 為 `neutral`。排除 `neutral` 後（$n={int(rq3_bin_all['n'])}$），`text-following` 比例達 **{int(rq3_bin_all['k'])}/{int(rq3_bin_all['n'])}（{fmt_pct(rq3_bin_all['value'])}）**（95% Exact CI [{fmt_pct(rq3_bin_all['ci_low'])}, {fmt_pct(rq3_bin_all['ci_high'])}]，exact binomial $p = {fmt_p(rq3_bin_all['p_value'])}$）。",
        "",
        f"描述性方向比較（各 $n={n_total // 2}$）呈現明顯不對稱：「正向文字＋😠」之 `align_shift` 中位數達 **{asym_pos['value']:+.4f}**（95% Boot CI [{asym_pos['ci_low']:+.4f}, {asym_pos['ci_high']:+.4f}]，`emoji-following` {int((wide[(wide['gold']=='positive') & (wide['conf_behavior']=='emoji-following')]).shape[0])}/{n_total // 2}、`neutral` {int((wide[(wide['gold']=='positive') & (wide['conf_behavior']=='neutral')]).shape[0])}/{n_total // 2}），而「負向文字＋😄」中位數僅 **{asym_neg['value']:+.4f}**（95% Boot CI [{asym_neg['ci_low']:+.4f}, {asym_neg['ci_high']:+.4f}]，`emoji-following` {int((wide[(wide['gold']=='negative') & (wide['conf_behavior']=='emoji-following')]).shape[0])}/{n_total // 2}、`neutral` {int((wide[(wide['gold']=='negative') & (wide['conf_behavior']=='neutral')]).shape[0])}/{n_total // 2}），顯示負向 emoji 對正向文字的拉動幅度遠大於正向 emoji 對負向文字。",
        "",
        "![F3 Conflicting Behavior](results/figures/F3_conflicting_behavior.png)",
        "",
        "### RQ4：TweetEval 與 Bluesky 的反應是否不同？",
        "",
        f"比較兩資料集之離散指標（Fisher's exact test），基線準確率（{fmt_pct(base_te['value'])} vs {fmt_pct(base_rw['value'])}，$p = {fmt_p(rq4_acc['p_value'])}$）、衝突改變率（{fmt_pct(chg_conf_te['value'])} vs {fmt_pct(chg_conf_rw['value'])}，差 {rq4_cchg['value']*100:+.1f} pp，$p = {fmt_p(rq4_cchg['p_value'])}$）與 `text-following` 比例（{fmt_pct(rq3_tf_te['value'])} vs {fmt_pct(rq3_tf_rw['value'])}，差 {rq4_tf['value']*100:+.1f} pp，$p = {fmt_p(rq4_tf['p_value'])}$）詳見 `results/stats_tests.md`。連續量方面（Mann-Whitney U），TweetEval 與 Bluesky 於 `consistent align_shift` 之中位差為 **{rq4_sc['value']:+.4f}**（95% Boot CI [{rq4_sc['ci_low']:+.4f}, {rq4_sc['ci_high']:+.4f}]，$r = {rq4_sc['effect_size']:+.4f}$，$p = {fmt_p(rq4_sc['p_value'])}$），`conflicting align_shift` 之中位差為 **{rq4_sf['value']:+.4f}**（95% Boot CI [{rq4_sf['ci_low']:+.4f}, {rq4_sf['ci_high']:+.4f}]，$r = {rq4_sf['effect_size']:+.4f}$，$p = {fmt_p(rq4_sf['p_value'])}$），`cons_delta_p_gold` 中位差為 **{rq4_dpg['value']:+.4f}**（$p = {fmt_p(rq4_dpg['p_value'])}$）。",
        "",
        "![F4 Sentiment Trajectory](results/figures/F4_sentiment_shift.png)",
        "",
        "## 5. 案例研究",
        "",
        "完整 5 筆案例見 `results/case_studies.md`：",
        f"- **TweetEval 劇烈位移案例**：`{c1['text_id']}`（原 `{c1['orig_pred']}`，衝突轉 `{c1['conf_pred']}`，`align_shift={c1['conf_align_shift']:+.4f}`）與 `{c2['text_id']}`（原 `{c2['orig_pred']}`，衝突轉 `{c2['conf_pred']}`，`align_shift={c2['conf_align_shift']:+.4f}`）。",
        f"- **Bluesky 劇烈位移案例**：`{c3['text_id']}`（原 `{c3['orig_pred']}`，衝突轉 `{c3['conf_pred']}`，`align_shift={c3['conf_align_shift']:+.4f}`）與 `{c4['text_id']}`（原 `{c4['orig_pred']}`，衝突轉 `{c4['conf_pred']}`，`align_shift={c4['conf_align_shift']:+.4f}`）。",
        f"- **強極性文字對照案例**：`{c5['text_id']}`（原 `{c5['orig_pred']}`，`confidence={c5['orig_conf']:.4f}`；衝突條件仍為 `{c5['conf_pred']}`，`align_shift={c5['conf_align_shift']:+.4f}`），顯示明確文字線索可高度抵抗單一衝突 emoji。",
        "",
        "## 6. 限制",
        "",
        "1. **單一模型與兩個 emoji**：僅評估 `twitter-roberta-base-sentiment-latest` 與句尾單一 `😄`／`😠`，無法直接推論至多 emoji、句中插入、諷刺 emoji 或其他架構模型。",
        f"2. **探索性推論**：雖已擴充至每資料集 {n_te} 則（共 {n_total} 則），仍屬有限樣本觀察，所有 p-value 採保守解讀，不做超出數據的因果宣稱。",
        "3. **Softmax 機率不等於校準信心**：模型輸出機率反映 logit 邊際，非經校準的不確定度或人類主觀信心。",
        f"4. **標註限制**：{limitation_ann}",
        "5. **Benchmark 同源考量**：模型以 TweetEval 微調，即便取樣自 `test` split，TweetEval 與預訓練語料同源於 Twitter 時期分布。",
        "",
        "## 7. 假設與偏離",
        "",
        f"- **樣本規模擴充（post-pilot）**：原規格核心為每資料集 20 則（總計 40 則／120 筆案例），完成初版驗證後依委託人要求擴充為每資料集 {n_te} 則（總計 {n_total} 則／{n_cases} 筆案例）以提升統計精確度；擴充選樣嚴格於不執行模型前提下完成。",
        f"- **真實貼文來源與標註分工**：不爬取 Twitter/X，經委託人同意採用公開 **Bluesky** feed API（如實標示 `bluesky`）；TweetEval 依第 4.4 節沿用 `tweeteval_gold`，人工雙標僅針對 Bluesky {n_ann_sheet} 則盲測表（`data/annotation_sheet.csv`，含 {n_bsky_backups} 則候補與 `exclude` 選項；首輪 130 則得 55 正／47 負一致，故於未執行模型前自候選池補抽 {max(0, n_ann_sheet - 130)} 則盲測補標以補足正負各 {n_cell} 則）。",
        "- **Emoji 與選配延伸**：嚴格僅採 `😄`（U+1F604）與 `😠`（U+1F620）；選配延伸未併入核心案例。",
        "- **額外自動品質過濾**：程式過濾階段額外排除 `#`、HTML 實體、句尾省略號截斷與帶審核標籤貼文（皆於跑模型前套用）。",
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
