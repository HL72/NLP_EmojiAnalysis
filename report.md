# Do Emojis Change AI's Sentiment Predictions? 實驗報告

> **研究聲明**：本實驗不訓練或微調任何模型；所有數字、表格與圖表皆由腳本自 `results/` 自動生成（TweetEval 沿用 `tweeteval_gold`，Bluesky 已完成獨立雙人盲測驗證，n=145，三類 kappa = 0.8067）。

## 1. 動機與研究問題

社群媒體短文經常將文字與 emoji 並用，emoji 既可能強化文字情緒，也可能形成轉折或衝突。本研究固定英文短文內容、僅在句尾加入單一 emoji，檢驗現成預訓練情緒分類模型的反應，聚焦四項研究問題：
- **RQ1**：加上 emoji 是否會改變模型的情緒預測？
- **RQ2**：與文字情緒一致的 emoji 是否會提高模型的信心？
- **RQ3**：文字與 emoji 衝突時，模型比較依賴文字還是 emoji？
- **RQ4**：模型對 benchmark 資料（TweetEval）與真實社群貼文（Bluesky）的反應是否不同？

## 2. 資料與選樣

為提升統計檢定力並縮窄信賴區間，本研究將樣本規模擴充至核心 **200 則**英文短文（5–25 字，2 資料集 × 2 極性 × 50 則），每則延伸為 3 個實驗版本，共 **600 筆**測試案例。所有選樣與定案皆於執行模型前完成，絕不使用模型輸出挑選文本。

1. **TweetEval（100 則；正 50／負 50）**：取自 Hugging Face `cardiffnlp/tweet_eval`（`sentiment` 子集 `test` split，revision `b3a375ba`），依 metadata 讀取類別並僅取正負極性。經第 4.3 節程式過濾後，以 `seed=42` 抽出 280 則候選池，逐則排除新聞標題、諷刺、語意不清與重複主題，保留 100 則＋20 則候補，直接沿用原基準標註（`label_source = tweeteval_gold`）。
2. **真實社群貼文（100 則；正 50／負 50）**：經委託人同意由無須登入之公開 **Bluesky** feed API（`source_platform = bluesky`）蒐集 1,450 則獨立純文字英文候選，篩選 100 則主樣本＋45 則候補（共 145 則送交盲測標註），僅保存純文字、平台、年月與匿名編號，不含帳號、連結或姓名。負向貼文以抱怨、批評與不滿為主，避免純悲傷哀悼。Bluesky 貼文已完成獨立雙人盲測標註（`annotator_1` 由 1 位組員完成全數標註、`annotator_2` 由 3 位組員分段完成，每則皆具 2 份獨立標註；共標註 145 則，三類 Cohen's kappa = 0.8067，排除 `exclude` 後二元 kappa = 0.9496，剔除不一致與 `exclude` 後依既定順序取正負各 50 則具共識樣本，`label_source = dual_human_verified`）。

兩資料集皆套用一致篩選標準：排除既有 emoji、文字表情、@帳號（含 `@user`）、連結（含 `http`）、hashtag、HTML 實體與截斷句，確保無須上下文即可判斷情緒。

## 3. 方法

本研究使用 Hugging Face 之 `cardiffnlp/twitter-roberta-base-sentiment-latest`（commit `3216a57f2a0d9c45a2e6c20157c20c49fb4bf9c7`），透過 `AutoTokenizer` 與 `AutoModelForSequenceClassification` 於 CPU 以 `eval()` 與 `torch.no_grad()` 取得 softmax 三類機率（動態讀取 `model.config.id2label`：`{'0': 'negative', '1': 'neutral', '2': 'positive'}`）。經查模型卡，該模型預訓練於約 1.24 億則推文並以 TweetEval 微調，故自 `test` split 取樣以降低與訓練集重疊之疑慮。前處理嚴格遵循模型卡規則（`@mention -> @user`、`http* -> http`），不移除亦不 demojize emoji，三條件完全一致。

實驗條件固定原文本 `t`（gold 為 `y`），僅於句尾加入單一半形空格與指定 emoji（正向 `😄` U+1F604、負向 `😠` U+1F620）：`original` 為 `t`、`consistent` 為同極性 emoji、`conflicting` 為相反極性 emoji（`data/test_cases.csv`，600 列）。

指標為 `pred = argmax`、`confidence = max(p)`、情緒分數 $S = p_{\text{positive}} - p_{\text{negative}}$ 與對齊位移 $\text{align\_shift} = (S_{\text{emoji}} - S_{\text{original}}) \times s$（正向 `s=+1`、負向 `s=-1`）。所有檢定（Wilcoxon、exact binomial、Fisher's exact、Mann-Whitney U）之 p-value 皆視為探索性，解讀以效果量與 95% 信賴區間（Wilson 與 10,000 次 bootstrap，seed=42）為主，並以 `original` 預測正確子集（$n=194$）進行敏感度分析。

## 4. 結果

### 基線表現與敏感度分析

在 `original` 條件下，整體準確率為 **97.0%**（194/200，95% Wilson CI [93.6%, 98.6%]）：TweetEval 為 **95.0%**（95/100），Bluesky 為 **99.0%**（99/100）。敏感度子集（$n=194$）之各項檢定方向與結論皆與主分析一致（見 `results/stats_tests.md`）。

### RQ1：加上 emoji 是否改變情緒預測？

就離散標籤改變率而言（見圖 F1），整體 `consistent` 條件預測改變率為 **3.0%**（6/200，95% CI [1.4%, 6.4%]；敏感度子集 0/194），`conflicting` 條件為 **22.0%**（44/200，95% CI [16.8%, 28.2%]；TweetEval 23/100、Bluesky 21/100）。

在連續情緒分數層面（見圖 F4），方向推力極為一致：`consistent` 條件有 **200/200** 則呈現正 `align_shift`（中位數 **+0.0361**，95% Boot CI [+0.0311, +0.0455]，有效 $n=200$，Wilcoxon $p = 1.44e-34$，$r = +1.0000$）；`conflicting` 條件有 **193/200** 則被拉離文字極性（中位數 **-0.1293**，95% Boot CI [-0.2061, -0.0875]，有效 $n=200$，$p = 4.30e-34$，$r = -0.9927$）。

| 條件 / 資料集 | 預測改變率 (k/n) | 95% Wilson CI | `align_shift` 中位數 [95% Boot CI] | 有效 n | Wilcoxon p (探索性) | Rank-biserial r |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Consistent — Overall | 3.0% (6/200) | [1.4%, 6.4%] | +0.0361 [+0.0311, +0.0455] | 200 | 1.44e-34 | +1.0000 |
| Consistent — TweetEval | 5.0% (5/100) | [2.2%, 11.2%] | +0.0459 [+0.0334, +0.0668] | 100 | 3.90e-18 | +1.0000 |
| Consistent — Bluesky | 1.0% (1/100) | [0.2%, 5.4%] | +0.0311 [+0.0234, +0.0410] | 100 | 3.90e-18 | +1.0000 |
| Conflicting — Overall | 22.0% (44/200) | [16.8%, 28.2%] | -0.1293 [-0.2061, -0.0875] | 200 | 4.30e-34 | -0.9927 |
| Conflicting — TweetEval | 23.0% (23/100) | [15.8%, 32.2%] | -0.1754 [-0.2731, -0.1183] | 100 | 4.02e-18 | -0.9996 |
| Conflicting — Bluesky | 21.0% (21/100) | [14.2%, 30.0%] | -0.0874 [-0.1728, -0.0488] | 100 | 1.59e-17 | -0.9814 |

![F1 Prediction Change Rate](results/figures/F1_change_rate.png)

### RQ2：一致的 emoji 是否提高模型信心？

在 `consistent` 條件下（見圖 F2），**200/200** 則樣本的 `p_gold` 與 **199/200** 則的 `confidence` 呈現上升：整體 `Δp_gold` 中位數為 **+0.0340**（95% Boot CI [+0.0289, +0.0419]，配對 Wilcoxon $p = 1.44e-34$，$r = +1.0000$；敏感度子集 +0.0323），`Δconfidence` 中位數為 **+0.0330**。

同時觀察到明顯**天花板效應**：`original` 條件已有 **108/200（54.0%）** 的樣本 `p_gold >= 0.90`（TweetEval 47/100、Bluesky 61/100），**47/200（23.5%）** 達 `0.95` 以上。`orig p_gold >= 0.90` 子群 `Δp_gold` 中位數為 **+0.0132**，而 `orig p_gold < 0.90` 子群高達 **+0.1012**。

![F2 Consistent Confidence Shift](results/figures/F2_consistent_confidence.png)

### RQ3：文字與 emoji 衝突時，模型依賴文字還是 emoji？

在 `conflicting` 條件下（見圖 F3），整體 **151/200（75.5%）** 為 `text-following`、**30/200（15.0%）** 為 `emoji-following`、**19/200（9.5%）** 為 `neutral`。排除 `neutral` 後（$n=181$），`text-following` 比例達 **151/181（83.4%）**（95% Exact CI [77.2%, 88.5%]，exact binomial $p = 1.29e-20$）。

描述性方向比較（各 $n=100$）呈現明顯不對稱：「正向文字＋😠」之 `align_shift` 中位數達 **-0.4227**（95% Boot CI [-0.6521, -0.2552]，`emoji-following` 26/100、`neutral` 12/100），而「負向文字＋😄」中位數僅 **-0.0491**（95% Boot CI [-0.0750, -0.0381]，`emoji-following` 4/100、`neutral` 7/100），顯示負向 emoji 對正向文字的拉動幅度遠大於正向 emoji 對負向文字。

![F3 Conflicting Behavior](results/figures/F3_conflicting_behavior.png)

### RQ4：TweetEval 與 Bluesky 的反應是否不同？

比較兩資料集之離散指標（Fisher's exact test），基線準確率（95.0% vs 99.0%，$p = 0.2116$）、衝突改變率（23.0% vs 21.0%，差 +2.0 pp，$p = 0.8646$）與 `text-following` 比例（73.0% vs 78.0%，差 -5.0 pp，$p = 0.5110$）詳見 `results/stats_tests.md`。連續量方面（Mann-Whitney U），TweetEval 與 Bluesky 於 `consistent align_shift` 之中位差為 **+0.0148**（95% Boot CI [-0.0022, +0.0383]，$r = +0.1546$，$p = 0.0591$），`conflicting align_shift` 之中位差為 **-0.0880**（95% Boot CI [-0.2009, +0.0105]，$r = -0.1096$，$p = 0.1810$），`cons_delta_p_gold` 中位差為 **+0.0144**（$p = 0.0508$）。

![F4 Sentiment Trajectory](results/figures/F4_sentiment_shift.png)

## 5. 案例研究

完整 5 筆案例見 `results/case_studies.md`：
- **TweetEval 劇烈位移案例**：`te_pos_40`（原 `positive`，衝突轉 `negative`，`align_shift=-1.5778`）與 `te_pos_10`（原 `positive`，衝突轉 `negative`，`align_shift=-1.5746`）。
- **Bluesky 劇烈位移案例**：`rw_pos_b08`（原 `positive`，衝突轉 `negative`，`align_shift=-1.6172`）與 `rw_pos_04`（原 `positive`，衝突轉 `negative`，`align_shift=-1.4431`）。
- **強極性文字對照案例**：`rw_neg_36`（原 `negative`，`confidence=0.9514`；衝突條件仍為 `negative`，`align_shift=+0.0009`），顯示明確文字線索可高度抵抗單一衝突 emoji。

## 6. 限制

1. **單一模型與兩個 emoji**：僅評估 `twitter-roberta-base-sentiment-latest` 與句尾單一 `😄`／`😠`，無法直接推論至多 emoji、句中插入、諷刺 emoji 或其他架構模型。
2. **探索性推論**：雖已擴充至每資料集 100 則（共 200 則），仍屬有限樣本觀察，所有 p-value 採保守解讀，不做超出數據的因果宣稱。
3. **Softmax 機率不等於校準信心**：模型輸出機率反映 logit 邊際，非經校準的不確定度或人類主觀信心。
4. **標註限制**：Bluesky 雖已完成獨立雙人盲測標註（其中 `annotator_2` 由三位組員分段合標），仍受標註者主觀判斷與候選池篩選範圍影響。
5. **Benchmark 同源考量**：模型以 TweetEval 微調，即便取樣自 `test` split，TweetEval 與預訓練語料同源於 Twitter 時期分布。

## 7. 假設與偏離

- **樣本規模擴充（post-pilot）**：原規格核心為每資料集 20 則（總計 40 則／120 筆案例），完成初版驗證後依委託人要求擴充為每資料集 100 則（總計 200 則／600 筆案例）以提升統計精確度；擴充選樣嚴格於不執行模型前提下完成。
- **真實貼文來源與標註分工**：不爬取 Twitter/X，經委託人同意採用公開 **Bluesky** feed API（如實標示 `bluesky`）；TweetEval 依第 4.4 節沿用 `tweeteval_gold`，人工雙標僅針對 Bluesky 145 則盲測表（`data/annotation_sheet.csv`，含 45 則候補與 `exclude` 選項；首輪 130 則得 55 正／47 負一致，故於未執行模型前自候選池補抽 15 則盲測補標以補足正負各 50 則）。
- **Emoji 與選配延伸**：嚴格僅採 `😄`（U+1F604）與 `😠`（U+1F620）；選配延伸未併入核心案例。
- **額外自動品質過濾**：程式過濾階段額外排除 `#`、HTML 實體、句尾省略號截斷與帶審核標籤貼文（皆於跑模型前套用）。

---

## 附錄：自我檢查與重現環境（第 9 節）

### A.1 完成前自我檢查結果

Overall status: **PASS**

| 檢查項目 | 結果 | 細節 |
| :--- | :---: | :--- |
| 1. `data/selected_texts.csv` 恰 200 列（2 資料集 × 2 極性 × 50，無重複文本） | PASS | rows=200, counts={('realworld', 'negative'): 50, ('realworld', 'positive'): 50, ('tweeteval', 'negative'): 50, ('tweeteval', 'positive'): 50}, unique_texts=200 |
| 2. 無任何文本含 emoji、文字表情、@帳號、連結、hashtag 或個資模式 | PASS | violations=0 |
| 3. `data/test_cases.csv` 恰 600 列，每則 3 版本僅差結尾半形空格與指定 emoji（😄/😠） | PASS | rows=600, unique_texts=200, errors=0 |
| 4. `results/predictions.csv` 恰 600 列，每列三類機率總和 ≈ 1（誤差 < 1e-4） | PASS | rows=600, max_abs_error=1.00e-06 |
| 5. 所有必要資料、推論表、統計檢定、案例研究、4 張圖表與雙 Demo 腳本均已產出 | PASS | checked=15, missing=0 |
| 6. `results/predictions.csv` SHA-256 雜湊值（用於重跑一致性驗證） | PASS | `e6acc0d63af6d2e7c081c38a4c62bb17894e383f6de762747f4f1122727346b8` |
| 7. 所有資料檔皆不含個資欄位，且 `data/annotation_sheet.csv` 僅含 Bluesky 貼文 | PASS | pii_columns_found=0, annotation_rows=145, platforms=['bluesky'] |

### A.2 重現環境與模型版本資訊

| 項目 | 紀錄值 |
| :--- | :--- |
| Python / OS | `3.13.2` / `Windows-11-10.0.26300-SP0` |
| Random Seed | `42` |
| Model & Commit Hash | `cardiffnlp/twitter-roberta-base-sentiment-latest` @ `3216a57f2a0d9c45a2e6c20157c20c49fb4bf9c7` |
| TweetEval Dataset & Revision | `cardiffnlp/tweet_eval` (`sentiment`, `test`) @ `b3a375baf0f409c77e6bc7aa35102b7b3534f8be` |
| Core Packages | `transformers==5.27.0`, `torch==2.9.1+cpu`, `datasets==5.2.0`, `pandas==2.3.3`, `numpy==2.2.6`, `scipy==1.16.3`, `matplotlib==3.10.7`, `gradio==6.33.0`, `scikit-learn==1.7.2`, `emoji==2.16.0` |
| 一行重現指令 | `python run_all.py` |
