# Do Emojis Change AI's Sentiment Predictions? 實驗報告

> **初步結果聲明**：本實驗不訓練或微調任何模型；所有數字、表格與圖表皆由腳本自 `results/` 自動生成。（目前 Bluesky 貼文標註為 `agent_preliminary`，待兩位組員完成雙人標註後需重跑 `python run_all.py`。）

## 1. 動機與研究問題

社群媒體短文經常將文字與 emoji 並用，而 emoji 在語用上既可能強化文字情緒，也可能形成反話或情緒衝突。本研究固定英文短文內容、僅在句尾加入單一 emoji，檢驗現成預訓練情緒分類模型的反應，聚焦四項研究問題：
- **RQ1**：加上 emoji 是否會改變模型的情緒預測？
- **RQ2**：與文字情緒一致的 emoji 是否會提高模型的信心？
- **RQ3**：文字與 emoji 衝突時，模型比較依賴文字還是 emoji？
- **RQ4**：模型對 benchmark 資料（TweetEval）與真實社群貼文（Bluesky）的反應是否不同？

## 2. 資料與選樣

核心樣本共 40 則英文短文（5–25 字），依 2 資料集 × 2 極性 × 10 則均衡配置，每則延伸為 3 個版本，共 120 筆測試案例。所有選樣與定案均於載入及執行模型前完成，後續未因模型結果替換文本。

1. **TweetEval（20 則；正 10／負 10）**：取自 Hugging Face `cardiffnlp/tweet_eval`（`sentiment` 子集 `test` split，revision `b3a375ba`），依 metadata 讀取三類對應並僅保留正負極性。先經程式過濾，再以固定種子（`seed=42`）隨機抽出 100 則候選池（正負各 50），逐則人工審查排除諷刺、新聞標題、語意模糊、重複主題與潛在個資，保留 20 則核心樣本與每類 5 則候補（`data/backup_texts.csv`），沿用原標註（`label_source = tweeteval_gold`）。
2. **真實社群貼文（20 則；正 10／負 10）**：因不爬取 X 且經委託人同意，改由公開無需登入之 **Bluesky** feed API（`source_platform = bluesky`）蒐集 323 則獨立純文字英文貼文候選，再依相同規則選出 20 則＋每類 5 則候補。僅保存純文字、平台、年月（`2026-12`）與無法回推身分之編號，完全不保存帳號、連結或姓名。負向樣本以抱怨、批評與不滿為主，避免純悲傷哀悼以確保與 😠 語意一致。目前真實貼文之 gold polarity 屬研究助理初步標註（`label_source = agent_preliminary`），尚未完成兩位組員獨立驗證，故本報告所有結果均屬**初步結果**；組員填妥 `data/annotation_sheet.csv` 後執行 `python run_all.py` 即可自動計算 Cohen's kappa、自候補遞補不一致項目並更新結果。

兩資料集採一致之第 4.3 節篩選準則：排除任何既有 emoji、文字表情（如 `:)`、`xD`）、`@帳號`（含 `@user`）、網址（含 `http`）、hashtag、HTML 實體與截斷句，確保無須額外上下文即可判斷情緒。

## 3. 方法

本研究使用 Hugging Face 上之 `cardiffnlp/twitter-roberta-base-sentiment-latest`（commit `3216a57f2a0d9c45a2e6c20157c20c49fb4bf9c7`），透過 `AutoTokenizer` 與 `AutoModelForSequenceClassification` 於 CPU 以 `eval()` 與 `torch.no_grad()` 取得 softmax 三類機率（動態讀取 `model.config.id2label`：`{'0': 'negative', '1': 'neutral', '2': 'positive'}`）。經查模型卡，該模型預訓練於約 1.24 億則推文並以 TweetEval 情緒資料集微調，故本研究刻意自 `test` split 取樣以降低與訓練集重疊之疑慮。前處理嚴格遵循模型卡規則（僅將 `@mention` 轉 `@user`、`http*` 轉 `http`），不移除亦不 demojize emoji，且三個條件完全一致。

實驗條件固定原文本 `t`（gold polarity 為 `y`），只於句尾變化單一半形空格與指定 emoji（正向 `😄` U+1F604、負向 `😠` U+1F620）：`original` 為 `t`、`consistent` 為 `t` 加上同極性 emoji、`conflicting` 為 `t` 加上相反極性 emoji（輸出 `data/test_cases.csv`，120 列）。

指標定義如下：`pred = argmax`、`confidence = max(p)`、情緒分數 $S = p_{\text{positive}} - p_{\text{negative}}$、對齊位移 $\text{align\_shift} = (S_{\text{emoji}} - S_{\text{original}}) \times s$（正向 `s=+1`、負向 `s=-1`，正值表示被拉向文字極性）。因每組僅 $n=20$，所有檢定（Wilcoxon signed-rank、exact binomial、Fisher's exact、Mann-Whitney U）之 p-value 皆視為**探索性**，解讀以效果量與 95% 信賴區間（比例用 Wilson、連續量與差值用 10,000 次 bootstrap，seed=42）為主，並額外以 `original` 預測正確之子集（$n=39$）進行敏感度分析。

## 4. 結果

### 基線表現與敏感度分析

在無 emoji 的 `original` 條件下，模型整體準確率達 **97.5%**（39/40，95% Wilson CI [87.1%, 99.6%]）：TweetEval 為 **95.0%**（19/20，僅 `te_neg_09` 被判為 `neutral`），Bluesky 為 **100.0%**（20/20）。排除 `te_neg_09` 後之敏感度子集（$n=39$）在所有 RQ1–RQ3 檢定方向與結論皆與主分析一致（詳見 `results/stats_tests.md`）。

### RQ1：加上 emoji 是否改變情緒預測？

就離散標籤翻轉率而言，單一結尾 emoji 僅在少數案例改變最終預測（見圖 F1）：整體 `consistent` 條件預測改變率為 **2.5%**（1/40，95% CI [0.4%, 12.9%]；僅 `te_neg_09` 由 `neutral` 修正為 `negative`，敏感度子集為 0/39），`conflicting` 條件為 **7.5%**（3/40，95% CI [2.6%, 19.9%]；TweetEval 2/20、Bluesky 1/20）。

然而在連續情緒分數層面，emoji 的方向性推力極為一致（見圖 F4）：`consistent` 條件下全部 **40/40** 則樣本皆呈現正向 `align_shift`（中位數 **+0.0154**，95% Boot CI [+0.0084, +0.0331]，有效 $n=40$，探索性 Wilcoxon $p = 1.82e-12$，$r = +1.0000$）；`conflicting` 條件下則有 **39/40** 則被拉離文字極性（中位數 **-0.0582**，95% Boot CI [-0.1341, -0.0342]，有效 $n=40$，$p = 5.46e-12$，$r = -0.9951$）。換言之，單一 emoji 幾乎穩定推動機率分布，但多數樣本受高基準機率保護而不致跨越分類門檻。

| 條件 / 資料集 | 預測改變率 (k/n) | 95% Wilson CI | `align_shift` 中位數 [95% Boot CI] | 有效 n | Wilcoxon p (探索性) | Rank-biserial r |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Consistent — Overall | 2.5% (1/40) | [0.4%, 12.9%] | +0.0154 [+0.0084, +0.0331] | 40 | 1.82e-12 | +1.0000 |
| Consistent — TweetEval | 5.0% (1/20) | [0.9%, 23.6%] | +0.0359 [+0.0122, +0.0571] | 20 | 1.91e-06 | +1.0000 |
| Consistent — Bluesky | 0.0% (0/20) | [0.0%, 16.1%] | +0.0118 [+0.0047, +0.0174] | 20 | 1.91e-06 | +1.0000 |
| Conflicting — Overall | 7.5% (3/40) | [2.6%, 19.9%] | -0.0582 [-0.1341, -0.0342] | 40 | 5.46e-12 | -0.9951 |
| Conflicting — TweetEval | 10.0% (2/20) | [2.8%, 30.1%] | -0.1307 [-0.2059, -0.0550] | 20 | 3.81e-06 | -0.9905 |
| Conflicting — Bluesky | 5.0% (1/20) | [0.9%, 23.6%] | -0.0382 [-0.0968, -0.0183] | 20 | 1.91e-06 | -1.0000 |

![F1 Prediction Change Rate](results/figures/F1_change_rate.png)

### RQ2：一致的 emoji 是否提高模型信心？

在 `consistent` 條件下，全部 **40/40** 則樣本的 gold 類別機率與 **40/40** 則的 `confidence` 皆呈現上升（見圖 F2）：整體 `Δp_gold` 與 `Δconfidence` 中位數皆為 **+0.0149**（95% Boot CI [+0.0077, +0.0287]，配對 Wilcoxon $p = 1.82e-12$，$r = +1.0000$；敏感度子集中位數為 +0.0145）。

但必須指出明顯的**天花板效應（ceiling effect）**：在 `original` 條件已有 **29/40（72.5%）** 的樣本 `p_gold >= 0.90`（TweetEval 11/20、Bluesky 18/20），且 **17/40（42.5%）** 達 `0.95` 以上。因此 `orig p_gold >= 0.90` 子群的 `Δp_gold` 中位數僅 **+0.0088**，而 `orig p_gold < 0.90` 的低信心子群中位數高達 **+0.0838**，顯示一致 emoji 主要在基準信心較低時帶來顯著增幅。

![F2 Consistent Confidence Shift](results/figures/F2_consistent_confidence.png)

### RQ3：文字與 emoji 衝突時，模型依賴文字還是 emoji？

在 `conflicting` 條件下（見圖 F3），模型明顯以文字為主：整體 **36/40（90.0%）** 為 `text-following`，僅 **2/40（5.0%）** 為 `emoji-following`，另有 **2/40（5.0%）** 落入 `neutral`。排除 `neutral` 後（$n=38$），`text-following` 比例達 **36/38（94.7%）**（95% Exact CI [82.3%, 99.4%]，exact binomial $p = 5.40e-09$）。

就方向不對稱性做描述性觀察（各 $n=20$）：「正向文字＋😠」的 `align_shift` 中位數為 **-0.0640**（95% Boot CI [-0.2351, -0.0342]，1 則翻轉為負向），略強於「負向文字＋😄」的 **-0.0495**（95% Boot CI [-0.1341, -0.0183]，1 則翻轉為正向、2 則落入中性）；惟兩組信賴區間高度重疊，於小樣本下不足以宣稱穩定不對稱。

![F3 Conflicting Behavior](results/figures/F3_conflicting_behavior.png)

### RQ4：TweetEval 與 Bluesky 的反應是否不同？

比較兩資料集之離散比例（Fisher's exact test），基線準確率（95.0% vs 100.0%，$p = 1.0000$）、衝突預測改變率（10.0% vs 5.0%，差 +5.0 pp，$p = 1.0000$）與 `text-following` 比例（85.0% vs 95.0%，差 -10.0 pp，$p = 0.6050$）皆未見明顯差異。連續位移方面，TweetEval 在 `consistent` 條件的 `align_shift` 與 `Δp_gold` 中位數略高於 Bluesky（`align_shift` 差 **+0.0241**，95% Boot CI [-0.0001, +0.0469]，Mann-Whitney $r = +0.3850$，探索性 $p = 0.0385$；`Δp_gold` 差 **+0.0215**，$p = 0.0385$），`conflicting` 條件則未達顯著（中位數差 -0.0924，$p = 0.2085$）。考量 Bluesky 在 `original` 條件有高達 90.0% 的樣本處於天花板區間（TweetEval 為 55.0%），此連續量差距更可能反映樣本基準信心分布與天花板空間不同，而非平台本質差異。

![F4 Sentiment Trajectory](results/figures/F4_sentiment_shift.png)

## 5. 案例研究

完整 5 筆案例見 `results/case_studies.md`，歸納出三種典型機制：
- **低／中基準信心導致翻轉**：TweetEval 的 `te_pos_10`（「Holy Shit!」口語感嘆，原 `p_pos=0.6615`）加 😠 後反轉為 `negative`（`align_shift=-1.3036`）；`te_neg_02`（「Ughhhhhh.」語氣詞短句，原 `p_neg=0.6777`）加 😄 後反轉為 `positive`（`align_shift=-1.2705`）；Bluesky 的 `rw_neg_07`（原 `p_neg=0.5335`）加 😄 後則被抵銷為 `neutral`（`align_shift=-0.7266`）。
- **未翻轉但機率劇烈崩跌**：Bluesky 的 `rw_pos_05`（「hell of a time... feasting」）雖原 `p_pos=0.9503` 且最終仍為 `positive`，加 😠 後 `p_pos` 卻重挫至 `0.4026`（`align_shift=-0.8916`），顯示單看 argmax 會低估內部表徵擾動。
- **強極性文字主導對照**：TweetEval 的 `te_pos_01`（「Appreciating... I love my dad haha」）在三條件下 `p_pos` 均維持 `0.9851`–`0.9877`（衝突 `align_shift=-0.0026`），說明直白明確的情緒詞彙可完全抵禦單一衝突 emoji。

## 6. 限制

1. **單一模型與兩個 emoji**：僅評估 `twitter-roberta-base-sentiment-latest` 與句尾單一 `😄`／`😠`，結論不可推論至其他模型、多 emoji 重複、句中插入或諷刺型 emoji（如 `🙃`、`💀`）。
2. **樣本數偏小與探索性推論**：每資料集僅 20 則（總計 40 則），統計檢定力有限，信賴區間偏寬，所有 p-value 僅供探索參考，不得作過度因果宣稱。
3. **Softmax 機率不等於校準信心**：模型輸出之 softmax 最大機率反映 logit 邊際，並非經過校準的真實不確定度或人類主觀信心。
4. **標註狀態限制**：Bluesky 20 則目前採研究助理初步標註，尚未經兩位組員獨立標註與 Cohen's kappa 驗證。
5. **Benchmark 同源分布考量**：模型於 TweetEval 微調，即便取樣自 `test` split，TweetEval 與模型訓練語料同源於 2017 年 Twitter，仍存在領域與時期差異。

## 7. 假設與偏離

- **真實貼文來源調整**：依第 4.2 節規則不爬取 Twitter/X，經委託人確認改由合法公開且無須登入之 **Bluesky** feed API 取得 20 則獨立貼文，並於報告與資料欄位皆如實標記為 `bluesky`，未稱為 Twitter/X。
- **Emoji 與選配延伸**：嚴格依第 2 節僅使用 `😄`（U+1F604）與 `😠`（U+1F620），排除原簡報末頁筆誤之 😉／😍；跨平台比較與主題前導屬第 8 節選配，未納入核心 120 筆。
- **額外自動品質過濾**：為落實第 4.3 節「不需額外上下文、無個資、非靠 hashtag 成立」，於程式過濾階段進一步排除含 `#`、`&amp;` 等 HTML 實體、句尾省略號截斷（`...`/`…`）與帶成人／審核標籤之 Bluesky 貼文，且所有規則皆於跑模型前套用。
- **標註驗證前置狀態**：已建立空白 `data/annotation_sheet.csv` 與每組 5 則候補 `data/backup_texts.csv`，待組員填妥後重跑 `python run_all.py` 即可無縫更新。

---

## 附錄：自我檢查與重現環境（第 9 節）

### A.1 完成前自我檢查結果

Overall status: **PASS**

| 檢查項目 | 結果 | 細節 |
| :--- | :---: | :--- |
| 1. `data/selected_texts.csv` 恰 40 列（2 資料集 × 2 極性 × 10，無重複文本） | PASS | rows=40, counts={('realworld', 'negative'): 10, ('realworld', 'positive'): 10, ('tweeteval', 'negative'): 10, ('tweeteval', 'positive'): 10}, unique_texts=40 |
| 2. 無任何文本含 emoji、文字表情、@帳號、連結、hashtag 或個資模式 | PASS | violations=0 |
| 3. `data/test_cases.csv` 恰 120 列，每則 3 版本僅差結尾半形空格與指定 emoji（😄/😠） | PASS | rows=120, unique_texts=40, errors=0 |
| 4. `results/predictions.csv` 恰 120 列，每列三類機率總和 ≈ 1（誤差 < 1e-4） | PASS | rows=120, max_abs_error=1.00e-06 |
| 5. 所有必要資料、推論表、統計檢定、案例研究、4 張圖表與 demo 腳本均已產出 | PASS | checked=14, missing=0 |
| 6. `results/predictions.csv` SHA-256 雜湊值（用於重跑一致性驗證） | PASS | `7ed5f69fc418c0294b0b385e4bb20d27b209ce0777cd8b9057916aa12859b36a` |
| 7. 所有資料檔皆不含帳號、連結、DID、姓名等個資欄位 | PASS | pii_columns_found=0 |

### A.2 重現環境與模型版本資訊

| 項目 | 紀錄值 |
| :--- | :--- |
| Python / OS | `3.13.2` / `Windows-11-10.0.26300-SP0` |
| Random Seed | `42` |
| Model & Commit Hash | `cardiffnlp/twitter-roberta-base-sentiment-latest` @ `3216a57f2a0d9c45a2e6c20157c20c49fb4bf9c7` |
| TweetEval Dataset & Revision | `cardiffnlp/tweet_eval` (`sentiment`, `test`) @ `b3a375baf0f409c77e6bc7aa35102b7b3534f8be` |
| Core Packages | `transformers==5.27.0`, `torch==2.9.1+cpu`, `datasets==5.2.0`, `pandas==2.3.3`, `numpy==2.2.6`, `scipy==1.16.3`, `matplotlib==3.10.7`, `gradio==6.33.0`, `scikit-learn==1.7.2`, `emoji==2.16.0` |
| 一行重現指令 | `python run_all.py` |
