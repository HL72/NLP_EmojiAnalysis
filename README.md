# Do Emojis Change AI's Sentiment Predictions?

本專題檢驗固定英文短文內容、僅於句尾加入單一情緒一致（😄, `U+1F604`）或情緒衝突（😠, `U+1F620`）emoji 時，預訓練社群情緒分類模型 `cardiffnlp/twitter-roberta-base-sentiment-latest`（commit `3216a57f2a0d9c45a2e6c20157c20c49fb4bf9c7`）之分類預測、信心分數與情緒位移變化。本研究**不訓練、不微調任何模型**。

## 一行重跑全部實驗

```bash
python run_all.py
```

此指令將依序執行：
1. `src/build_selected_texts.py`：讀取已鎖定的匿名候選池與審查決策，產出 `data/selected_texts.csv`（200 列：TweetEval 100 ＋ Bluesky 100）、`data/backup_texts.csv`（剩餘可用候補）與僅含 Bluesky 145 則之盲測標註表 `data/annotation_sheet.csv`（自動計算三類與二元 Cohen's kappa 並篩選具共識之正負各 50 則）。
2. `src/build_test_cases.py`：建立 600 筆測試案例 `data/test_cases.csv` 並進行嚴格程式斷言檢查。
3. `src/run_inference.py`：以固定種子與決定性 CPU 模式執行本機推論，輸出 `results/predictions.csv`、`results/predictions_wide.csv` 與 `results/run_metadata.json`。
4. `src/analyze.py`：執行 RQ1–RQ4 統計分析、敏感度分析與天花板效應檢查，輸出 `results/summary_metrics.csv` 與 `results/stats_tests.md`。
5. `src/plot_figures.py`：產出 4 張英文標籤圖表（`results/figures/F1`–`F4`）。
6. `src/build_case_studies.py`：由推論數值自動產生 `results/case_studies.md`。
7. `src/build_report.py`：由 `results/` 檔案自動填入所有數值與表格並產出 `report.md`。
8. `src/self_check.py`：執行第 9 節完整自我檢查並輸出 `results/self_check.md`。

> 若需重新自 Hugging Face 與 Bluesky 公開 API 擷取候選池，可加 `--refetch`（注意：Bluesky 公開 feed 為即時串流，重新擷取將改變候選池，請僅於全新資料蒐集時使用）。

## 組員雙人標註驗證流程（僅標註 Bluesky）

TweetEval 100 則沿用基準原標籤（`tweeteval_gold`），**不需人工重標**。四位組員可直接使用 Streamlit 的 **「Bluesky 資料標註」**分頁完成獨立雙人盲測標註：

- **分工配置（共 145 則隨機打亂之 Bluesky 貼文，含首輪 130 則＋補標 15 則，已隱藏初步極性與模型預測；已完成雙人標註，三類 kappa = 0.8067、二元 kappa = 0.9496）**：
  - **組員 A**：標註整份 Bluesky **第 1–145 則（145 則）** → 對應 `annotator_1`
  - **組員 B**：標註 **第 1–20 則（20 則）** → 對應 `annotator_2`
  - **組員 C**：標註 **第 21–40 則（20 則）** → 對應 `annotator_2`
  - **組員 D**：標註 **第 41–145 則（105 則）** → 對應 `annotator_2`
- **三種標籤**：
  - `positive`：明確正向
  - `negative`：明確負向（抱怨／批評／不滿）
  - `exclude`：中性、諷刺、語意不清或無法判斷
- **自動回傳與合併**：組員點擊「暫存進度並回傳」或「確認完成並正式回傳」後，系統會先將個人結果寫入獨立檔案 `data/annotations/member_<A|B|C|D>.csv`（避免多人同時送出互相覆蓋），再自動合併更新 `data/annotation_sheet.csv`（並提供個人 CSV 備份下載）。
- **重跑全流程**：四位組員回傳完成後（若透過 Streamlit Cloud 回傳至 GitHub，請先 `git pull` 同步最新 `data/annotation_sheet.csv`），執行 `python run_all.py` 即可自動計算三類與二元 Cohen's kappa、篩選共識正負各 50 則，並更新全套推論、統計、圖表與 `report.md`。

## 啟動本機 Live Demo（Gradio / Streamlit）

本專案同時提供 **Gradio** 與 **Streamlit** 兩種本機互動網頁介面，兩者皆載入相同之鎖定模型與前處理規則，並排比較 **Original**、**+ 😄**、**+ 😠** 與 **+ Custom Emoji** 四種版本的三類機率及情緒分數 $S = p_{\text{positive}} - p_{\text{negative}}$：

### 方式 A：Streamlit（含 Live Demo、Study Results & Figures 與 Bluesky 資料標註三分頁）

```bash
streamlit run demo/streamlit_app.py
```

啟動後於瀏覽器開啟 `http://localhost:8501`。

### 方式 B：Gradio

```bash
python demo/app.py
```

啟動後於瀏覽器開啟 `http://127.0.0.1:7860`。

## 公開部署至 Streamlit Community Cloud（經由 GitHub）

> GitHub Pages 僅支援靜態網頁，無法執行 Python／PyTorch 推論；請透過 **GitHub＋Streamlit Community Cloud** 免費公開部署：

1. 在 GitHub 建立一個公開儲存庫（例如 `nlp-emoji-sentiment-study`），將本專案推送至 `main` 分支：
   ```bash
   git remote add origin https://github.com/<你的帳號>/<你的儲存庫名稱>.git
   git push -u origin main
   ```
2. 前往 [share.streamlit.io](https://share.streamlit.io) 並以 GitHub 帳號登入。
3. 點擊 **Create app** → **Deploy a public app from GitHub**：
   - **Repository**：選擇剛建立的儲存庫
   - **Branch**：`main`
   - **Main file path**：`demo/streamlit_app.py`
4. 點擊 **Deploy!**。Streamlit Community Cloud 會自動優先讀取 `demo/requirements.txt`（輕量 CPU 版 PyTorch，避免 CUDA 套件超量）與 `.streamlit/config.toml`，建置完成後即產生公開網址 `https://<app-name>.streamlit.app`。
5. **啟用組員標註自動寫回 GitHub（重要）**：
   - 於 GitHub **Settings → Developer settings → Personal access tokens → Fine-grained tokens** 建立 Token，僅授權此儲存庫（`HL72/NLP_EmojiAnalysis`）的 **Contents: Read and write** 權限。
   - 進入 Streamlit Community Cloud 該 App 的 **Settings → Secrets**，貼上以下內容（範本見 `.streamlit/secrets.toml.example`）：
     ```toml
     [github]
     token = "github_pat_你的Token"
     repo = "HL72/NLP_EmojiAnalysis"
     branch = "main"
     ```
   - 儲存後，組員於「Bluesky 資料標註」分頁按下回傳即會自動 commit 至 `data/annotations/member_<X>.csv` 與 `data/annotation_sheet.csv`。

## 目錄結構

```text
.
├── config.py                     # 固定種子、模型/資料集 revision、emoji 常數與路徑
├── run_all.py                    # 一行重現全流程
├── requirements.txt              # 鎖定套件版本
├── report.md                     # 繁體中文研究報告（由腳本自動填入全部數值）
├── .streamlit/
│   ├── config.toml               # Streamlit Community Cloud 主題與伺服器設定
│   └── secrets.toml.example      # GitHub 自動回傳 Token 設定範本
├── demo/
│   ├── app.py                    # 本機 Gradio 互動介面
│   ├── requirements.txt          # Streamlit Cloud 專用輕量 CPU 依賴清單
│   ├── streamlit_app.py          # Streamlit 互動介面（Live Demo / Results / Bluesky 資料標註）
│   ├── annotate_page.py          # Bluesky 四位組員單題盲測標註分頁
│   └── annotation_storage.py     # 分工切分、GitHub API 同步與自動合併邏輯
├── src/
│   ├── utils.py                  # 共用篩選條件與模型卡前處理函式
│   ├── fetch_candidates.py       # Stage 1A：擷取 TweetEval 與 Bluesky 匿名候選池
│   ├── build_selected_texts.py   # Stage 1B：建置 200 則定案資料與雙人標註檢核
│   ├── build_test_cases.py       # Stage 2：建置並驗證 600 筆測試案例
│   ├── run_inference.py          # Stage 3：本機決定性 CPU 推論
│   ├── analyze.py                # Stage 4A：RQ1–RQ4 統計分析與檢定
│   ├── plot_figures.py           # Stage 4B：產生 F1–F4 圖表
│   ├── build_case_studies.py     # Stage 5A：產出案例研究
│   ├── build_report.py           # Stage 5B：自動生成 report.md
│   └── self_check.py             # Stage 6：第 9 節自動檢查
├── data/
│   ├── raw/                      # 匿名候選池（不含個資）
│   ├── annotations/              # 四位組員各自獨立之標註紀錄（A/B/C/D）
│   ├── curation_decisions.json   # 逐則入選／候補／剔除理由
│   ├── selected_texts.csv        # 200 則核心資料（2 資料集 × 2 極性 × 50）
│   ├── backup_texts.csv          # 剩餘可用候補資料（36 列）
│   ├── annotation_sheet.csv      # 145 則 Bluesky 雙人盲測標註表（已完成驗證）
│   └── test_cases.csv            # 600 筆實驗案例
└── results/
    ├── predictions.csv           # 600 列長表
    ├── predictions_wide.csv      # 200 列三版本並排寬表
    ├── annotation_agreement.json # Bluesky 雙人標註一致性統計（Cohen's kappa）
    ├── summary_metrics.csv       # 彙總指標表
    ├── stats_tests.md            # 完整統計檢定報告
    ├── case_studies.md           # 5 筆案例研究
    ├── self_check.md             # 自我檢查報告
    ├── run_metadata.json         # 模型 revision 與環境套件版本紀錄
    └── figures/                  # F1–F4 英文標籤圖表（300 DPI PNG）
```
