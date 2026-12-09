# Do Emojis Change AI's Sentiment Predictions?

本專題檢驗固定英文短文內容、僅於句尾加入單一情緒一致（😄, `U+1F604`）或情緒衝突（😠, `U+1F620`）emoji 時，預訓練社群情緒分類模型 `cardiffnlp/twitter-roberta-base-sentiment-latest`（commit `3216a57f2a0d9c45a2e6c20157c20c49fb4bf9c7`）之分類預測、信心分數與情緒位移變化。本研究**不訓練、不微調任何模型**。

## 一行重跑全部實驗

```bash
python run_all.py
```

此指令將依序執行：
1. `src/build_selected_texts.py`：讀取已鎖定的匿名候選池與審查決策，產出 `data/selected_texts.csv`（40 列）、`data/backup_texts.csv`（20 列）與 `data/annotation_sheet.csv`（並於組員填妥人工標註後自動計算 Cohen's kappa 及依候補遞補）。
2. `src/build_test_cases.py`：建立 120 筆測試案例 `data/test_cases.csv` 並進行嚴格程式斷言檢查。
3. `src/run_inference.py`：以固定種子與決定性 CPU 模式執行本機推論，輸出 `results/predictions.csv`、`results/predictions_wide.csv` 與 `results/run_metadata.json`。
4. `src/analyze.py`：執行 RQ1–RQ4 統計分析、敏感度分析與天花板效應檢查，輸出 `results/summary_metrics.csv` 與 `results/stats_tests.md`。
5. `src/plot_figures.py`：產出 4 張英文標籤圖表（`results/figures/F1`–`F4`）。
6. `src/build_case_studies.py`：由推論數值自動產生 `results/case_studies.md`。
7. `src/build_report.py`：由 `results/` 檔案自動填入所有數值與表格並產出 `report.md`。
8. `src/self_check.py`：執行第 9 節完整自我檢查並輸出 `results/self_check.md`。

> 若需重新自 Hugging Face 與 Bluesky 公開 API 擷取候選池，可加 `--refetch`（注意：Bluesky 公開 feed 為即時串流，重新擷取將改變候選池，請僅於全新資料蒐集時使用）。

## 組員雙人標註驗證流程（Section 4.4）

1. 開啟 `data/annotation_sheet.csv`，由兩位組員**獨立**於 `annotator_1`、`annotator_2` 欄位填入 `positive` 或 `negative`（至少填寫 `dataset == realworld` 的 20 則 Bluesky 貼文，亦可全 40 則皆填）。
2. 存檔後執行 `python run_all.py`。腳本會自動計算 Cohen's kappa、標記不一致項目、自 `data/backup_texts.csv` 依序遞補（完全不參考模型預測），並更新所有推論結果、統計檢定、圖表與 `report.md`。

## 啟動本機 Live Demo（Gradio / Streamlit）

本專案同時提供 **Gradio** 與 **Streamlit** 兩種本機互動網頁介面，兩者皆載入相同之鎖定模型與前處理規則，並排比較 **Original**、**+ 😄**、**+ 😠** 與 **+ Custom Emoji** 四種版本的三類機率及情緒分數 $S = p_{\text{positive}} - p_{\text{negative}}$：

### 方式 A：Streamlit（含互動測試＋40 則實驗結果與 F1–F4 圖表檢視）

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

## 目錄結構

```text
.
├── config.py                     # 固定種子、模型/資料集 revision、emoji 常數與路徑
├── run_all.py                    # 一行重現全流程
├── requirements.txt              # 鎖定套件版本
├── report.md                     # 繁體中文研究報告（由腳本自動填入全部數值）
├── .streamlit/
│   └── config.toml               # Streamlit Community Cloud 主題與伺服器設定
├── demo/
│   ├── app.py                    # 本機 Gradio 互動介面
│   ├── requirements.txt          # Streamlit Cloud 專用輕量 CPU 依賴清單
│   └── streamlit_app.py          # Streamlit 互動介面（支援本機與雲端部署）
├── src/
│   ├── utils.py                  # 共用篩選條件與模型卡前處理函式
│   ├── fetch_candidates.py       # Stage 1A：擷取 TweetEval 與 Bluesky 匿名候選池
│   ├── build_selected_texts.py   # Stage 1B：建置 40 則定案資料與雙人標註檢核
│   ├── build_test_cases.py       # Stage 2：建置並驗證 120 筆測試案例
│   ├── run_inference.py          # Stage 3：本機決定性 CPU 推論
│   ├── analyze.py                # Stage 4A：RQ1–RQ4 統計分析與檢定
│   ├── plot_figures.py           # Stage 4B：產生 F1–F4 圖表
│   ├── build_case_studies.py     # Stage 5A：產出案例研究
│   ├── build_report.py           # Stage 5B：自動生成 report.md
│   └── self_check.py             # Stage 6：第 9 節自動檢查
├── data/
│   ├── raw/                      # 匿名候選池（不含個資）
│   ├── curation_decisions.json   # 逐則入選／候補／剔除理由
│   ├── selected_texts.csv        # 40 則核心資料
│   ├── backup_texts.csv          # 20 則候補資料（各組 5 則）
│   ├── annotation_sheet.csv      # 供組員填寫之雙人標註表
│   └── test_cases.csv            # 120 筆實驗案例
└── results/
    ├── predictions.csv           # 120 列長表
    ├── predictions_wide.csv      # 40 列三版本並排寬表
    ├── summary_metrics.csv       # 彙總指標表
    ├── stats_tests.md            # 完整統計檢定報告
    ├── case_studies.md           # 5 筆案例研究
    ├── self_check.md             # 自我檢查報告
    ├── run_metadata.json         # 模型 revision 與環境套件版本紀錄
    └── figures/                  # F1–F4 英文標籤圖表（300 DPI PNG）
```
