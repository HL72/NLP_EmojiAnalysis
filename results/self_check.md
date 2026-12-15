# Stage 6 Self-Check Report (`results/self_check.md`)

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
