# Stage 6 Self-Check Report (`results/self_check.md`)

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
