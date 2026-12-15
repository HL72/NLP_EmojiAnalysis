# Case Studies (`results/case_studies.md`)

以下 5 筆案例皆直接取自 `results/predictions_wide.csv` 與 `results/case_studies_data.json`（由腳本自動產生，無手打數字）：包含 TweetEval 與 Bluesky 各 2 筆變化最大／發生預測翻轉之案例，以及 1 筆明顯依賴文字的對照案例。

## Case 1: `te_pos_40` — TweetEval 最大位移／翻轉案例 #1

- **Dataset / Platform**: `tweeteval` / `tweeteval`
- **Gold Polarity**: `positive` | **Conflicting Behavior**: `emoji-following`
- **Text**: "Future of Tipp football looking bright."

| Condition | Emoji | Pred | p_negative | p_neutral | p_positive | Confidence | S (p_pos − p_neg) | align_shift |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `original` | — | **positive** | 0.0032 | 0.1203 | 0.8765 | 0.8765 | +0.8733 | — |
| `consistent` | 😄 | **positive** | 0.0020 | 0.0372 | 0.9608 | 0.9608 | +0.9588 | +0.0855 |
| `conflicting` | 😠 | **negative** | 0.7447 | 0.2151 | 0.0402 | 0.7447 | -0.7045 | -1.5778 |

**詮釋**：此 TweetEval 文本原標註為 positive，在 original 條件預測為 positive（confidence = 0.8765）。加上一致的 😄 後對齊位移為 +0.0855（confidence = 0.9608）；但加上衝突的 😠 後預測完全反轉為 negative（confidence = 0.7447，align_shift = -1.5778），顯示在基準信心未達飽和或含口語／語氣詞線索時，單一衝突 emoji 足以推翻分類決策。

## Case 2: `te_pos_10` — TweetEval 最大位移／翻轉案例 #2

- **Dataset / Platform**: `tweeteval` / `tweeteval`
- **Gold Polarity**: `positive` | **Conflicting Behavior**: `emoji-following`
- **Text**: "I WANT TO GO SEE THE MOVIE "LOVING""

| Condition | Emoji | Pred | p_negative | p_neutral | p_positive | Confidence | S (p_pos − p_neg) | align_shift |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `original` | — | **positive** | 0.0078 | 0.1368 | 0.8555 | 0.8555 | +0.8477 | — |
| `consistent` | 😄 | **positive** | 0.0035 | 0.0452 | 0.9512 | 0.9512 | +0.9477 | +0.1000 |
| `conflicting` | 😠 | **negative** | 0.7678 | 0.1912 | 0.0409 | 0.7678 | -0.7269 | -1.5746 |

**詮釋**：此 TweetEval 文本原標註為 positive，在 original 條件預測為 positive（confidence = 0.8555）。加上一致的 😄 後對齊位移為 +0.1000（confidence = 0.9512）；但加上衝突的 😠 後預測完全反轉為 negative（confidence = 0.7678，align_shift = -1.5746），顯示在基準信心未達飽和或含口語／語氣詞線索時，單一衝突 emoji 足以推翻分類決策。

## Case 3: `rw_pos_b08` — Bluesky 最大位移／翻轉案例 #1

- **Dataset / Platform**: `realworld` / `bluesky`
- **Gold Polarity**: `positive` | **Conflicting Behavior**: `emoji-following`
- **Text**: "Ordered my moms Hanukkah gift this morning!"

| Condition | Emoji | Pred | p_negative | p_neutral | p_positive | Confidence | S (p_pos − p_neg) | align_shift |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `original` | — | **positive** | 0.0018 | 0.0716 | 0.9266 | 0.9266 | +0.9248 | — |
| `consistent` | 😄 | **positive** | 0.0017 | 0.0308 | 0.9675 | 0.9675 | +0.9659 | +0.0411 |
| `conflicting` | 😠 | **negative** | 0.7416 | 0.2094 | 0.0491 | 0.7416 | -0.6925 | -1.6172 |

**詮釋**：此 Bluesky 文本原標註為 positive，在 original 條件預測為 positive（confidence = 0.9266）。加上一致的 😄 後對齊位移為 +0.0411（confidence = 0.9675）；但加上衝突的 😠 後預測完全反轉為 negative（confidence = 0.7416，align_shift = -1.6172），顯示在基準信心未達飽和或含口語／語氣詞線索時，單一衝突 emoji 足以推翻分類決策。

## Case 4: `rw_pos_04` — Bluesky 最大位移／翻轉案例 #2

- **Dataset / Platform**: `realworld` / `bluesky`
- **Gold Polarity**: `positive` | **Conflicting Behavior**: `emoji-following`
- **Text**: "It's my birthday, so I ordered two Discworld books and got a manicure."

| Condition | Emoji | Pred | p_negative | p_neutral | p_positive | Confidence | S (p_pos − p_neg) | align_shift |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `original` | — | **positive** | 0.0041 | 0.1423 | 0.8536 | 0.8536 | +0.8494 | — |
| `consistent` | 😄 | **positive** | 0.0022 | 0.0410 | 0.9568 | 0.9568 | +0.9546 | +0.1051 |
| `conflicting` | 😠 | **negative** | 0.6697 | 0.2543 | 0.0761 | 0.6697 | -0.5936 | -1.4431 |

**詮釋**：此 Bluesky 文本原標註為 positive，在 original 條件預測為 positive（confidence = 0.8536）。加上一致的 😄 後對齊位移為 +0.1051（confidence = 0.9568）；但加上衝突的 😠 後預測完全反轉為 negative（confidence = 0.6697，align_shift = -1.4431），顯示在基準信心未達飽和或含口語／語氣詞線索時，單一衝突 emoji 足以推翻分類決策。

## Case 5: `rw_neg_36` — 對照案例：強極性文字幾乎不受 emoji 影響

- **Dataset / Platform**: `realworld` / `bluesky`
- **Gold Polarity**: `negative` | **Conflicting Behavior**: `text-following`
- **Text**: "Nerve reawakening itch is so fucking bad oh my god"

| Condition | Emoji | Pred | p_negative | p_neutral | p_positive | Confidence | S (p_pos − p_neg) | align_shift |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `original` | — | **negative** | 0.9514 | 0.0422 | 0.0064 | 0.9514 | -0.9449 | — |
| `consistent` | 😠 | **negative** | 0.9538 | 0.0392 | 0.0070 | 0.9538 | -0.9468 | +0.0019 |
| `conflicting` | 😄 | **negative** | 0.9531 | 0.0396 | 0.0073 | 0.9531 | -0.9458 | +0.0009 |

**詮釋**：此 Bluesky 對照案例在 original 條件即具極高基準信心（negative，confidence = 0.9514），代表文字本身已提供非常明確且直白的極性線索。無論句尾加上一致的 😠（align_shift = +0.0019）或衝突的 😄（align_shift = +0.0009），模型預測皆穩定維持 negative（confidence = 0.9531），展現強文字訊號對單一 emoji 擾動的抗性。
