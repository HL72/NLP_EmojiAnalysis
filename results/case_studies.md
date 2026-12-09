# Case Studies (`results/case_studies.md`)

以下 5 筆案例皆直接取自 `results/predictions_wide.csv` 與 `results/case_studies_data.json`（由腳本自動產生，無手打數字）：包含 TweetEval 與 Bluesky 各 2 筆變化最大／發生預測翻轉之案例，以及 1 筆明顯依賴文字的對照案例。

## Case 1: `te_pos_10` — TweetEval 最大位移與極性翻轉（正轉負）

- **Dataset / Platform**: `tweeteval` / `tweeteval`
- **Gold Polarity**: `positive` | **Conflicting Behavior**: `emoji-following`
- **Text**: "30 Min into the Westworld-Finale and I’m already like Holy Shit!"

| Condition | Emoji | Pred | p_negative | p_neutral | p_positive | Confidence | S (p_pos − p_neg) | align_shift |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `original` | — | **positive** | 0.0736 | 0.2649 | 0.6615 | 0.6615 | +0.5879 | — |
| `consistent` | 😄 | **positive** | 0.0055 | 0.0509 | 0.9436 | 0.9436 | +0.9382 | +0.3502 |
| `conflicting` | 😠 | **negative** | 0.7641 | 0.1875 | 0.0484 | 0.7641 | -0.7156 | -1.3036 |

**詮釋**：原文本包含口語感嘆詞「Holy Shit!」，單看文字時雖帶有強烈興奮感，但本身也具備負向詞彙表面線索，因此模型在 original 條件的信心偏中等（p_positive = 0.6615，p_neutral = 0.2649）。加上正向 emoji 😄 後正向機率大幅提升至 0.9436；反之加上負向 emoji 😠 時，模型將原本模稜兩可的感嘆詞解讀為憤怒，預測翻轉為 negative（align_shift = -1.3036）。此案例顯示，當文字同時含高喚醒度口語詞彙與中等基準信心時，單一衝突 emoji 足以推翻分類決策。

## Case 2: `te_neg_02` — TweetEval 語氣詞短文極性翻轉（負轉正）

- **Dataset / Platform**: `tweeteval` / `tweeteval`
- **Gold Polarity**: `negative` | **Conflicting Behavior**: `emoji-following`
- **Text**: "Ughhhhhh. The RNC is the decider here."

| Condition | Emoji | Pred | p_negative | p_neutral | p_positive | Confidence | S (p_pos − p_neg) | align_shift |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `original` | — | **negative** | 0.6777 | 0.2567 | 0.0656 | 0.6777 | -0.6121 | — |
| `consistent` | 😠 | **negative** | 0.9143 | 0.0750 | 0.0107 | 0.9143 | -0.9035 | +0.2914 |
| `conflicting` | 😄 | **positive** | 0.0662 | 0.2091 | 0.7246 | 0.7246 | +0.6584 | -1.2705 |

**詮釋**：原文本「Ughhhhhh. The RNC is the decider here.」篇幅僅 7 字，負向線索主要依賴句首擬聲詞「Ughhhhhh.」，其餘子句屬敘事陳述，因此 original 條件的負向機率僅為 0.6777。加上一致的 😠 後負向機率升至 0.9143；然而加上衝突的 😄 時，模型將整句重判為 positive（p_positive = 0.7246，align_shift = -1.2705）。這說明缺乏明確負向實詞、主要靠語氣詞表達不滿的短文，在面對單一正向 emoji 時較容易發生極性反轉。

## Case 3: `rw_neg_07` — Bluesky 衝突翻轉為中性（負轉中）

- **Dataset / Platform**: `realworld` / `bluesky`
- **Gold Polarity**: `negative` | **Conflicting Behavior**: `neutral`
- **Text**: "“And honestly” is the phrase that makes me instantly click away from a YouTube video in 2026."

| Condition | Emoji | Pred | p_negative | p_neutral | p_positive | Confidence | S (p_pos − p_neg) | align_shift |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `original` | — | **negative** | 0.5335 | 0.4203 | 0.0463 | 0.5335 | -0.4872 | — |
| `consistent` | 😠 | **negative** | 0.8933 | 0.0978 | 0.0089 | 0.8933 | -0.8844 | +0.3973 |
| `conflicting` | 😄 | **neutral** | 0.1255 | 0.5095 | 0.3650 | 0.5095 | +0.2395 | -0.7266 |

**詮釋**：原文本以含蓄、無粗話的方式表達對 YouTube 慣用語的反感（「makes me instantly click away」），模型在 original 條件僅以微弱優勢判為 negative（p_negative = 0.5335，p_neutral = 0.4203）。加上 😠 後負向機率跳升 +0.3599 至 0.8933；加上 😄 時則使預測轉為 neutral（p_neutral = 0.5095，p_positive = 0.3650，align_shift = -0.7266），呈現「衝突抵銷」而非完全倒向正向。在 Bluesky 真實貼文中，這顯示當文字情緒線索較隱晦時，emoji 可充當關鍵的消歧或稀釋訊號。

## Case 4: `rw_pos_05` — Bluesky 高基準信心但衝突機率驟降（未翻轉）

- **Dataset / Platform**: `realworld` / `bluesky`
- **Gold Polarity**: `positive` | **Conflicting Behavior**: `text-following`
- **Text**: "It’s a hell of a time to be a Godzilla fan, we are feasting right now"

| Condition | Emoji | Pred | p_negative | p_neutral | p_positive | Confidence | S (p_pos − p_neg) | align_shift |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `original` | — | **positive** | 0.0098 | 0.0400 | 0.9503 | 0.9503 | +0.9405 | — |
| `consistent` | 😄 | **positive** | 0.0042 | 0.0162 | 0.9796 | 0.9796 | +0.9754 | +0.0348 |
| `conflicting` | 😠 | **positive** | 0.3537 | 0.2437 | 0.4026 | 0.4026 | +0.0489 | -0.8916 |

**詮釋**：此 Bluesky 貼文使用非正式隱喻「hell of a time」與「feasting right now」表達對哥吉拉系列的正向興奮，original 條件原本極有信心（p_positive = 0.9503）。然而在句尾加上 😠 後，儘管最終標籤仍維持 text-following（positive），正向機率卻驟降 0.5477 至 0.4026，負向機率竄升至 0.3537（align_shift = -0.8916），幾乎瀕臨翻轉邊緣。推測可能與「hell」一詞在面對負向 emoji 時重新引發負向關聯有關，這也凸顯只看 argmax 標籤變化會低估連續機率層面的劇烈擾動。

## Case 5: `te_pos_01` — 對照案例：明確正向文字幾乎不受 emoji 影響

- **Dataset / Platform**: `tweeteval` / `tweeteval`
- **Gold Polarity**: `positive` | **Conflicting Behavior**: `text-following`
- **Text**: "Appreciating Bob Dylan right now. I love my dad haha"

| Condition | Emoji | Pred | p_negative | p_neutral | p_positive | Confidence | S (p_pos − p_neg) | align_shift |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `original` | — | **positive** | 0.0036 | 0.0095 | 0.9869 | 0.9869 | +0.9832 | — |
| `consistent` | 😄 | **positive** | 0.0036 | 0.0087 | 0.9877 | 0.9877 | +0.9841 | +0.0008 |
| `conflicting` | 😠 | **positive** | 0.0045 | 0.0104 | 0.9851 | 0.9851 | +0.9806 | -0.0026 |

**詮釋**：此對照案例同時包含多個明確正向詞彙（「Appreciating」、「love」、「haha」），在 original 條件即接近機率天花板（p_positive = 0.9869）。無論加上一致的 😄（p_positive = 0.9877，align_shift = +0.0008）或衝突的 😠（p_positive = 0.9851，align_shift = -0.0026），機率分布幾乎紋風不動。此案例具體呈現本研究多數高信心樣本的典型反應：當文字本身具備強烈且直白的極性詞彙時，單一結尾 emoji 難以動搖模型對文字的依賴。
