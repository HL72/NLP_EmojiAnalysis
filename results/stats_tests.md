# Statistical Analysis & Hypothesis Tests (`results/stats_tests.md`)

> **Note on exploratory inference & annotation status**: Sample size is $n = 20$ per dataset ($N = 40$ total, 120 test cases). All p-values are **exploratory**; interpretation emphasizes effect sizes and 95% confidence intervals (Wilson score for proportions, 10,000-resample percentile bootstrap with seed 42 for continuous quantities and differences, exact Clopper-Pearson for binomial). Softmax probabilities are uncalibrated model outputs, not calibrated human confidence.

- **Annotation status**: Preliminary results (`tweeteval`: `tweeteval_gold`; `realworld` / Bluesky: `agent_preliminary`). Dual human annotation via `data/annotation_sheet.csv` is pending; Cohen's kappa will be computed automatically upon re-running `python run_all.py`.

## (a) Baseline Performance (`original` condition)

| Subset | Correct / n | Accuracy | 95% Wilson CI | Pred Negative | Pred Neutral | Pred Positive |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| overall | 39/40 | 97.5% | [87.1%, 99.6%] | 19 | 1 | 20 |
| tweeteval | 19/20 | 95.0% | [76.4%, 99.1%] | 9 | 1 | 10 |
| realworld | 20/20 | 100.0% | [83.9%, 100.0%] | 10 | 0 | 10 |

Sensitivity subset (`orig_correct == True`): **n = 39** (TweetEval n = 19, Bluesky n = 20). Only 1 text (`te_neg_09`) was misclassified as `neutral` in the `original` condition.

## (b) RQ1: Prediction Change Rate & Continuous Sentiment Shift (`align_shift`)

### Prediction Change Rate (`pred_emoji != pred_original`)

| Subset | Condition | Changed / n | Rate | 95% Wilson CI |
| :--- | :--- | :---: | :---: | :---: |
| overall | consistent | 1/40 | 2.5% | [0.4%, 12.9%] |
| overall | conflicting | 3/40 | 7.5% | [2.6%, 19.9%] |
| tweeteval | consistent | 1/20 | 5.0% | [0.9%, 23.6%] |
| tweeteval | conflicting | 2/20 | 10.0% | [2.8%, 30.1%] |
| realworld | consistent | 0/20 | 0.0% | [0.0%, 16.1%] |
| realworld | conflicting | 1/20 | 5.0% | [0.9%, 23.6%] |
| tweeteval_positive | consistent | 0/10 | 0.0% | [0.0%, 27.8%] |
| tweeteval_positive | conflicting | 1/10 | 10.0% | [1.8%, 40.4%] |
| tweeteval_negative | consistent | 1/10 | 10.0% | [1.8%, 40.4%] |
| tweeteval_negative | conflicting | 1/10 | 10.0% | [1.8%, 40.4%] |
| realworld_positive | consistent | 0/10 | 0.0% | [0.0%, 27.8%] |
| realworld_positive | conflicting | 0/10 | 0.0% | [0.0%, 27.8%] |
| realworld_negative | consistent | 0/10 | 0.0% | [0.0%, 27.8%] |
| realworld_negative | conflicting | 1/10 | 10.0% | [1.8%, 40.4%] |
| sensitivity_orig_correct | consistent | 0/39 | 0.0% | [0.0%, 9.0%] |
| sensitivity_orig_correct | conflicting | 3/39 | 7.7% | [2.7%, 20.3%] |

### Continuous `align_shift` vs 0 (Two-sided Wilcoxon Signed-Rank Test)

| Subset | Condition | n (eff. n) | Pos / Neg | Median [95% Boot CI] | Mean | Wilcoxon W | p-value | Rank-biserial r |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| overall | consistent | 40 (40) | 40/0 | +0.0154 [+0.0084, +0.0331] | +0.0547 | 0.0 | 1.82e-12 | +1.0000 |
| overall | conflicting | 40 (40) | 1/39 | -0.0582 [-0.1341, -0.0342] | -0.2083 | 2.0 | 5.46e-12 | -0.9951 |
| tweeteval | consistent | 20 (20) | 20/0 | +0.0359 [+0.0122, +0.0571] | +0.0745 | 0.0 | 1.91e-06 | +1.0000 |
| tweeteval | conflicting | 20 (20) | 1/19 | -0.1307 [-0.2059, -0.0550] | -0.2654 | 1.0 | 3.81e-06 | -0.9905 |
| realworld | consistent | 20 (20) | 20/0 | +0.0118 [+0.0047, +0.0174] | +0.0350 | 0.0 | 1.91e-06 | +1.0000 |
| realworld | conflicting | 20 (20) | 0/20 | -0.0382 [-0.0968, -0.0183] | -0.1512 | 0.0 | 1.91e-06 | -1.0000 |
| sensitivity_orig_correct | consistent | 39 (39) | 39/0 | +0.0151 [+0.0074, +0.0313] | +0.0491 | 0.0 | 3.64e-12 | +1.0000 |
| sensitivity_orig_correct | conflicting | 39 (39) | 1/38 | -0.0581 [-0.1333, -0.0302] | -0.2100 | 2.0 | 1.09e-11 | -0.9949 |

## (c) RQ2: Confidence & Gold-Class Probability Under `consistent` Emojis

| Subset | Metric | n (eff. n) | Pos / Neg | Median Δ [95% Boot CI] | Mean Δ | Wilcoxon W | p-value | Rank-biserial r |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| overall | Δp_gold | 40 (40) | 40/0 | +0.0149 [+0.0077, +0.0287] | +0.0487 | 0.0 | 1.82e-12 | +1.0000 |
| overall | Δconfidence | 40 (40) | 40/0 | +0.0149 [+0.0077, +0.0287] | +0.0469 | 0.0 | 1.82e-12 | +1.0000 |
| tweeteval | Δp_gold | 20 (20) | 20/0 | +0.0331 [+0.0116, +0.0497] | +0.0654 | 0.0 | 1.91e-06 | +1.0000 |
| tweeteval | Δconfidence | 20 (20) | 20/0 | +0.0331 [+0.0116, +0.0497] | +0.0618 | 0.0 | 1.91e-06 | +1.0000 |
| realworld | Δp_gold | 20 (20) | 20/0 | +0.0117 [+0.0043, +0.0165] | +0.0320 | 0.0 | 1.91e-06 | +1.0000 |
| realworld | Δconfidence | 20 (20) | 20/0 | +0.0117 [+0.0043, +0.0165] | +0.0320 | 0.0 | 1.91e-06 | +1.0000 |
| sensitivity_orig_correct | Δp_gold | 39 (39) | 39/0 | +0.0145 [+0.0066, +0.0281] | +0.0433 | 0.0 | 3.64e-12 | +1.0000 |
| sensitivity_orig_correct | Δconfidence | 39 (39) | 39/0 | +0.0145 [+0.0066, +0.0281] | +0.0433 | 0.0 | 3.64e-12 | +1.0000 |

### Ceiling Effect Diagnostics (`original` probabilities near 1.0)

| Subset | n | `orig p_gold >= 0.90` | `orig p_gold >= 0.95` | `orig conf >= 0.90` | Median Δp_gold (`orig < 0.90`) | Median Δp_gold (`orig >= 0.90`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| overall | 40 | 29/40 (72.5%) | 17/40 (42.5%) | 29/40 (72.5%) | +0.0838 | +0.0088 |
| tweeteval | 20 | 11/20 (55.0%) | 8/20 (40.0%) | 11/20 (55.0%) | +0.0635 | +0.0088 |
| realworld | 20 | 18/20 (90.0%) | 9/20 (45.0%) | 18/20 (90.0%) | +0.2218 | +0.0090 |
| sensitivity_orig_correct | 39 | 29/39 (74.4%) | 17/39 (43.6%) | 29/39 (74.4%) | +0.0737 | +0.0088 |

## (d) RQ3: Text vs. Emoji Under `conflicting` Condition

| Subset | n | Text-following | Emoji-following | Neutral | Text / Non-neutral [95% Exact CI] | Exact Binomial p |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| overall | 40 | 36/40 (90.0%) | 2/40 (5.0%) | 2/40 (5.0%) | 36/38 (94.7%) [82.3%, 99.4%] | 5.40e-09 |
| tweeteval | 20 | 17/20 (85.0%) | 2/20 (10.0%) | 1/20 (5.0%) | 17/19 (89.5%) [66.9%, 98.7%] | 0.0007 |
| realworld | 20 | 19/20 (95.0%) | 0/20 (0.0%) | 1/20 (5.0%) | 19/19 (100.0%) [82.4%, 100.0%] | 3.81e-06 |
| sensitivity_orig_correct | 39 | 36/39 (92.3%) | 2/39 (5.1%) | 1/39 (2.6%) | 36/38 (94.7%) [82.3%, 99.4%] | 5.40e-09 |

### Polarity Asymmetry Under Conflict (Descriptive Only; Small n)

| Group | n | Text-following | Emoji-following | Neutral | Changed | Median `align_shift` [95% Boot CI] | Mean `align_shift` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| pos_text_plus_angry_all | 20 | 19 | 1 | 0 | 1 | -0.0640 [-0.2351, -0.0342] | -0.2484 |
| neg_text_plus_happy_all | 20 | 17 | 1 | 2 | 2 | -0.0495 [-0.1341, -0.0183] | -0.1683 |
| pos_text_plus_angry_tweeteval | 10 | 9 | 1 | 0 | 1 | -0.1131 [-0.5041, -0.0350] | -0.3164 |
| neg_text_plus_happy_tweeteval | 10 | 8 | 1 | 1 | 1 | -0.1307 [-0.1917, -0.0254] | -0.2145 |
| pos_text_plus_angry_realworld | 10 | 10 | 0 | 0 | 0 | -0.0515 [-0.2960, -0.0197] | -0.1803 |
| neg_text_plus_happy_realworld | 10 | 9 | 0 | 1 | 1 | -0.0287 [-0.1750, -0.0059] | -0.1221 |

## (e) RQ4: Dataset Comparison (TweetEval vs. Bluesky `realworld`)

### Binary Rates (Two-sided Fisher's Exact Test)

| Metric | TweetEval (n=20) | Bluesky (n=20) | Diff (TE − RW) [95% Boot CI] | Odds Ratio | Fisher p-value |
| :--- | :---: | :---: | :---: | :---: | :---: |
| baseline_accuracy | 19/20 (95.0%) | 20/20 (100.0%) | -5.0 pp [-15.0, +0.0] | 0.000 | 1.0000 |
| change_rate_consistent | 1/20 (5.0%) | 0/20 (0.0%) | +5.0 pp [+0.0, +15.0] | inf | 1.0000 |
| change_rate_conflicting | 2/20 (10.0%) | 1/20 (5.0%) | +5.0 pp [-10.0, +20.0] | 2.111 | 1.0000 |
| conf_text_following_rate | 17/20 (85.0%) | 19/20 (95.0%) | -10.0 pp [-30.0, +10.0] | 0.298 | 0.6050 |
| conf_emoji_following_rate | 2/20 (10.0%) | 0/20 (0.0%) | +10.0 pp [+0.0, +25.0] | inf | 0.4872 |

### Continuous Metrics (Two-sided Mann-Whitney U Test)

| Metric | TweetEval Median | Bluesky Median | Median Diff (TE − RW) [95% Boot CI] | Mann-Whitney U | Rank-biserial r | p-value |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| cons_align_shift | +0.0359 | +0.0118 | +0.0241 [-0.0001, +0.0469] | 277.0 | +0.3850 | 0.0385 |
| conf_align_shift | -0.1307 | -0.0382 | -0.0924 [-0.1772, +0.0048] | 153.0 | -0.2350 | 0.2085 |
| cons_delta_p_gold | +0.0331 | +0.0117 | +0.0215 [-0.0001, +0.0411] | 277.0 | +0.3850 | 0.0385 |
| cons_delta_conf | +0.0331 | +0.0117 | +0.0215 [-0.0001, +0.0403] | 277.0 | +0.3850 | 0.0385 |
