# Statistical Analysis & Hypothesis Tests (`results/stats_tests.md`)

> **Note on exploratory inference & annotation status**: Sample size is $n = 100$ for TweetEval and $n = 100$ for Bluesky ($N = 200$ total, 600 test cases). All p-values are **exploratory**; interpretation emphasizes effect sizes and 95% confidence intervals (Wilson score for proportions, 10,000-resample percentile bootstrap with seed 42 for continuous quantities and differences, exact Clopper-Pearson for binomial). Softmax probabilities are uncalibrated model outputs, not calibrated human confidence.

- **Annotation status**: Dual human verification completed on Bluesky (n=145, 3-way Cohen's kappa = 0.8067, binary pos/neg kappa = 0.9496, agreements = 128 [pos=58, neg=58, exclude=12], disagreements = 17); TweetEval retains `tweeteval_gold`.

## (a) Baseline Performance (`original` condition)

| Subset | Correct / n | Accuracy | 95% Wilson CI | Pred Negative | Pred Neutral | Pred Positive |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| overall | 194/200 | 97.0% | [93.6%, 98.6%] | 99 | 5 | 96 |
| tweeteval | 95/100 | 95.0% | [88.8%, 97.8%] | 50 | 4 | 46 |
| realworld | 99/100 | 99.0% | [94.6%, 99.8%] | 49 | 1 | 50 |

Sensitivity subset (`orig_correct == True`): **n = 194** (TweetEval n = 95, Bluesky n = 99). 6 text(s) were misclassified in the `original` condition.

## (b) RQ1: Prediction Change Rate & Continuous Sentiment Shift (`align_shift`)

### Prediction Change Rate (`pred_emoji != pred_original`)

| Subset | Condition | Changed / n | Rate | 95% Wilson CI |
| :--- | :--- | :---: | :---: | :---: |
| overall | consistent | 6/200 | 3.0% | [1.4%, 6.4%] |
| overall | conflicting | 44/200 | 22.0% | [16.8%, 28.2%] |
| tweeteval | consistent | 5/100 | 5.0% | [2.2%, 11.2%] |
| tweeteval | conflicting | 23/100 | 23.0% | [15.8%, 32.2%] |
| realworld | consistent | 1/100 | 1.0% | [0.2%, 5.4%] |
| realworld | conflicting | 21/100 | 21.0% | [14.2%, 30.0%] |
| tweeteval_positive | consistent | 4/50 | 8.0% | [3.2%, 18.8%] |
| tweeteval_positive | conflicting | 19/50 | 38.0% | [25.9%, 51.8%] |
| tweeteval_negative | consistent | 1/50 | 2.0% | [0.4%, 10.5%] |
| tweeteval_negative | conflicting | 4/50 | 8.0% | [3.2%, 18.8%] |
| realworld_positive | consistent | 0/50 | 0.0% | [0.0%, 7.1%] |
| realworld_positive | conflicting | 16/50 | 32.0% | [20.8%, 45.8%] |
| realworld_negative | consistent | 1/50 | 2.0% | [0.4%, 10.5%] |
| realworld_negative | conflicting | 5/50 | 10.0% | [4.3%, 21.4%] |
| sensitivity_orig_correct | consistent | 0/194 | 0.0% | [0.0%, 1.9%] |
| sensitivity_orig_correct | conflicting | 43/194 | 22.2% | [16.9%, 28.5%] |

### Continuous `align_shift` vs 0 (Two-sided Wilcoxon Signed-Rank Test)

| Subset | Condition | n (eff. n) | Pos / Neg | Median [95% Boot CI] | Mean | Wilcoxon W | p-value | Rank-biserial r |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| overall | consistent | 200 (200) | 200/0 | +0.0361 [+0.0311, +0.0455] | +0.0820 | 0.0 | 1.44e-34 | +1.0000 |
| overall | conflicting | 200 (200) | 7/193 | -0.1293 [-0.2061, -0.0875] | -0.3471 | 73.0 | 4.30e-34 | -0.9927 |
| tweeteval | consistent | 100 (100) | 100/0 | +0.0459 [+0.0334, +0.0668] | +0.0983 | 0.0 | 3.90e-18 | +1.0000 |
| tweeteval | conflicting | 100 (100) | 1/99 | -0.1754 [-0.2731, -0.1183] | -0.3514 | 1.0 | 4.02e-18 | -0.9996 |
| realworld | consistent | 100 (100) | 100/0 | +0.0311 [+0.0234, +0.0410] | +0.0657 | 0.0 | 3.90e-18 | +1.0000 |
| realworld | conflicting | 100 (100) | 6/94 | -0.0874 [-0.1728, -0.0488] | -0.3428 | 47.0 | 1.59e-17 | -0.9814 |
| sensitivity_orig_correct | consistent | 194 (194) | 194/0 | +0.0350 [+0.0301, +0.0428] | +0.0719 | 0.0 | 1.38e-33 | +1.0000 |
| sensitivity_orig_correct | conflicting | 194 (194) | 7/187 | -0.1273 [-0.1838, -0.0794] | -0.3423 | 73.0 | 4.28e-33 | -0.9923 |

## (c) RQ2: Confidence & Gold-Class Probability Under `consistent` Emojis

| Subset | Metric | n (eff. n) | Pos / Neg | Median Δ [95% Boot CI] | Mean Δ | Wilcoxon W | p-value | Rank-biserial r |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| overall | Δp_gold | 200 (200) | 200/0 | +0.0340 [+0.0289, +0.0419] | +0.0742 | 0.0 | 1.44e-34 | +1.0000 |
| overall | Δconfidence | 200 (200) | 199/1 | +0.0330 [+0.0273, +0.0408] | +0.0659 | 194.0 | 2.59e-33 | +0.9807 |
| tweeteval | Δp_gold | 100 (100) | 100/0 | +0.0436 [+0.0299, +0.0644] | +0.0901 | 0.0 | 3.90e-18 | +1.0000 |
| tweeteval | Δconfidence | 100 (100) | 99/1 | +0.0415 [+0.0285, +0.0603] | +0.0738 | 96.0 | 6.73e-17 | +0.9620 |
| realworld | Δp_gold | 100 (100) | 100/0 | +0.0292 [+0.0215, +0.0379] | +0.0584 | 0.0 | 3.90e-18 | +1.0000 |
| realworld | Δconfidence | 100 (100) | 100/0 | +0.0292 [+0.0216, +0.0374] | +0.0580 | 0.0 | 3.90e-18 | +1.0000 |
| sensitivity_orig_correct | Δp_gold | 194 (194) | 194/0 | +0.0323 [+0.0272, +0.0397] | +0.0654 | 0.0 | 1.38e-33 | +1.0000 |
| sensitivity_orig_correct | Δconfidence | 194 (194) | 194/0 | +0.0323 [+0.0272, +0.0396] | +0.0654 | 0.0 | 1.38e-33 | +1.0000 |

### Ceiling Effect Diagnostics (`original` probabilities near 1.0)

| Subset | n | `orig p_gold >= 0.90` | `orig p_gold >= 0.95` | `orig conf >= 0.90` | Median Δp_gold (`orig < 0.90`) | Median Δp_gold (`orig >= 0.90`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| overall | 200 | 108/200 (54.0%) | 47/200 (23.5%) | 108/200 (54.0%) | +0.1012 | +0.0132 |
| tweeteval | 100 | 47/100 (47.0%) | 24/100 (24.0%) | 47/100 (47.0%) | +0.1032 | +0.0112 |
| realworld | 100 | 61/100 (61.0%) | 23/100 (23.0%) | 61/100 (61.0%) | +0.0959 | +0.0140 |
| sensitivity_orig_correct | 194 | 108/194 (55.7%) | 47/194 (24.2%) | 108/194 (55.7%) | +0.0935 | +0.0132 |

## (d) RQ3: Text vs. Emoji Under `conflicting` Condition

| Subset | n | Text-following | Emoji-following | Neutral | Text / Non-neutral [95% Exact CI] | Exact Binomial p |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| overall | 200 | 151/200 (75.5%) | 30/200 (15.0%) | 19/200 (9.5%) | 151/181 (83.4%) [77.2%, 88.5%] | 1.29e-20 |
| tweeteval | 100 | 73/100 (73.0%) | 14/100 (14.0%) | 13/100 (13.0%) | 73/87 (83.9%) [74.5%, 90.9%] | 8.58e-11 |
| realworld | 100 | 78/100 (78.0%) | 16/100 (16.0%) | 6/100 (6.0%) | 78/94 (83.0%) [73.8%, 89.9%] | 5.78e-11 |
| sensitivity_orig_correct | 194 | 151/194 (77.8%) | 28/194 (14.4%) | 15/194 (7.7%) | 151/179 (84.4%) [78.2%, 89.3%] | 1.35e-21 |

### Polarity Asymmetry Under Conflict (Descriptive Only; Small n)

| Group | n | Text-following | Emoji-following | Neutral | Changed | Median `align_shift` [95% Boot CI] | Mean `align_shift` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| pos_text_plus_angry_all | 100 | 62 | 26 | 12 | 35 | -0.4227 [-0.6521, -0.2552] | -0.5530 |
| neg_text_plus_happy_all | 100 | 89 | 4 | 7 | 9 | -0.0491 [-0.0750, -0.0381] | -0.1412 |
| pos_text_plus_angry_tweeteval | 50 | 28 | 13 | 9 | 19 | -0.4683 [-0.7258, -0.3158] | -0.5724 |
| neg_text_plus_happy_tweeteval | 50 | 45 | 1 | 4 | 4 | -0.0843 [-0.1355, -0.0450] | -0.1305 |
| pos_text_plus_angry_realworld | 50 | 34 | 13 | 3 | 16 | -0.2804 [-0.7644, -0.1349] | -0.5337 |
| neg_text_plus_happy_realworld | 50 | 44 | 3 | 3 | 5 | -0.0393 [-0.0519, -0.0223] | -0.1520 |

## (e) RQ4: Dataset Comparison (TweetEval vs. Bluesky `realworld`)

### Binary Rates (Two-sided Fisher's Exact Test)

| Metric | TweetEval (n=100) | Bluesky (n=100) | Diff (TE − RW) [95% Boot CI] | Odds Ratio | Fisher p-value |
| :--- | :---: | :---: | :---: | :---: | :---: |
| baseline_accuracy | 95/100 (95.0%) | 99/100 (99.0%) | -4.0 pp [-9.0, +0.0] | 0.192 | 0.2116 |
| change_rate_consistent | 5/100 (5.0%) | 1/100 (1.0%) | +4.0 pp [+0.0, +9.0] | 5.211 | 0.2116 |
| change_rate_conflicting | 23/100 (23.0%) | 21/100 (21.0%) | +2.0 pp [-9.0, +13.0] | 1.124 | 0.8646 |
| conf_text_following_rate | 73/100 (73.0%) | 78/100 (78.0%) | -5.0 pp [-17.0, +7.0] | 0.763 | 0.5110 |
| conf_emoji_following_rate | 14/100 (14.0%) | 16/100 (16.0%) | -2.0 pp [-12.0, +8.0] | 0.855 | 0.8433 |

### Continuous Metrics (Two-sided Mann-Whitney U Test)

| Metric | TweetEval Median | Bluesky Median | Median Diff (TE − RW) [95% Boot CI] | Mann-Whitney U | Rank-biserial r | p-value |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| cons_align_shift | +0.0459 | +0.0311 | +0.0148 [-0.0022, +0.0383] | 5773.0 | +0.1546 | 0.0591 |
| conf_align_shift | -0.1754 | -0.0874 | -0.0880 [-0.2009, +0.0105] | 4452.0 | -0.1096 | 0.1810 |
| cons_delta_p_gold | +0.0436 | +0.0292 | +0.0144 [-0.0016, +0.0370] | 5800.0 | +0.1600 | 0.0508 |
| cons_delta_conf | +0.0415 | +0.0292 | +0.0123 [-0.0031, +0.0322] | 5608.0 | +0.1216 | 0.1377 |
