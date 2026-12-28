# Does filtering noisy labels help?

UCI Raisin, DOI 10.24432/C5660T, CC BY 4.0 · 180 held-out rows · 20% requested noise

**Ranked minus random Brier score -0.0207** (paired 95% bootstrap interval -0.0449 to +0.0040). Negative favors ranking. The interval includes zero.

This interval resamples test rows for one fixed split, noise draw and set of fits. It excludes training and selection variability.

## Data audit

| Split | Rows | Class 0 | Class 1 |
|---|---:|---:|---:|
| train | 540 | 270 | 270 |
| validation | 180 | 90 | 90 |
| test | 180 | 90 | 90 |

7 features. No missing values or duplicate feature vectors.

## Selection on validation data

Flipped 108 training labels. Minimum validation Brier for ranking selected **80%** (432 rows). Ranking retained 37 simulated flips and random retained 80. Both had access to the same noisy pool.

| Requested share | Rows | Ranked Brier | Matched random Brier |
|---|---:|---:|---:|
| 50% | 270 | 0.1113 | 0.1433 |
| 65% | 350 | 0.1213 | 0.1414 |
| 80% | 432 | 0.1111 | 0.1450 |
| 95% | 512 | 0.1174 | 0.1496 |

## Test results

Lower Brier and log loss are better. Accuracy and F1 use a fixed 0.5 cutoff. The clean model requires reference labels unavailable in a noisy deployment.

| Fit | Brier | Log loss | Accuracy | F1 |
|---|---:|---:|---:|---:|
| ranked | 0.1253 | 0.4197 | 83.9% | 0.843 |
| random | 0.1460 | 0.4630 | 82.2% | 0.828 |
| full noisy | 0.1525 | 0.4802 | 81.1% | 0.819 |
| full clean | 0.1082 | 0.3427 | 84.4% | 0.846 |
| prevalence | 0.2500 | 0.6931 | 50.0% | 0.667 |

## Test slices by Area

Ordered by ranked error rate. Small groups can give unstable comparisons.

| Range | Rows | Ranked error | Random error | Ranked Brier | Random Brier |
|---|---:|---:|---:|---:|---:|
| (78073, 105500.5] | 51 | 33.3% | 35.3% | 0.2242 | 0.2166 |
| (58837.75, 78073] | 40 | 15.0% | 20.0% | 0.1332 | 0.1983 |
| ≤ 58837.75 | 41 | 12.2% | 12.2% | 0.1177 | 0.1089 |
| > 105500.5 | 48 | 2.1% | 2.1% | 0.0199 | 0.0589 |

### Largest increases in squared error after ranking

Up to five test cases for review. Probabilities refer to class 1.

| ID | Target | Ranked | Random | Extra loss |
|---|---:|---:|---:|---:|
| R784 | 1 | 0.017 | 0.318 | 0.500 |
| R559 | 1 | 0.044 | 0.353 | 0.495 |
| R265 | 0 | 0.977 | 0.683 | 0.489 |
| R214 | 0 | 0.938 | 0.633 | 0.479 |
| R218 | 0 | 0.942 | 0.643 | 0.473 |

## Feature shift against the full training pool

Maximum absolute gap between empirical cumulative distributions (KS distance). Zero means identical marginals. The subsets overlap the pool, so the distances are descriptive. Joint shifts can go undetected.

| Feature | Test | Ranked | Random |
|---|---:|---:|---:|
| Area | 0.087 | 0.022 | 0.019 |
| Major_axis | 0.052 | 0.019 | 0.016 |
| Minor_axis | 0.081 | 0.011 | 0.022 |
| Eccentricity | 0.067 | 0.016 | 0.016 |
| Convex_area | 0.061 | 0.023 | 0.018 |
| Extent | 0.054 | 0.016 | 0.023 |
| Perimeter | 0.056 | 0.020 | 0.012 |

Input SHA-256 `356c72fcea54229c8d8f2aae945e8e429c5dff39df61bf9fd60f02c408deb511`

Adapted from Çinar, Koklu & Tasdemir (2020), [UCI Raisin](https://doi.org/10.24432/C5660T), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The Soundings CSV extract was recoded for binary classification with simulated label changes in training.
