# Playground Series S6E2 — Predicting Heart Disease

**Competition:** [Playground Series, Season 6 Episode 2](https://www.kaggle.com/competitions/playground-series-s6e2)

**Metric:** ROC-AUC

**Data:** 630,000 synthetic training rows plus a separate 303-row original source

**Status:** competition completed; V7 is a verified late submission

## Verified result

| Version | Cross-validated OOF | Private LB | Public LB | Submission |
|---|---:|---:|---:|---:|
| V5 GBDT portfolio | `0.955411` | `0.95507` | `0.95361` | `56651832` |
| V6 logistic/GBDT rank blend | `0.955616` | — | — | local candidate |
| V6 + RealMLP | `0.955719` cross-fitted | — | — | local candidate |
| **V7 three-way blend** | **`0.955734` cross-fitted** | **`0.95532`** | **`0.95391`** | **`56685579`** |

The historical winner's private benchmark is `0.95535`; V7 is `0.00003`
below it. The result is reported as measured—there is no claim that the
official first-place ranking was surpassed.

## V7 architecture

The final prediction is a rank blend selected through held-out folds:

| Component | Weight | Role |
|---|---:|---|
| V6 GBDT + OHE logistic family | 22.5% | stable tree/linear baseline |
| RealMLP TD with PLR embeddings | 52.5% | primary nonlinear model |
| CatBoost Ordered, depth 3 | 25.0% | complementary categorical signal |

RealMLP uses 13 raw categorical columns plus 68 numeric statistics derived
only from the separate original dataset. CatBoost uses the same representation
and canonical fold IDs. The CatBoost weight selected on four folds ranged from
20% to 30% and was evaluated on the held-out fifth fold.

## Validation evidence

- Canonical five-fold stratification, seed 42, shared by all candidates.
- RealMLP standalone OOF: `0.955702707`.
- CatBoost standalone OOF: `0.955609541`.
- V6 + RealMLP cross-fitted OOF: `0.955719417`.
- V7 three-way cross-fitted OOF: `0.955733952`.
- V7 improves four of five folds over the two-way base; the remaining fold
  changes by only `-0.000002102`.
- Test IDs, row count, finite predictions, and `[0, 1]` bounds were validated
  before upload.

## Reproduction

Relevant repository entry points:

- `train_v6_ohe_logistic.py`
- `build_v6_rank_blend.py`
- `train_v7_realmlp.py`
- `train_v7_catboost_ordered.py`
- `build_v7_three_way_rank_blend.py`
- `evaluate_oof_candidate.py`

The detailed audit in the main repository documents provenance, leakage
boundaries, exact commands, and remaining experiments.

## Next target

The remaining private-score gap is extremely small, but leaderboard movement
cannot be inferred directly from OOF deltas. Further candidates must improve
held-out folds or a second fixed split before consuming another submission.
