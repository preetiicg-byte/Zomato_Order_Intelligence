# Part B - Cancellation-Risk Classification

## 9. Framing and Imbalance Diagnostics

- Positive class: cancelled = 1
- Training class counts: {0: 9062, 1: 506}
- Test class counts: {0: 2265, 1: 127}
- Training positive rate: 0.052885
- Test positive rate: 0.053094
- Never-cancelled dummy accuracy on test: 0.946906
- No-skill precision-recall AUC: 0.053094

Accuracy is misleading because it is dominated by the large completed-order class.
 ROC-AUC can look strong while ranking positive and negative cases poorly; precision-recall
 AUC directly reflects precision and recall for the rare cancellation class.

## 10. Leakage Audit

- Plain logistic test ROC-AUC with `refund_issued` and `delivery_time_min`: 0.996171

`refund_issued` is recorded after the cancellation outcome, and `delivery_time_min` is a
 post-delivery target. Neither is available when a cancellation risk estimate is made.
 Both are excluded. `prep_time_min` and `rider_load` were not used as their order-time
 availability is not defensible; they remain excluded.

## 11. Logistic Regression

### Default and Class-weighted Test Results

| Approach | TN | FP | FN | TP | F1 | Precision | Recall |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic default | 2264 | 1 | 126 | 1 | 0.015504 | 0.500000 | 0.007874 |
| Logistic class-weighted | 1612 | 653 | 41 | 86 | 0.198614 | 0.116373 | 0.677165 |

- Default confusion matrix:
  [[2264, 1], [126, 1]]
- Default hand-verified precision: 0.500000
- Default hand-verified recall: 0.007874
- Default hand-verified F1: 0.015504

Five-test-order class-versus-probability differences:

| Test row | Actual | Predicted at 0.5 | Predicted probability |
| --- | --- | --- | --- |
| 0 | 0 | 0 | 0.04851247 |
| 1 | 0 | 0 | 0.05434621 |
| 2 | 0 | 0 | 0.01564644 |
| 3 | 0 | 0 | 0.03777488 |
| 4 | 0 | 0 | 0.00500329 |

## 12. Five-Approach Validation Comparison

| Approach | Precision | Recall | F1 | Precision-recall AUC | ROC-AUC | PR-AUC fold std |
| --- | --- | --- | --- | --- | --- | --- |
| logistic_default | 0.400000 | 0.009882 | 0.019269 | 0.161365 | 0.725560 | 0.032190 |
| logistic_weighted | 0.104979 | 0.630480 | 0.179985 | 0.159988 | 0.726138 | 0.030368 |
| smote | 0.100578 | 0.600777 | 0.172298 | 0.156488 | 0.721752 | 0.026463 |
| random_forest_weighted | 0.162339 | 0.177732 | 0.168508 | 0.138588 | 0.714356 | 0.017997 |
| xgboost | 0.134360 | 0.284508 | 0.182487 | 0.126379 | 0.686210 | 0.022779 |

- Selected approach by mean precision-recall AUC: `logistic_default`
- Top-two mean difference: 0.001377
- Second approach fold standard deviation: 0.030368
- Near-tie: yes

The comparison uses the same stratified 5-fold split for every approach
 (`shuffle=True`, `random_state=42`). SMOTE is inside `imblearn.pipeline.Pipeline`,
 so it samples only each training fold.

## 13. Decision Tree and Pruning

- Unpruned training precision-recall AUC: 1.000000
- Unpruned test precision-recall AUC: 0.066717
- Pruned training precision-recall AUC: 0.154270
- Pruned test precision-recall AUC: 0.126295
- Hand-computed root Gini: 0.100175665680
- Library root Gini: 0.100175665680
- Root Gini difference: 1.11022302463e-16

The pruned tree rules (depth 4):

```text
|--- categorical__payment_mode_cod <= 0.50
|   |--- numeric__distance_km <= 1.27
|   |   |--- categorical__weather_heavy_rain <= 0.50
|   |   |   |--- numeric__order_value_inr <= 0.10
|   |   |   |   |--- class: 0
|   |   |   |--- numeric__order_value_inr >  0.10
|   |   |   |   |--- class: 0
|   |   |--- categorical__weather_heavy_rain >  0.50
|   |   |   |--- numeric__order_value_inr <= 0.16
|   |   |   |   |--- class: 0
|   |   |   |--- numeric__order_value_inr >  0.16
|   |   |   |   |--- class: 0
|   |--- numeric__distance_km >  1.27
|   |   |--- numeric__order_value_inr <= -0.02
|   |   |   |--- numeric__order_value_inr <= -0.14
|   |   |   |   |--- class: 0
|   |   |   |--- numeric__order_value_inr >  -0.14
|   |   |   |   |--- class: 0
|   |   |--- numeric__order_value_inr >  -0.02
|   |   |   |--- numeric__order_value_inr <= 0.18
|   |   |   |   |--- class: 0
|   |   |   |--- numeric__order_value_inr >  0.18
|   |   |   |   |--- class: 0
|--- categorical__payment_mode_cod >  0.50
|   |--- numeric__order_value_inr <= -0.11
|   |   |--- numeric__distance_km <= 1.89
|   |   |   |--- categorical__weather_heavy_rain <= 0.50
|   |   |   |   |--- class: 0
|   |   |   |--- categorical__weather_heavy_rain >  0.50
|   |   |   |   |--- class: 0
|   |   |--- numeric__distance_km >  1.89
|   |   |   |--- class: 0
|   |--- numeric__order_value_inr >  -0.11
|   |   |--- numeric__distance_km <= 1.52
|   |   |   |--- numeric__order_value_inr <= 0.11
|   |   |   |   |--- class: 0
|   |   |   |--- numeric__order_value_inr >  0.11
|   |   |   |   |--- class: 0
|   |   |--- numeric__distance_km >  1.52
|   |   |   |--- class: 0

```

## 14. Business-Cost Threshold

- False negative cost: INR 120
- False positive cost: INR 15
- Threshold sweep: 0.05 to 0.95 in steps of 0.01
- Selected threshold from training out-of-fold probabilities: 0.14
- Selected-threshold OOF cost per 1,000: INR 5610.890468
- Test cost at selected threshold: INR 5418.060201 per 1,000
- Test recall at selected threshold: 0.267717
- Test precision at selected threshold: 0.220779
- Test confusion matrix at selected threshold: [[2145, 120], [93, 34]]
- Test cost at 0.5: INR 6327.341137 per 1,000
- Test recall at 0.5: 0.007874
- Test precision at 0.5: 0.500000
- Test confusion matrix at 0.5: [[2264, 1], [126, 1]]

## 15. SHAP Explanations

### Global Top Five Features

| Feature | Mean absolute SHAP value |
| --- | --- |
| numeric__order_value_inr | 0.55188519 |
| numeric__distance_km | 0.49163237 |
| categorical__payment_mode_cod | 0.44793242 |
| numeric__promo_used | 0.29436377 |
| numeric__avg_prep_min | 0.20377907 |

### Three Test-Order Explanations

#### Highest predicted risk

- Predicted probability: 0.966399
- Base value: 0.15698467
- Raw model output: 3.35901093
- Base plus sum of SHAP values: 3.35901247

| Top feature | SHAP contribution |
| --- | --- |
| categorical__payment_mode_cod | 0.82529044 |
| categorical__weather_heavy_rain | 0.81237179 |
| numeric__distance_km | 0.53157270 |

Highest predicted risk: the model estimates a cancellation probability of 0.966; the leading feature raises the risk relative to the model baseline.

#### Near median predicted risk

- Predicted probability: 0.177199
- Base value: 0.15698467
- Raw model output: -1.53544295
- Base plus sum of SHAP values: -1.53544296

| Top feature | SHAP contribution |
| --- | --- |
| numeric__promo_used | -0.88323534 |
| numeric__order_value_inr | 0.67618954 |
| numeric__distance_km | -0.50978339 |

Near median predicted risk: the model estimates a cancellation probability of 0.177; the leading feature lowers the risk relative to the model baseline.

#### Lowest predicted risk

- Predicted probability: 0.003891
- Base value: 0.15698467
- Raw model output: -5.54506922
- Base plus sum of SHAP values: -5.54506601

| Top feature | SHAP contribution |
| --- | --- |
| numeric__order_value_inr | -1.70532990 |
| numeric__rating | -1.41390789 |
| numeric__distance_km | -0.63242596 |

Lowest predicted risk: the model estimates a cancellation probability of 0.004; the leading feature lowers the risk relative to the model baseline.

## 16. Saved Artefact

- Saved pipeline: `models/cancel_pipeline.joblib`
- Pipeline size: 3520 bytes (0.003 MB)
- Threshold file: `models/cancel_threshold.json`
- Selected threshold: 0.14
