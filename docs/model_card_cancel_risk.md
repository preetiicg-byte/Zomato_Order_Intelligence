# Cancellation-Risk Model Card

## Model overview
A logistic-regression cancellation-risk pipeline predicts `cancelled = 1`.

## Intended use
Rank likely cancellations for proactive confirmation and human review.

## Out-of-scope uses
No automatic exclusion, punitive enforcement, employment, credit or law-enforcement decisions.

## Training data
Synthetic Part A split. Training rows: 9568. Test rows: 2392. Positive test count: 127.

## Architecture
Saved `FunctionTransformer(build_features)`, preprocessing and logistic regression.

## Evaluation metrics
- Selected threshold: 0.14
- Test cost at threshold: INR 5418.060201 per 1000
- Test recall at threshold: 0.267717
- Test precision at threshold: 0.220779
- Test confusion matrix: [[2145, 120], [93, 34]]
- Test cost at 0.5: INR 6327.341137 per 1000
- Never-cancelled dummy accuracy: 0.946906
- No-skill PR-AUC: 0.053094

## Performance by segment
See the five-city Task 6 fairness table in `docs/verification_log.md`.

## Known limitations
Positive examples are rare. Small-city TPR/FPR estimates can be unstable.

## Ethical considerations
False positives cause confirmation cost and customer friction. False negatives miss cancellation risk.

## Human oversight
Human support should review medium/high-risk bands when the missing three-band evidence is completed.

## Model version and details
- Model file: `models/cancel_pipeline.joblib`
- Threshold file: `models/cancel_threshold.json`
- Stage 2 selected approach: logistic default
