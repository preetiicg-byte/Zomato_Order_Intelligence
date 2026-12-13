# Responsible-AI Decision Records

## Decision 1: Deterministic support fallback
- Context: The environment has limited memory and a large local language model is unsafe to download.
- Decision: Use deterministic keyword/BM25/overlap helpers and deterministic guardrails.
- Consequence: Reproducible behavior is preserved, but answer richness is limited.

## Decision 2: Cancellation threshold 0.14
- Context: The Stage 2 cost sweep found 0.14 minimized training out-of-fold cost.
- Decision: Serve that fixed threshold and report test cost at 0.14 and 0.5.
- Consequence: The operating point improves recall and cost versus 0.5 but creates more false positives.

## Decision 3: Logistic cancellation model
- Context: The near-tie Stage 2 approaches were chosen by mean precision-recall AUC.
- Decision: Select the default logistic regression.
- Consequence: It is interpretable and reproducible but still affected by class imbalance.

## Decision 4: No personal-data logging
- Context: Prediction requests may contain quasi-identifiers or identifiers.
- Decision: Log only timestamp, model version, endpoint, prediction, confidence and latency.
- Consequence: Operational metrics remain available without raw request bodies or personal fields.

## Risk Register

| Risk | Likelihood | Impact | Mitigation |
| --- | --- | --- | --- |
| Rare positive class destabilizes city metrics | High | Medium | Report denominators and collect more city-positive examples. |
| Data or concept drift | Medium | High | Monitor PSI/KS and retrain only after persistent degradation. |
| Personal-data exposure | Low | High | Never log raw request fields and store aggregate operational metrics. |
| Deterministic support fallback gives incomplete answers | Medium | Medium | Use retrieval evidence and exact refusal behavior. |
| Docker unavailable | High | Medium | Preserve Dockerfile and verify on an enabled machine. |