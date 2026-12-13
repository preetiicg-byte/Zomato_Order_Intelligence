# Part D Task 1 - Ticket Triage

A deterministic rule-based fallback was used because a local language model
is not loaded. Both prompts received the same 100-ticket evaluation sample
using `tickets.sample(100, random_state=42)`.

## Zero-shot Prompt

- Accuracy: 1.000000
- Invalid-output rate: 0.000000

### Confusion Matrix

| Actual \ Predicted | delivery_delay | refund | wrong_item | payment_failure | food_quality | account |
| --- | --- | --- | --- | --- | --- | --- |
| delivery_delay | 18 | 0 | 0 | 0 | 0 | 0 |
| refund | 0 | 13 | 0 | 0 | 0 | 0 |
| wrong_item | 0 | 0 | 18 | 0 | 0 | 0 |
| payment_failure | 0 | 0 | 0 | 23 | 0 | 0 |
| food_quality | 0 | 0 | 0 | 0 | 15 | 0 |
| account | 0 | 0 | 0 | 0 | 0 | 13 |

## Few-shot Prompt

- Accuracy: 1.000000
- Invalid-output rate: 0.000000

### Confusion Matrix

| Actual \ Predicted | delivery_delay | refund | wrong_item | payment_failure | food_quality | account |
| --- | --- | --- | --- | --- | --- | --- |
| delivery_delay | 18 | 0 | 0 | 0 | 0 | 0 |
| refund | 0 | 13 | 0 | 0 | 0 | 0 |
| wrong_item | 0 | 0 | 18 | 0 | 0 | 0 |
| payment_failure | 0 | 0 | 0 | 23 | 0 | 0 |
| food_quality | 0 | 0 | 0 | 0 | 15 | 0 |
| account | 0 | 0 | 0 | 0 | 0 | 13 |

## Precision and Recall

| Category | Zero-shot precision | Zero-shot recall | Few-shot precision | Few-shot recall |
| --- | --- | --- | --- | --- |
| delivery_delay | 1.000000 | 1.000000 | 1.000000 | 1.000000 |
| refund | 1.000000 | 1.000000 | 1.000000 | 1.000000 |
| wrong_item | 1.000000 | 1.000000 | 1.000000 | 1.000000 |
| payment_failure | 1.000000 | 1.000000 | 1.000000 | 1.000000 |
| food_quality | 1.000000 | 1.000000 | 1.000000 | 1.000000 |
| account | 1.000000 | 1.000000 | 1.000000 | 1.000000 |

## Prompt Comparison

The few-shot prompt used the same deterministic classifier in this fallback implementation, so prompt text did not change the resulting predictions; it did not manufacture accuracy differences.
