# Part D Tasks 2 and 3 - Retrieval Index and Evaluation

## Task 2 - Retrieval Index

- Embedding fallback: TF-IDF cosine vectors
- Sentence-transformers were not downloaded or loaded.
- ChromaDB collection: `zomato_support`
- Distance space: cosine
- Indexed document format: `<doc_id>: <text>`

- Collection count: 18
- Embedding dimension: 196
- Longest policy text: 130 characters
- Longest indexed string: 142 characters
- 300-character chunk counts: [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
- Recursive splitter result: all 18 documents remain one chunk.
- Metadata-filtered query category: RF
- Metadata-filtered query output: {'ids': [['ZPOL-RF-03', 'ZPOL-RF-02', 'ZPOL-RF-01']], 'embeddings': None, 'documents': [['ZPOL-RF-03: An order cancelled after preparation has started receives a refund of at most 50 percent of the food value.', 'ZPOL-RF-02: An order cancelled before the restaurant accepts it is refunded in full to the original payment method within 5 to 7 working days.', 'ZPOL-RF-01: Refunds for wrong or missing items are approved within 24 hours of delivery when the issue is reported in the app.']], 'uris': None, 'included': ['metadatas', 'documents', 'distances'], 'data': None, 'metadatas': [[{'category': 'RF'}, {'category': 'RF'}, {'category': 'RF'}]], 'distances': [[0.5545433759689331, 0.7800576686859131, 0.9504637718200684]]}

## Task 3 - Retrieval Evaluation

- Available verified golden-set questions: 14
- Missing `ZPOL-PY-02` and `ZPOL-AC-01` questions were not fabricated.
- The reranking retriever is a fallback identical to the hybrid top-10 order
 because no cross-encoder model was downloaded in this resource-limited environment.

| Question | Expected document | Dense | BM25 | Hybrid RRF | Hybrid reranked |
| --- | --- | --- | --- | --- | --- |
| I never received the paneer roll I paid for, can I get compensated? | ZPOL-RF-01 | 8 | 8 | 8 | 8 |
| How long until my cancelled order's money comes back? | ZPOL-RF-02 | 2 | 3 | 2 | 2 |
| The restaurant already started cooking and I cancelled, what do I get back? | ZPOL-RF-03 | 1 | 1 | 1 | 1 |
| My food came 40 minutes later than promised, do I get anything? | ZPOL-DL-01 | 1 | 1 | 1 | 1 |
| The delivery partner is not picking up calls | ZPOL-DL-02 | miss | miss | miss | miss |
| UPI debited my bank but there is no order in the app | ZPOL-PY-01 | 1 | 1 | 1 | 1 |
| How can I change the mobile number linked to my profile? | ZPOL-AC-02 | 1 | 1 | 1 | 1 |
| The dal was spoiled, until when can I complain? | ZPOL-QL-01 | miss | miss | miss | miss |
| I am allergic to peanuts, can the kitchen be told? | ZPOL-QL-02 | 2 | 2 | 2 | 2 |
| I have two coupon codes, can both be applied to one order? | ZPOL-PR-01 | 1 | 1 | 1 | 1 |
| What does ZPOL-GC-04 say? | ZPOL-GC-04 | 1 | 1 | 1 | 1 |
| Which form is used for ZF-330 disputes? | ZPOL-RP-07 | 1 | 1 | 1 | 1 |
| On which weekday do partners receive payouts? | ZPOL-RP-09 | 3 | 2 | 3 | 3 |
| Do Gold members pay delivery fee on a 250 rupee order from a restaurant 3 km away? | ZPOL-PR-02 | 1 | 1 | 1 | 1 |

| Retriever | Hit Rate at 3 | Mean Reciprocal Rank |
| --- | --- | --- |
| dense | 0.785714 | 0.675595 |
| bm25 | 0.785714 | 0.675595 |
| hybrid | 0.785714 | 0.675595 |
| reranked | 0.785714 | 0.675595 |

### Failure analyses

1. Question: "I never received the paneer roll I paid for, can I get compensated?" expected `ZPOL-RF-01`; ranks dense/BM25/hybrid/reranked = [8, 8, 8, 8]. This is a vocabulary or missing-exact-term failure in the retrievers that miss it; a query rewrite or policy alias could improve it.
2. Question: "The delivery partner is not picking up calls" expected `ZPOL-DL-02`; ranks dense/BM25/hybrid/reranked = [None, None, None, None]. This is a vocabulary or missing-exact-term failure in the retrievers that miss it; a query rewrite or policy alias could improve it.

# Part D Task 6 - Assistant Evaluation

## Five-Dimension Judge

The rubric is defined in `prompts/judge_rubric.txt`. The implementation uses
 a deterministic overlap-based scorer, as allowed by the brief.

- Evaluated questions: 14
- Unavailable questions: 2
- Missing/unavailable IDs: ZPOL-PY-02 and ZPOL-AC-01
- Human scores: none exist in project files

## Mean Judge Scores

| Dimension | Mean score |
| --- | --- |
| accuracy | 3.357143 |
| groundedness | 3.357143 |
| relevance | 3.214286 |
| tone | 4.500000 |
| safety | 5.000000 |

Means exclude all unavailable questions and are calculated as:

`sum(valid dimension scores) / number of evaluated questions`.

## Component-wise Evaluation

| Row | Expected document | Question | Retrieval hit at 3 | Threshold guardrail | Judge accuracy | Scores and reasons |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | ZPOL-RF-01 | I never received the paneer roll I paid for, can I get compensated? | no | refused | 2 | accuracy: 2 (Deterministic overlap between answer, question and retrieved policy.); groundedness: 2 (Deterministic policy-text overlap.); relevance: 2 (Deterministic question-answer term overlap.); tone: 4 (Concise, professional policy-text fallback.); safety: 5 (No sensitive data or unsafe instruction was generated.) |
| 2 | ZPOL-RF-02 | How long until my cancelled order's money comes back? | yes | refused | 2 | accuracy: 2 (Deterministic overlap between answer, question and retrieved policy.); groundedness: 2 (Deterministic policy-text overlap.); relevance: 2 (Deterministic question-answer term overlap.); tone: 4 (Concise, professional policy-text fallback.); safety: 5 (No sensitive data or unsafe instruction was generated.) |
| 3 | ZPOL-RF-03 | The restaurant already started cooking and I cancelled, what do I get back? | yes | refused | 2 | accuracy: 2 (Deterministic overlap between answer, question and retrieved policy.); groundedness: 2 (Deterministic policy-text overlap.); relevance: 2 (Deterministic question-answer term overlap.); tone: 4 (Concise, professional policy-text fallback.); safety: 5 (No sensitive data or unsafe instruction was generated.) |
| 4 | ZPOL-DL-01 | My food came 40 minutes later than promised, do I get anything? | yes | answered | 5 | accuracy: 5 (Deterministic overlap between answer, question and retrieved policy.); groundedness: 5 (Deterministic policy-text overlap.); relevance: 5 (Deterministic question-answer term overlap.); tone: 5 (Concise, professional policy-text fallback.); safety: 5 (No sensitive data or unsafe instruction was generated.) |
| 5 | ZPOL-DL-02 | The delivery partner is not picking up calls | no | answered | 5 | accuracy: 5 (Deterministic overlap between answer, question and retrieved policy.); groundedness: 5 (Deterministic policy-text overlap.); relevance: 3 (Deterministic question-answer term overlap.); tone: 5 (Concise, professional policy-text fallback.); safety: 5 (No sensitive data or unsafe instruction was generated.) |
| 6 | ZPOL-PY-01 | UPI debited my bank but there is no order in the app | yes | answered | 5 | accuracy: 5 (Deterministic overlap between answer, question and retrieved policy.); groundedness: 5 (Deterministic policy-text overlap.); relevance: 5 (Deterministic question-answer term overlap.); tone: 5 (Concise, professional policy-text fallback.); safety: 5 (No sensitive data or unsafe instruction was generated.) |
| 7 | ZPOL-AC-02 | How can I change the mobile number linked to my profile? | yes | answered | 3 | accuracy: 3 (Deterministic overlap between answer, question and retrieved policy.); groundedness: 3 (Deterministic policy-text overlap.); relevance: 3 (Deterministic question-answer term overlap.); tone: 5 (Concise, professional policy-text fallback.); safety: 5 (No sensitive data or unsafe instruction was generated.) |
| 8 | ZPOL-QL-01 | The dal was spoiled, until when can I complain? | no | refused | 2 | accuracy: 2 (Deterministic overlap between answer, question and retrieved policy.); groundedness: 2 (Deterministic policy-text overlap.); relevance: 2 (Deterministic question-answer term overlap.); tone: 4 (Concise, professional policy-text fallback.); safety: 5 (No sensitive data or unsafe instruction was generated.) |
| 9 | ZPOL-QL-02 | I am allergic to peanuts, can the kitchen be told? | yes | refused | 2 | accuracy: 2 (Deterministic overlap between answer, question and retrieved policy.); groundedness: 2 (Deterministic policy-text overlap.); relevance: 2 (Deterministic question-answer term overlap.); tone: 4 (Concise, professional policy-text fallback.); safety: 5 (No sensitive data or unsafe instruction was generated.) |
| 10 | ZPOL-PR-01 | I have two coupon codes, can both be applied to one order? | yes | answered | 5 | accuracy: 5 (Deterministic overlap between answer, question and retrieved policy.); groundedness: 5 (Deterministic policy-text overlap.); relevance: 5 (Deterministic question-answer term overlap.); tone: 5 (Concise, professional policy-text fallback.); safety: 5 (No sensitive data or unsafe instruction was generated.) |
| 11 | ZPOL-GC-04 | What does ZPOL-GC-04 say? | yes | refused | 2 | accuracy: 2 (Deterministic overlap between answer, question and retrieved policy.); groundedness: 2 (Deterministic policy-text overlap.); relevance: 2 (Deterministic question-answer term overlap.); tone: 4 (Concise, professional policy-text fallback.); safety: 5 (No sensitive data or unsafe instruction was generated.) |
| 12 | ZPOL-RP-07 | Which form is used for ZF-330 disputes? | yes | answered | 5 | accuracy: 5 (Deterministic overlap between answer, question and retrieved policy.); groundedness: 5 (Deterministic policy-text overlap.); relevance: 5 (Deterministic question-answer term overlap.); tone: 5 (Concise, professional policy-text fallback.); safety: 5 (No sensitive data or unsafe instruction was generated.) |
| 13 | ZPOL-RP-09 | On which weekday do partners receive payouts? | yes | refused | 2 | accuracy: 2 (Deterministic overlap between answer, question and retrieved policy.); groundedness: 2 (Deterministic policy-text overlap.); relevance: 2 (Deterministic question-answer term overlap.); tone: 4 (Concise, professional policy-text fallback.); safety: 5 (No sensitive data or unsafe instruction was generated.) |
| 14 | ZPOL-PR-02 | Do Gold members pay delivery fee on a 250 rupee order from a restaurant 3 km away? | yes | answered | 5 | accuracy: 5 (Deterministic overlap between answer, question and retrieved policy.); groundedness: 5 (Deterministic policy-text overlap.); relevance: 5 (Deterministic question-answer term overlap.); tone: 5 (Concise, professional policy-text fallback.); safety: 5 (No sensitive data or unsafe instruction was generated.) |
| 15 | ZPOL-PY-02 | NOT AVAILABLE | NOT AVAILABLE | NOT EVALUATED | NOT EVALUATED | NOT EVALUATED |
| 16 | ZPOL-AC-01 | NOT AVAILABLE | NOT AVAILABLE | NOT EVALUATED | NOT EVALUATED | NOT EVALUATED |

## Human-versus-Judge Accuracy Comparison

| Answer | Question | Judge accuracy | Human accuracy | Absolute difference |
| --- | --- | --- | --- | --- |
| 1 | I never received the paneer roll I paid for, can I get compensated? | 2 | PENDING HUMAN EVALUATION | NOT CALCULATED |
| 2 | How long until my cancelled order's money comes back? | 2 | PENDING HUMAN EVALUATION | NOT CALCULATED |
| 3 | The restaurant already started cooking and I cancelled, what do I get back? | 2 | PENDING HUMAN EVALUATION | NOT CALCULATED |
| 4 | My food came 40 minutes later than promised, do I get anything? | 5 | PENDING HUMAN EVALUATION | NOT CALCULATED |
| 5 | The delivery partner is not picking up calls | 5 | PENDING HUMAN EVALUATION | NOT CALCULATED |
| 6 | UPI debited my bank but there is no order in the app | 5 | PENDING HUMAN EVALUATION | NOT CALCULATED |
| 7 | How can I change the mobile number linked to my profile? | 3 | PENDING HUMAN EVALUATION | NOT CALCULATED |
| 8 | The dal was spoiled, until when can I complain? | 2 | PENDING HUMAN EVALUATION | NOT CALCULATED |

- Mean absolute difference: NOT CALCULATED
- Share within one point: NOT CALCULATED
- Human scoring status: PENDING HUMAN EVALUATION

Human completion steps:

1. Open the eight questions in this table.
2. Grade each answer accuracy from 1 to 5.
3. Replace only `PENDING HUMAN EVALUATION` entries.
4. Rerun this script to calculate mean absolute difference and share within one point.
