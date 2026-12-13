# Part C - Customer Intelligence

## 1. Customer Segmentation

| K | Within-cluster sum of squares | Dunn index |
| --- | --- | --- |
| 2 | 3587.042519 | 0.17404772 |
| 3 | 900.642647 | 0.33418249 |
| 4 | 811.790502 | 0.01084212 |
| 5 | 741.751326 | 0.01376965 |
| 6 | 702.148664 | 0.02816540 |
| 7 | 667.213076 | 0.02816540 |

- Selected K: 3
- Selection justification: the elbow and Dunn index were considered together;
 the normalized elbow score and Dunn index were combined, avoiding a choice
 based on only one metric.

## 2. Segment Profiles and PCA

| Segment | Business name | Size | Mean monthly_orders | Mean avg_order_value_inr | Mean promo_share | Mean late_night_share | Recommended action |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | Late-Night Promo Seekers | 338 | 5.075976 | 647.267929 | 0.150118 | 0.401598 | Use late-night service guarantees and targeted after-hours offers. |
| 1 | Budget-Conscious | 842 | 3.063040 | 280.618480 | 0.100843 | 0.054454 | Promote low-ticket bundles and value meals while protecting delivery margins. |
| 2 | Promotion-Responsive Regulars | 620 | 9.007887 | 421.313806 | 0.450790 | 0.097419 | Target time-limited promo campaigns and repeat-order reminders. |

### PCA

| Component | Explained-variance ratio |
| --- | --- |
| 1 | 0.5341052932 |
| 2 | 0.4045734959 |
| 3 | 0.0336991432 |
| 4 | 0.0276220676 |
- Components required for 95% variance: 3
- Explained-variance sum: 1.0000000000

### Two-dimensional PCA Centroid Coordinates

| Segment | Business name | PC1 | PC2 |
| --- | --- | --- | --- |
| 0 | Late-Night Promo Seekers | 1.43395987 | 2.23046275 |
| 1 | Budget-Conscious | -1.51057806 | 0.03980723 |
| 2 | Promotion-Responsive Regulars | 1.26972305 | -1.27002273 |

PCA creates orthogonal axes that maximize variance rather than cluster or marketing meaning.
 Its first components can therefore mix behavioural traits and make the segment profiles
 harder to interpret without the original-feature means.

## 3. Anomaly Detection

| Method | Number flagged | True positives | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| Z-score | 120 | 120 | 1.000000 | 1.000000 | 1.000000 |
| IQR | 156 | 120 | 0.769231 | 1.000000 | 0.869565 |
| Isolation Forest | 120 | 118 | 0.983333 | 0.983333 | 0.983333 |

## 4. Isolation Forest Sensitivity

| Contamination | Number flagged | True positives | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| 0.005 | 60 | 60 | 1.000000 | 0.500000 | 0.666667 |
| 0.01 | 120 | 118 | 0.983333 | 0.983333 | 0.983333 |
| 0.02 | 240 | 120 | 0.500000 | 1.000000 | 0.666667 |

### Deployment Recommendation

**Word count: 47**

Deploy Z-score for basket anomaly screening, using the method's actual F1 of 1.000000; it performed strongest in this comparison. Z-score can fail under strong skew because extreme values mask the mean and inflate the standard deviation. The order_value_inr skew is 10.507337, so these masking conditions are present.

## 5. Item-Based Collaborative Filtering

- Matrix sparsity: 0.91783211
- Interaction matrix dimensions: 2991 users x 80 restaurants
- Global-mean test RMSE: 1.17510476
- Item-based test RMSE: 1.00545019
- Better method: item-based collaborative filtering

The item-based formula uses only the 10 highest-similarity positively similar restaurants
 rated by the user, breaks ties by smaller restaurant_id, and divides the weighted
 centred-rating sum by absolute similarities.

The item-based method is better because the 80 percent fit can exploit limited
 user-specific preference signal, while the observed sparsity is
 0.91783211, so the global mean cannot adapt per user.

### Top-Five Restaurant Recommendations

| User | Recommendations: restaurant_id (predicted rating) |
| --- | --- |
| 1 | 71 (2.469076); 58 (2.343936); 56 (2.288605); 46 (2.282392); 6 (2.278685) |
| 2 | 42 (4.781524); 68 (4.723649); 10 (4.698831); 8 (4.680101); 59 (4.644614) |
| 3 | 1 (4.000000); 11 (4.000000); 12 (4.000000); 13 (4.000000); 14 (4.000000) |
