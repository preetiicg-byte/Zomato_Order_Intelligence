# Part B - Neural Cancellation Challenger

## 17. Architecture

- Input features: 29
- Hidden layer 1: 64 units
- Batch normalization: 64 units before ReLU
- Hidden layer 2: 32 units
- Batch normalization: 32 units before ReLU
- Output: 1 unit, linear logits
- Initialization: He (Kaiming normal) for all linear weights
- Formula parameter count: 4225
- `sum(p.numel())` parameter count: 4225
- Parameter counts equal: yes

## 18. Loss and Optimizer

- Fit-subset positive count: 405
- Fit-subset negative count: 7249
- Positive class weight: 17.898765
- Loss: `BCEWithLogitsLoss` with positive-class weighting
- Optimizer: Adam
- Learning rate: 0.001

## 19. Validation and Training

- Training/validation split: 80/20 of Stage 2 training data
- Stratified: yes; seed=42
- Mini-batch size: 256
- Training DataLoader shuffles rows
- Evaluation uses gradient tracking disabled

## 20. Training History

| Epoch | Training loss | Validation PR-AUC | Learning rate |
| --- | --- | --- | --- |
| 1 | 1.50369340 | 0.08130767 | 0.0010000000 |
| 2 | 1.26585781 | 0.09809040 | 0.0010000000 |
| 3 | 1.20272148 | 0.10489238 | 0.0010000000 |
| 4 | 1.16120086 | 0.10561941 | 0.0010000000 |
| 5 | 1.12712164 | 0.11760672 | 0.0010000000 |
| 6 | 1.09606626 | 0.11716615 | 0.0010000000 |
| 7 | 1.07591646 | 0.11724539 | 0.0010000000 |
| 8 | 1.05915508 | 0.11902199 | 0.0010000000 |
| 9 | 1.03913698 | 0.13111722 | 0.0010000000 |
| 10 | 1.02425729 | 0.12918047 | 0.0010000000 |
| 11 | 1.00632489 | 0.12550875 | 0.0010000000 |
| 12 | 0.99539615 | 0.12185486 | 0.0010000000 |
| 13 | 0.97974634 | 0.12184249 | 0.0010000000 |
| 14 | 0.96579483 | 0.12759986 | 0.0005000000 |
| 15 | 0.95512556 | 0.12576909 | 0.0005000000 |
| 16 | 0.94569638 | 0.12158375 | 0.0005000000 |
| 17 | 0.93905753 | 0.12242834 | 0.0005000000 |

- Best epoch: 9
- Best validation PR-AUC: 0.13111722
- Maximum 60 epochs: yes
- Training stopped after: 17 epochs
- Early-stopping patience: 8
- Saved weights: `models/cancel_mlp.pt`
- Saved weight size: 23349 bytes (0.022 MB)
- Reload maximum validation-logit difference: 0.0000000000
- Reload assertion (< 1e-6): passed

## 21. Test Comparison

- Shared Stage 2 threshold: 0.14

| Model | Precision | Recall | F1 | PR-AUC | ROC-AUC | Cost/1,000 |
| --- | --- | --- | --- | --- | --- | --- |
| Stage 2 logistic | 0.220779 | 0.267717 | 0.241993 | 0.183621 | 0.740022 | 5418.060201 |
| Neural challenger | 0.055349 | 0.937008 | 0.104523 | 0.159288 | 0.695917 | 13137.541806 |

- Stage 2 confusion matrix: [[2145, 120], [93, 34]]
- Neural confusion matrix: [[234, 2031], [8, 119]]

### Recommendation

The Stage 2 logistic pipeline should be served. It has the lower test operating cost and remains substantially more interpretable for operations teams, while the neural challenger adds training and serving complexity without a sufficient accuracy or cost advantage.
