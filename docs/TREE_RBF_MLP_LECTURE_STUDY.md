# Decision tree pruning and neural classifiers on two biomedical datasets

## Introduction

This study implements the two tasks in the supplied *Lecture 6 - Machine Learning Problems-RBF.pdf*: decision tree error estimation and post-pruning (pp. 14–20), then a radial basis function (RBF) network (pp. 28–37). A feedforward multilayer perceptron (MLP) trained by backpropagation provides the neural comparison. The tasks use the same two datasets and shared outer test splits. These are exploratory machine-learning results, not medical diagnostic claims.

## Datasets and preprocessing

| Dataset | Input | Positive class | Split rule |
|---|---|---|---|
| HAM10000 | 192 normalized values from 8×8 RGB images | Melanoma | Separate `lesion_id` groups |
| Blood Cell Anomaly Detection 2025 | 22 measured morphology, color, and blood-count features | Anomaly | Stratified rows; patient IDs are unavailable |

The blood-cell experiment excludes IDs, disease category, and model/labeller scores that could reveal the target. Each of three seeds (11, 23, 37) supplies 750 training and 300 test records. The HAM10000 image and metadata rows are checked for alignment. Neural scalers, RBF centers, and all hyperparameter choices are fitted inside training data only. Trees require no scaling.

## Task 1: error rate and pruning

A balanced-weight Gini CART tree is grown without a complexity penalty. For the pruned version, two inner folds choose `ccp_alpha` from 0, 0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, and 0.1 by mean **balanced error**. Ties favor the tree with fewer leaves. This is cost-complexity post-pruning. The final model is refitted on the entire outer training set. Ordinary held-out error is `(FP + FN) / N`.

Balanced error guides selection because melanoma is uncommon. It differs from ordinary error. As a result, the alpha selected inside training need not minimize ordinary held-out error.

## Task 2: RBF network and backpropagation MLP

The RBF model has a standardized input, a Gaussian hidden layer, and a logistic output. K-means finds 16, 32, or 64 centers. For each center, the width is the root-mean-square distance to its three nearest other centers, following the lecture's width rule. Activation is `exp(-||x-c_j||² / (2r_j²))`. Balanced logistic regression learns output weights. Center locations and widths are estimated from the current training fold, while output weights are supervised.

The MLP has one ReLU hidden layer with 16, 32, or 64 units. Adam uses backpropagation to update hidden and output weights. Settings: batch size 64, learning rate 0.001, maximum 180 epochs, L2 `alpha=0.001`, and early stopping after 12 stagnant epochs with an internal 15% training-only validation subset. Both models select hidden size by mean average precision over two inner folds. The test threshold is fixed at 0.5.

CPU time uses `time.process_time()` with one numerical thread. The reported end-to-end time includes inner tuning, final fit, and test prediction. Times are hardware-specific and short enough to have coarse timer resolution on Windows.

## Held-out results

Mean over three shared outer splits; CPU is seconds per split, including tuning. Error, precision, and recall use the fixed 0.5 threshold. Average precision is area under the precision–recall step curve.

| Dataset | Model | Error | Precision | Recall | Average precision | ROC AUC | CPU s |
|---|---|---:|---:|---:|---:|---:|---:|
| HAM10000 | Unpruned tree | 0.187 | 0.173 | 0.168 | 0.130 | 0.532 | 0.052 |
| HAM10000 | Pruned tree | 0.340 | 0.172 | 0.477 | 0.149 | 0.559 | 0.349 |
| HAM10000 | RBF network | 0.340 | 0.212 | 0.729 | 0.271 | 0.774 | 0.292 |
| HAM10000 | MLP backprop | 0.112 | 0.513 | 0.203 | 0.390 | 0.793 | 0.250 |
| Blood cell | Unpruned tree | 0.134 | 0.793 | 0.788 | 0.693 | 0.845 | 0.010 |
| Blood cell | Pruned tree | 0.148 | 0.765 | 0.795 | 0.780 | 0.872 | 0.062 |
| Blood cell | RBF network | 0.143 | 0.796 | 0.743 | 0.879 | 0.905 | 0.135 |
| Blood cell | MLP backprop | 0.129 | 0.910 | 0.663 | 0.854 | 0.876 | 0.365 |

### Interpretation

For HAM10000, the MLP has the lowest error, but its 0.203 melanoma recall means it misses most positive cases at threshold 0.5. The RBF network reaches 0.729 recall, but its 0.212 precision implies many false alarms. Thus no single thresholded metric captures the clinical tradeoff. The MLP's higher average precision (0.390 versus 0.271) indicates better overall positive-case ranking in these splits.

Pruning reduces HAM10000 tree size from 68 to 18 mean leaves, yet raises ordinary test error from 0.187 to 0.340. One split prunes to two leaves. The method simplifies the tree but overprunes under this validation criterion and sample size. On blood cells, pruning reduces leaves from 53 to 18; mean error changes from 0.134 to 0.148, with mixed effects across individual splits.

For blood cells, the RBF model has slightly higher average precision and ROC AUC than the MLP, while using about 0.135 versus 0.365 CPU seconds. The MLP has the lowest error and highest precision, while RBF has higher recall. The comparison is exploratory: three reused datasets/splits are insufficient for broad significance claims, and the blood data cannot establish patient-level generalization.

## Figures and reproduction

The 26-slide deck is `deliverables/RBF_MLP_Tree_Pruning.pptx`. Slides 4–7 contain editable diagrams of record structure, feature construction, preprocessing, and model evaluation. All 26 slides include a speaking script in PowerPoint speaker notes; `docs/RBF_MLP_TREE_PRESENTER_GUIDE.md` contains the same script and anticipated examiner questions. Figures in `results/rbf_mlp/figures/` include error, precision, recall, ROC and PR curves, confusion matrices, CPU, pruning sensitivity, and MLP loss. Run:

```powershell
python src/rbf_mlp_comparison.py
python src/tree_pruning_comparison.py
python src/plot_rbf_mlp_comparison.py
```

The raw datasets must be in `data/ham/` and `data/blood/` as documented in the repository README. Per-run results and predictions are in `results/rbf_mlp/`. The charts and slides use saved results; they do not fabricate metrics.
