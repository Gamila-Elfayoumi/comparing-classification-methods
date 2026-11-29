# Presenter guide: tree pruning, RBF network, and backpropagation MLP

Use this as a spoken script for the updated PowerPoint. The 26 slide notes in the deck contain the same talk track. A comfortable pace is about 18–22 minutes, followed by questions. Say “positive class” when comparing datasets: it means melanoma in HAM10000 and anomaly in the blood-cell data. All quoted values are means across three outer test splits.

## Slide 01: Decision tree pruning and neural classifiers

“Good morning. This presentation answers two questions from Lecture 6 using the same two biomedical datasets. First, what happens to decision-tree error when we prune the tree? Second, how does a Gaussian radial basis function network compare with a feedforward multilayer perceptron trained by backpropagation, including CPU cost? I will explain the record structure and leakage-safe evaluation before showing the results. I will also distinguish low classification error from good detection of the positive class, because those can disagree when one class is uncommon.”

## Slide 02: Two questions from Lecture 6

“The lecture first discusses tree overfitting, error estimation, and post-pruning. It then introduces the three-layer RBF network and explains how to choose its centers and widths. I implemented both topics. The MLP is an explicit comparison model: unlike the RBF network, it changes its hidden weights through backpropagation. All four model conditions use the same outer test records for a given dataset and seed. That pairing is important, because differences should come from the methods rather than from different test samples.”

## Slide 03: Datasets and positive classes

“HAM10000 provides a compact 8-by-8 RGB image representation. Flattening gives 192 numerical pixel inputs, and melanoma is the positive class. Its metadata contains lesion IDs, so images from the same lesion cannot be split between training and test. The blood-cell table contains 22 measured morphology, color, and routine blood-count variables. Anomaly is positive. We remove the ID and label-related scores from predictors. The blood data do not give patient IDs, so this experiment cannot establish performance on entirely new patients.”

## Slide 04: What one record contains

“Here is the data structure. In HAM10000, one row of the pixel CSV is an 8-by-8-by-3 image flattened into 192 values. The matching metadata row tells us the diagnosis and lesion ID. Diagnosis becomes the target, and lesion ID is used only for splitting. Neither is a predictor. In the blood data, one row is a cell described by 22 measured features. We use `cell_id` only to check uniqueness, and `anomaly_label` is the target. Disease category and model or labeller scores are excluded because they could reveal the answer.”

## Slide 05: From source files to model matrices

“For HAM10000, we read the pixel and metadata CSVs together and verify their row alignment. We divide pixel intensities by 255, build a binary melanoma label, and retain lesion ID as a grouping variable. This yields an X matrix with 192 columns, a target vector y, and a group vector. For blood cells, we check duplicate IDs and missing values in the selected fields, then build X with 22 measured columns and y from the anomaly label. This explicit separation of X, y, and group avoids accidental target leakage.”

## Slide 06: Leakage-safe split and preprocessing

“Each seed creates an outer train/test split, then a 750-record training sample and a 300-record test sample. HAM10000 uses lesion groups; blood cells use stratified rows. The orange test set remains untouched during model selection. Inside the 750 training records, two folds choose the pruning parameter or neural hidden size. We then refit on all 750 and evaluate once on the 300 test records. StandardScaler is fitted only on training data for neural models. Test data receive that already-fitted transformation. Trees use their measured inputs without scaling.”

## Slide 07: One split from features to reported results

“The same training matrix branches into an unpruned or pruned tree, an RBF network, and an MLP. Each branch uses its own training procedure, but all predict probabilities for the same held-out test rows. A fixed 0.5 threshold produces the confusion matrix, error rate, precision, and recall. ROC AUC and average precision summarize the probability ranking across thresholds. CPU time includes the inner parameter search, final refit, and test prediction. We repeat the entire procedure for three seeds, then report mean and standard deviation.”

## Slide 08: Evaluation protocol

“This is the protocol in three steps. First, create the outer test split. Second, tune only inside training data. Third, refit and score the held-out records. The test labels are never used to choose alpha, number of centers, or hidden units. This matters because choosing a setting from test results would make the reported result too optimistic. We use a single numerical thread and measure process CPU time. These time values compare this particular implementation on this machine; they are not universal runtime benchmarks.”

## Slide 09: Task 1: tree error and pruning

“The full tree uses Gini impurity and balanced class weights. A deep tree can fit training details that do not generalize. Cost-complexity pruning penalizes excessive tree size through alpha. We try eight alpha values in two inner folds, selecting the one with lowest balanced error; a tie favors fewer leaves. Balanced error gives the positive and negative classes equal weight. After refitting, ordinary test error is false positives plus false negatives divided by 300. These two errors answer different questions, which helps explain the pruning result.”

## Slide 10: Pruning reduces tree size but can raise error

“Each dot is a held-out split, with its seed printed beside it. Moving left means a smaller tree; moving down means lower test error. HAM10000 pruning moves strongly left but also upward in all three splits: the tree becomes simpler yet less accurate by ordinary error. Blood-cell effects vary by seed. The conclusion is deliberately narrow: pruning controls complexity, but this chosen criterion and sample size did not guarantee better held-out error. We should not call a smaller tree automatically better.”

## Slide 11: Pruning strength is chosen inside training

“This figure shows mean inner-fold balanced error for each alpha. The model selects alpha before seeing the held-out test set. A larger alpha usually removes more branches; an excessively large value can remove useful distinctions. The minimum validation balanced error is therefore a reasonable training-only choice, but it does not guarantee the minimum ordinary test error. HAM10000 has relatively few melanoma examples in each fold, so the validation estimate is noisy. This helps explain the high variation in pruned-tree outcomes.”

## Slide 12: Task 2: Gaussian RBF network

“An RBF network has input, hidden, and output layers. We standardize inputs, then K-means places 16, 32, or 64 centers in feature space. Each hidden unit responds strongly to records near its center and weakly to distant records. Following the lecture, each unit width is the root-mean-square distance to its three nearest other centers. Its Gaussian activation is exponential of negative squared distance divided by twice the squared width. Logistic regression learns the output weights. The centers and widths are learned from training data only.”

## Slide 13: Task 2: feedforward MLP

“The MLP also receives standardized inputs, but its hidden representation is learned differently. One ReLU hidden layer contains 16, 32, or 64 units. Backpropagation calculates how each weight contributes to the loss, and Adam updates both hidden and output weights. We use a maximum of 180 epochs, batch size 64, L2 regularization, and early stopping with an internal training-only validation subset. The inner folds select size by average precision, matching the RBF size-selection criterion.”

## Slide 14: Held-out classification error

“Error rate is the fraction of wrong decisions at the 0.5 threshold. On HAM10000, MLP has the lowest mean error, 11.2%. That alone is not a sufficient conclusion: melanoma is uncommon, so a model that predicts very few positives can have low error while missing many cases. On blood cells, the errors are closer: MLP 12.9%, unpruned tree 13.4%, RBF 14.3%, and pruned tree 14.8%. The bars show the mean and the whiskers show standard deviation over three splits, not a confidence interval.”

## Slide 15: Melanoma and anomaly recall

“Recall asks: of all true positive cases, how many did we detect? On HAM10000, RBF recall is 72.9%, while MLP recall is only 20.3% at threshold 0.5. The apparent error-rate winner therefore misses most melanoma cases. On blood cells, the RBF also has higher recall than MLP, 74.3% versus 66.3%. Higher recall can come at the cost of more false alarms. The best operating point depends on the application and would require threshold selection inside training data.”

## Slide 16: Precision of positive predictions

“Precision asks: among cases called positive, how many are truly positive? On HAM10000, the RBF network has only 21.2% precision, so its higher recall is bought with many false alarms. The MLP reaches 51.3% precision but makes far fewer positive calls. On blood cells, MLP precision is 91.0%, higher than RBF at 79.6%. Precision and recall must be discussed together. A single accuracy number conceals this tradeoff, especially when the positive class is uncommon.”

## Slide 17: Precision–recall area

“Average precision summarizes how well positive cases are ranked across score thresholds. It is more informative than a single thresholded precision value when class balance matters. For HAM10000, MLP average precision is 0.390 versus RBF 0.271. This suggests the MLP's probability ordering is better even though its fixed-threshold recall is low. A different, properly validated threshold may improve that operating point. For blood cells, RBF has a small average-precision lead, 0.879 versus 0.854, across these three splits.”

## Slide 18: ROC AUC across shared splits

“ROC AUC measures ranking by true-positive rate versus false-positive rate over thresholds. On HAM10000, MLP is 0.793 and RBF is 0.774. On blood cells, RBF leads at 0.905 compared with MLP at 0.876. ROC AUC and average precision answer ranking questions, while error, precision, and recall at 0.5 answer an operating-point question. I would avoid saying that one model is universally best. Its apparent advantage changes with the dataset and the metric.”

## Slide 19: Held-out ROC and precision–recall curves

“These are the curves for seed 11 only, shown to make the summary metrics tangible. The left column shows ROC; the right column shows precision against recall. The blood-cell RBF curve is generally stronger in ranking. The HAM precision–recall curves show how difficult positive detection is with these compact pixels. We should not choose a threshold by looking at these held-out curves. The bars on previous slides summarize all three splits; this figure is an illustration of one of them.”

## Slide 20: Confusion matrices at threshold 0.5

“A confusion matrix gives the actual counts behind the metrics. Rows are true labels and columns are predictions. In HAM seed 11, the RBF finds 23 melanoma cases and misses 11, but creates 89 false positives. The MLP finds only 4 and misses 30, while creating 5 false positives. That is the clearest view of the sensitivity-versus-false-alarm tradeoff. For blood cells on the same seed, RBF finds 73 anomalies and MLP finds 59; MLP creates fewer false positives.”

## Slide 21: CPU cost includes hyperparameter search

“The timing includes all two-fold size or alpha comparisons, final fitting, and test prediction, measured as process CPU time under one numerical thread. On blood cells, RBF averages 0.135 seconds per split versus 0.365 seconds for MLP. HAM10000 RBF and MLP are closer at 0.292 and 0.250 seconds. The pruned tree costs more than the unpruned tree because it tries multiple alpha values. These runs are small, so timer granularity and hardware matter; I describe the direction of this comparison rather than claiming general speed superiority.”

## Slide 22: MLP optimization loss

“The MLP training loss typically falls as Adam updates the weights. This shows that optimization is proceeding, but falling training loss does not prove test generalization or useful positive-case detection. The plots end at different epochs because early stopping can halt the model. RBF output weights are fitted with a separate logistic solver, so this MLP epoch-loss curve is not a like-for-like learning curve for RBF. Our fair comparison is the held-out metrics and end-to-end CPU cost.”

## Slide 23: Model-size sensitivity

“The inner folds compare 16, 32, and 64 RBF centers or MLP hidden units using average precision. Increasing size can improve representation but also increase computation or overfitting. The curves show validation behavior, with variation across folds and seeds. Selection happens before the outer test labels are opened. A model size that looks best on this small inner sample may be unstable; future work should use more independent groups and a broader, prespecified search grid.”

## Slide 24: Interpretation: HAM10000 melanoma

“For HAM10000, we see three distinct lessons. The MLP's 11.2% error is attractive but it detects only 20.3% of melanomas at threshold 0.5. The RBF detects 72.9% but has 21.2% precision and 34.0% error. Pruning cuts the mean tree from 68 to 18 leaves but raises test error from 18.7% to 34.0%. I would not recommend any of these as a diagnostic tool. The compact 8-by-8 representation, small experimental sample, and threshold choice limit conclusions.”

## Slide 25: Interpretation: blood-cell anomaly

“On blood cells, the MLP has the lowest error at 12.9% and highest precision at 91.0%. The RBF has higher recall, higher ROC AUC, slightly higher average precision, and less CPU time in this implementation. Pruning reduces tree complexity substantially but slightly raises mean error. This is a useful method comparison, but the table has no patient ID. If several cells came from one person, a row-level split could make generalization look better than patient-level evaluation. That limitation must be resolved before clinical claims.”

## Slide 26: Conclusions and reproducibility

“The experiments answer the lecture tasks without forcing a winner. Pruning can simplify a tree yet worsen held-out error. The RBF network gives local, center-based responses; the MLP learns its hidden features by backpropagation. Their ranking, thresholded performance, and CPU cost differ by dataset. All splits, settings, predictions, and figures are saved in the repository so this comparison can be rerun. My next step would be larger group-independent evaluation and training-only threshold calibration. With just three outer splits, I would treat statistical differences as exploratory.”

## Questions the examiner may ask

**Why is a low HAM10000 error rate not enough?** The positive class is uncommon. The MLP can make few positive calls, which lowers overall errors while missing many melanomas. Quote its 20.3% recall alongside 11.2% error.

**Why separate lesions?** Multiple images may describe one lesion. If the same lesion appears in training and test, the model may recognize lesion-specific patterns and inflate held-out performance.

**Why did pruning make the HAM result worse?** Inner balanced error preferred a simpler tree, but ordinary held-out error penalizes all wrong cases equally. The small melanoma count makes inner estimates noisy, and one split selected a two-leaf tree.

**Is the RBF network an RBF-kernel SVM?** No. It is an explicit three-layer network: K-means centers, Gaussian hidden activations with learned widths, and fitted output weights.

**What is the key RBF–MLP difference?** RBF hidden units respond locally around centers estimated by clustering. The MLP's hidden weights are changed by backpropagation to minimize loss.

**What does the CPU number include?** Two-fold parameter search, refit on all 750 training records, and prediction for 300 held-out records, on one numerical thread. It is process CPU time for this implementation and machine.

**Why no significance claim?** Three related outer splits give a useful pilot comparison but do not establish stable population-level differences. Dataset and group limitations dominate any small p-value exercise.
