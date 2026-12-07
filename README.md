# Dimensionality reduction for two biomedical classification tables

This repository compares PCA, RBF kernel PCA, Gaussian SNE, t-SNE, PCA followed by t-SNE, UMAP, metric MDS, PCoA, and Isomap. The full notebook also evaluates LLE and PCA + UMAP. A fixed logistic regression classifier tests whether each two-dimensional embedding retains information useful for a binary decision. It reports predictive performance, parameter sensitivity, and process CPU time. The [detailed model summary](docs/MODEL_SUMMARY.md), report, and slides explain the results.

## New: metaheuristic feature selection

A separate, measured wrapper study compares **GA, binary PSO, DE, GA + PSO, and GA + DE** with a full-feature logistic-regression baseline on the same two datasets. Feature masks are chosen using training-only inner folds; the shared held-out records are used for evaluation. The methods have the same attempted search budget and two sparsity settings. See the [methods and results document](docs/METAHEURISTIC_FEATURE_SELECTION.md), [self-contained Kaggle notebook](kaggle/metaheuristic_feature_selection.ipynb), figures and per-run files in `results/feature_selection/`, and the updated [presentation](deliverables/AML_presentation_metaheuristic.pptx). The feature-selection study uses selected original features and must be read separately from the earlier 2D embedding study.

The [methodology diagrams](docs/METHODOLOGY_DIAGRAMS.md) show the separate split rules for both datasets and explain which model paths can be compared directly. The presentation contains editable diagram slides with the measured AUC, feature-count, and CPU tradeoffs.

## Paper adaptation: RLWOA-SOFL

The project also implements a transparent **adaptation** of Anter and Zhang's 2023 RLWOA-SOFL paper on the same two tables. It compares standard whale optimization, an agent-adaptive neural search policy, balanced logistic regression, and an online fuzzy-prototype classifier. The source study used fMRI pain data; these runs use the existing melanoma and blood-cell anomaly endpoints and are not a reproduction of its clinical results. See the [paper concept, implementation, and interpretation document](docs/PAPER_ADAPTATION.md), `src/paper_rlwoa_sofl.py`, and `results/paper_rlwoa_sofl/`. The [three-part presentation](deliverables/AML_presentation_paper_adaptation.pptx) covers dimensionality reduction, metaheuristic selection, and the paper adaptation. Its closing section diagrams the paper's seven sections and adds measured AUC, loss, threshold metrics, feature count, CPU, ROC, confusion, convergence, and sparsity-sensitivity figures before the final synthesis.

```powershell
python src/feature_selection.py --seeds 3 --train-n 750 --test-n 300 --penalties 0.02,0.05 --population 8 --generations 6
python src/plot_feature_selection.py
```

## Study data

1. **HAM10000**: 10,015 lesion images represented by the Kaggle 8 × 8 RGB pixel CSV (192 pixel features). The binary endpoint is melanoma (`mel`) versus every other HAM10000 diagnosis. `HAM10000_metadata.csv` supplies `lesion_id` for group-separated evaluation. This compressed representation is useful for a tractable algorithm comparison but loses clinical image detail. The source is [Skin Cancer MNIST HAM10000](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000), based on the [HAM10000 paper](https://arxiv.org/abs/1803.10417). Kaggle labels its mirror CC BY-NC-SA 4.0. Check the original data terms before reuse.
2. **Blood Cell Anomaly Detection 2025**: 5,880 records, 22 selected measured morphology, color, and routine blood-count variables. The endpoint is `anomaly_label`. Direct target proxies (`cell_type`, `disease_category`, and anomaly/confidence scores) are excluded. The [Kaggle source](https://www.kaggle.com/datasets/alitaqishah/blood-cell-anomaly-detection-2025) does not provide a patient identifier or independently verified cohort provenance in the downloaded table. Therefore, its row-level split cannot establish patient-level generalization. Results are methodological demonstrations, not diagnostic claims.

No raw dataset is committed. `data/download_data.py` fetches the three required public source files, validates archive extraction, and prints SHA-256 hashes. It intentionally has no Fashion-MNIST dependency.

## Reproduce

Tested on Windows with Python 3.13. From the repository root:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python data/download_data.py
python src/benchmark.py --seeds 3 --train-n 750 --test-n 300
python src/analyze.py
```

The parameters above reproduce the accompanying pilot. Increase `--seeds`, `--train-n`, and `--test-n` for a larger study; runtime grows quickly for SNE and t-SNE. `results/protocol.json` records the run sizes and UMAP compilation warmup. `results/runs.csv` has every setting and split. `results/raw/` contains test labels, scores, predictions, and test embeddings; it is gitignored to keep the public repository small. The source data and outputs contain no patient names, but verify terms before publishing data-derived artifacts.

## Evaluation protocol

- The same split and test records are used for every method and setting within a dataset and seed. HAM10000 uses `GroupShuffleSplit` on `lesion_id`; blood-cell records use stratified row splits because no patient ID is available.
- Training and test sets are subsampled with class stratification. Standardization fits only on the training subset. The 2D embedding fits only on training observations.
- PCA, kernel PCA, UMAP, and Isomap use their native test transforms. Gaussian SNE, t-SNE, and MDS lack native transforms in the chosen implementations, so a five-neighbor distance-weighted regressor maps unseen samples into the training embedding. This approximation is part of the measured pipeline and should be interpreted as such. PCoA uses a Gower out-of-sample extension.
- A class-balanced logistic regression is fitted to each training embedding. The 0.5 threshold is fixed in advance. ROC AUC and log loss use held-out probabilities. CPU seconds use `time.process_time()` for embedding, test transform, classifier fit, and prediction. UMAP's first Numba compilation is warmed separately and reported in the protocol.
- The primary comparison uses setting A for each method. Setting B is a sensitivity check; selecting the best setting on the test set would bias performance upward.

| Method | Setting A | Setting B |
|---|---|---|
| PCA | whiten false | whiten true |
| Kernel PCA | RBF gamma = 0.5 / features | RBF gamma = 2 / features |
| Gaussian SNE | perplexity 15 | perplexity 30 |
| t-SNE | perplexity 15 | perplexity 30 |
| PCA + t-SNE | PCA to up to 30 features, perplexity 15 | same, perplexity 30 |
| UMAP | 15 neighbors | 30 neighbors |
| Metric MDS | 80 iterations | 150 iterations |
| PCoA | Cosine distance | Manhattan distance |
| Isomap | 10 neighbors | 25 neighbors |

PCoA is classical multidimensional scaling of a distance matrix. Its result depends on that distance; Euclidean PCoA would largely duplicate PCA, so the primary setting uses cosine distance.

## Metrics and statistics

Positive means melanoma for HAM10000 and anomaly for the blood-cell table. Sensitivity equals recall. Precision is positive predictive value. Error is `1 - accuracy`. F-measure is F1. Cohen's kappa corrects agreement for chance. Informedness is `sensitivity + specificity - 1`. Markedness is `precision + negative predictive value - 1`. Each run records the 2 × 2 confusion matrix, ROC AUC, and held-out classifier log loss.

**FROC AUC is not estimable from these files.** FROC requires lesion locations and scored candidate detections per image so sensitivity can be plotted against false positives per image. One class label and one score per record produce an ROC curve, not a valid free-response ROC. The report includes an applicability figure rather than a fabricated FROC value.

`src/analyze.py` calculates exploratory paired t tests and Wilcoxon signed-rank tests for AUC against PCA, Holm-adjusted paired t p values, repeated-measures ANOVA, a descriptive MANOVA of AUC and log loss, and a McNemar large-sample z statistic on the first shared test split. Three repeated splits have low inferential power and share training observations. The MANOVA treats repeated observations as independent and must **not** be used for confirmatory inference. The methods are included for transparent comparison, not significance claims.

## Research limitations

This is a small, explicitly preliminary computational comparison. Its lower-resolution lesion representation, two-dimensional bottleneck, approximated t-SNE/SNE test transforms, absence of a patient-level blood split, limited repeated splits, and no external validation prevent clinical conclusions or a Q1-ready manuscript claim. A journal submission would require a registered endpoint, larger nested validation, external cohorts, uncertainty intervals, robust baselines, data provenance checks, and lesion-level detection annotations for FROC.

## Files

- `src/benchmark.py`: data checks, split, embeddings, metrics, timing.
- `src/analyze.py`: summaries, figures, statistical comparisons.
- `data/download_data.py`: source acquisition and hashes.
- `results/`: measured CSV tables, protocol, figures, and statistical outputs.
- `deliverables/`: research report and presentation.
- `kaggle/`: Kaggle notebook handoff instructions.
- `docs/MODEL_SUMMARY.md`: classifier, splits, transforms, interpretation, and limitations.
- `docs/METAHEURISTIC_FEATURE_SELECTION.md`: search protocol, measured results, and interpretation.
- `docs/METHODOLOGY_DIAGRAMS.md`: dataset workflows and model-path comparison.
- `docs/PAPER_ADAPTATION.md`: RLWOA-SOFL concepts, differences from the fMRI paper, and measured two-dataset interpretation.
- `src/paper_rlwoa_sofl.py` and `src/plot_paper_adaptation.py`: paper-inspired search/classification benchmark and figures.
- `kaggle/paper_rlwoa_sofl.ipynb`: self-contained two-dataset paper-adaptation notebook.
- `docs/IMAGE_FEATURE_ENGINEERING_STUDY.md`: methods, measured HAM10000 image-feature results, interpretation, and limitations.
- `src/image_feature_study.py` and `src/plot_image_feature_study.py`: reproducible GLCM, LBP, Gabor, Haar, CNN, and SIFT-feasibility analysis.
- `results/image_features/`: per-run metrics, predictions, CPU timings, figures, and a real RGB sample reconstructed from the HAM10000 pixel CSV.
- `deliverables/AML_image_feature_engineering.pptx`: new 22-slide image-feature presentation with diagrams and speaker notes.

The first image-feature experiment uses the HAM10000 8×8 RGB pixel table. Its separate documentation records the exact evaluation protocol and limitations.

## Original blood-cell RGB image study

The follow-up study uses a **separate, real microscopy image dataset**, [Blood Cell Images](https://www.kaggle.com/datasets/paultimothymooney/blood-cells). It analyzes 294 original 640×480 RGB scenes labeled neutrophil or eosinophil and excludes the 12,500 augmented derivative images. See [the full data and method flow](docs/BLOOD_IMAGE_FEATURE_STUDY.md), the [new presentation](deliverables/AML_original_blood_image_features.pptx), and `results/blood_image_features/` for measured results and a genuine RGB sample. Run `python data/download_blood_images.py`, `python src/blood_image_feature_study.py`, and `python src/plot_blood_image_features.py` to reproduce it. The raw image archive is gitignored.

Source datasets retain their own licenses and must be cited separately.
