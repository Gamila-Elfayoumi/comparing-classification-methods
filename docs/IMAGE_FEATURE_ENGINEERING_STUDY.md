# Image feature engineering on HAM10000 RGB pixels

## Study question

The supplied handwritten task lists GLCM, LBP, their combination, Gabor filtering, wavelets, SIFT, SURF, and deep learning feature engineering. This experiment compares the methods that can be evaluated honestly on the repository's available HAM10000 **8×8 RGB CSV**. The RGB sample in the presentation is reconstructed from row 1211, image ID `ISIC_0025964`, diagnosis `mel`. It is enlarged by nearest-neighbor display only; the model input remains 8×8.

The repository's blood-cell file contains 22 numerical measurements and no microscopy images. The user plans to provide a blood-cell image archive and labels. Image-feature results for blood cells are therefore pending; this study does not reshape the tabular rows into fictitious images.

## Data and comparison protocol

The HAM pixel CSV has 10,015 rows, 192 RGB inputs per row, and a label column. The code checks row alignment with `HAM10000_metadata.csv`. Melanoma is the positive class. Three outer seeds (11, 23, 37) create lesion-disjoint 750-record training and 300-record test samples. Every feature method uses the same test records within a seed. A fixed balanced logistic regression with a training-only `StandardScaler` maps each feature set to probabilities. Error, precision, and recall use threshold 0.5. ROC AUC and average precision evaluate ranking across thresholds. CPU time includes feature extraction, model fit, and test prediction under one numerical thread.

| Feature set | Input conversion | Dimension |
|---|---|---:|
| Raw RGB | Flatten 8×8×3 values, divide by 255 | 192 |
| GLCM | Eight gray levels, four spatial offsets; contrast, homogeneity, energy, correlation, entropy | 20 |
| LBP | Radius-one, eight-neighbor uniform-pattern histogram on interior pixels | 10 |
| GLCM + LBP | Concatenate the two vectors | 30 |
| Gabor | Four orientations and two wavelengths; mean and standard deviation of each response | 16 |
| Haar wavelet | Two-level 2D Haar decomposition; mean, SD, and energy of seven bands | 21 |
| CNN embedding | Supervised small CNN, 32-unit penultimate layer | 32 |

The handcrafted methods convert RGB to gray and therefore discard color. The raw baseline and CNN keep three channels. The CNN chooses its training epoch from a lesion-disjoint inner validation partition, refits the same architecture on all outer training records, extracts 32-dimensional representations, and uses the same downstream logistic classifier. Its validation loss is for epoch selection and must not be interpreted as held-out performance.

## Results

Mean over three outer splits. The SD and per-run values are in `results/image_features/summary.csv` and `runs.csv`.

| Feature set | Error | Precision | Melanoma recall | Average precision | ROC AUC | CPU s |
|---|---:|---:|---:|---:|---:|---:|
| Raw RGB | 0.230 | 0.223 | 0.414 | 0.262 | 0.701 | 0.047 |
| GLCM | 0.308 | 0.223 | 0.680 | 0.298 | 0.743 | 0.224 |
| LBP | 0.399 | 0.166 | 0.624 | 0.193 | 0.641 | 0.047 |
| GLCM + LBP | 0.298 | 0.231 | 0.692 | 0.316 | 0.750 | 0.286 |
| Gabor | 0.291 | 0.224 | 0.633 | 0.317 | 0.750 | 0.250 |
| Haar wavelet | 0.332 | 0.204 | 0.649 | 0.282 | 0.727 | 0.177 |
| CNN embedding | 0.303 | 0.248 | 0.807 | 0.330 | 0.814 | 1.807 |

The CNN has the highest mean average precision and ROC AUC, with the highest recall at threshold 0.5. Its precision remains low (0.248), and its CPU cost is much higher than the handcrafted extractors. Raw RGB has the lowest thresholded error, yet detects only 41.4% of melanomas. These results are exploratory; with three outer splits, the small gaps between Gabor, GLCM + LBP, and CNN average precision do not establish a stable winner.

## SIFT and SURF feasibility

OpenCV SIFT is available. On the native 8×8 images, **55.0%, 57.0%, and 55.7%** of the three held-out samples produce zero detected keypoints. Mean keypoint counts are below one per image. A bag-of-keypoints classifier would contain many undefined or empty descriptors, so the deck reports a feasibility diagnostic rather than a fabricated SIFT accuracy. Interpolating 8×8 pixels to a larger grid can produce new detector responses but cannot restore lost anatomical detail.

The installed OpenCV build has no `xfeatures2d.SURF_create`. OpenCV documents SURF in its non-free module: [OpenCV non-free 2D features](https://docs.opencv.org/4.12.0/d2/dca/group__xfeatures2d__nonfree.html). SURF is listed as unavailable, not assigned a score. A defensible SIFT/SURF comparison requires the original high-resolution lesion images and a compatible SURF build.

## Limitations and next data request

The 8×8 CSV is a heavily compressed visual representation. GLCM quantization, one-pixel LBP neighborhoods, tiny Gabor kernels, and two-level wavelets are constrained by that resolution. The CNN learns from only 750 outer-training records per split. This is a controlled feature-engineering demonstration, not a clinical diagnostic study. The next phase requires the promised blood-cell image archive plus a mapping from image filename to anomaly label and, ideally, patient ID for a patient-disjoint split.

## Reproduce

With the raw data in the paths documented by the main README:

```powershell
python src/image_feature_study.py
python src/plot_image_feature_study.py
python -m pytest tests/test_image_feature_study.py -q
```

The experiment saves per-run metrics, probabilities, feature feasibility, CPU time, the real RGB sample, and plotted figures in `results/image_features/`. The new presentation is `deliverables/AML_image_feature_engineering.pptx`.
