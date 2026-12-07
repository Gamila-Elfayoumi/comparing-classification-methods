# Original RGB blood-cell image feature engineering

## Question and dataset

The handwritten task requests GLCM, LBP, their combined vector, Gabor filters, wavelets, SIFT, SURF, and deep feature engineering. This study uses **a new dataset**: the original microscopy JPEGs in the [Blood Cell Images Kaggle collection](https://www.kaggle.com/datasets/paultimothymooney/blood-cells). Its separate `dataset2-master` contains 12,500 augmented derivatives. Those images are excluded so related augmentations cannot be divided between training and test sets.

The source archive has 366 original `dataset-master` JPEG scenes, each 640×480 RGB, and a separate labels file. Of these, **206 single-label neutrophil** and **88 single-label eosinophil** scenes have a matching JPEG and are analyzed (294 total). Mixed, missing, basophil, lymphocyte, and monocyte labels are outside this binary endpoint. Eosinophil is the positive class. A real original-resolution RGB sample is `results/blood_image_features/rgb_sample_original.jpg`; the PowerPoint includes it. The dataset lacks patient identifiers. Multiple cells and red-cell background can occur in a scene, so the label describes the recorded scene class, not a pixel-level segmentation.

## Full processing flow

```mermaid
flowchart LR
 A[Public ZIP: original JPEGs + labels.csv] --> B[Match filename to single class]
 B --> C[Exclude mixed labels and duplicate file hashes]
 C --> D[Three stratified image-level 70/30 splits]
 D --> E[Resize RGB 640×480 to 128×128]
 E --> F1[Color histogram]
 E --> F2[GLCM / LBP / combined]
 E --> F3[Gabor / Haar]
 E --> F4[SIFT descriptors]
 E --> F5[64×64 CNN input]
 F4 --> G[32-word codebook trained on training descriptors only]
 F5 --> H[Inner validation chooses epoch; refit outer training CNN]
 F1 --> I[Train-only scaler + balanced logistic regression]
 F2 --> I
 F3 --> I
 G --> I
 H --> I
 I --> J[Held-out probabilities and fixed 0.5 decisions]
 J --> K[Confusion matrix, ROC/PR curves, CPU time]
```

The original JPEG bytes are never upscaled from a tiny pixel CSV. All feature families receive the same train/test records within each split. GLCM uses four offsets and five statistics per offset (20 dimensions). LBP uses a ten-bin uniform-pattern histogram. Their concatenation has 30 dimensions. Gabor uses four angles and two wavelengths with mean and SD (16). A three-level Haar transform yields 30 band statistics. SIFT forms a 32-bin bag-of-visual-words histogram; its codebook is fitted **only to training descriptors**. The 24-dimensional CNN embedding is learned from training images only; a stratified inner split chooses the number of epochs, then the network is refitted on all outer training images. Every representation uses a training-only scaler and the same class-balanced logistic regression.

## Results

Means over three stratified splits. Full per-split metrics, predictions, and SD are saved in `results/blood_image_features/`. CPU seconds include image feature extraction (or CNN training), classifier fitting, and prediction under one numerical thread. The threshold is 0.5.

| Feature | Accuracy | Eosinophil recall | Precision | ROC AUC | Average precision | CPU s |
|---|---:|---:|---:|---:|---:|---:|
| RGB histogram | 0.719 | 0.593 | 0.533 | 0.740 | 0.611 | 0.161 |
| GLCM | 0.667 | 0.642 | 0.468 | 0.699 | 0.454 | 1.115 |
| LBP | 0.562 | 0.494 | 0.344 | 0.557 | 0.346 | 0.203 |
| GLCM + LBP | 0.648 | 0.605 | 0.441 | 0.676 | 0.420 | 1.318 |
| Gabor | 0.637 | 0.543 | 0.422 | 0.611 | 0.409 | 0.990 |
| Haar wavelet | 0.622 | 0.531 | 0.407 | 0.593 | 0.412 | 0.109 |
| SIFT BoVW | 0.670 | 0.580 | 0.462 | 0.685 | 0.502 | 0.911 |
| CNN embedding | 0.603 | 0.556 | 0.391 | 0.633 | 0.454 | 7.469 |

The RGB histogram ranks eosinophils best on average. Color is informative in these stained microscopy scenes, so grayscale-only texture features can lose useful signal. GLCM has the highest mean recall at the fixed threshold (0.642), at the cost of lower precision and accuracy. SIFT is viable here: all analyzed 128×128 images yielded keypoints, with a mean of about 60 per image. Its ROC AUC (0.685) is below the color baseline but demonstrates that local descriptors can be evaluated honestly on these images. The small CNN has limited training data and an unstable selected epoch, so its higher CPU cost does not yield a better ranking in this pilot. GLCM + LBP does not beat GLCM alone; concatenating features can add noise and correlated dimensions. These are descriptive findings from three overlapping splits, not proof that one method generally dominates.

The 0.5 decision threshold changes sensitivity and precision. ROC AUC and average precision use scores over thresholds. Average precision is especially useful given the 88/294 positive prevalence. All tables use **image-level** rather than patient-level evaluation. FROC is not applicable: this dataset provides scene classes rather than scored candidate detections with localization ground truth.

## SIFT and SURF

SIFT is measured through a train-only visual-word codebook. SURF cannot be evaluated in the installed OpenCV build because `xfeatures2d.SURF_create` is absent. [OpenCV documents SURF in its non-free module](https://docs.opencv.org/4.12.0/d2/dca/group__xfeatures2d__nonfree.html). The presentation marks SURF as unavailable rather than showing a manufactured score. A build with SURF enabled could use the same split and codebook protocol.

## Interpretation limits

The original cohort is small and has no patient, site, acquisition-session, or scanner identifiers. Some images can be visually similar even when their JPEG hashes differ; a hash check is not a patient-level split. Scenes may contain multiple cells, and a whole-image descriptor can learn background and staining differences. This experiment supports a **method demonstration**, not diagnostic or journal-quality generalization. A stronger study would acquire patient IDs, cell-level crop/segmentation labels, independent microscopy sites, and external test images.

## Reproduction

```powershell
python -m pip install -r requirements.txt
python data/download_blood_images.py
python src/blood_image_feature_study.py
python src/plot_blood_image_features.py
```

The archive is gitignored. `data/download_blood_images.py` pins the downloaded archive SHA-256 to `38e9d5fc04e4bfb562dd6f170175e5fb12e8460b5a92cf226b0f96549e280d06` so a changed Kaggle version cannot silently alter the reported experiment.
