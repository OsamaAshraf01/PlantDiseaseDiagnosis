# Classical ML Baseline (SVM + Handcrafted Features)

**Goal.** Test whether a classical model on handcrafted features can compete with the ResNet-50
classifier at a fraction of the training cost. Implemented as a self-contained Colab notebook:
`training/handcrafted_svm.ipynb`.

**Setup.** Colab T4, same Roboflow COCO export (`citrus-segmentation-final-2_v2.coco`, 8,011 usable
crops). Each leaf is isolated with the union of its COCO polygons, cropped to the mask bounding box,
scaled so the longest side is 224 px and padded to 224×224. The descriptor is computed in batches on
the GPU:

| Block | Dims | Purpose |
|---|---|---|
| HSV histograms (H=24, S=16, V=16) | 56 | yellowing / colour shift (Greening vs Healthy) |
| Colour moments — mean/std/skew on RGB, HSV, Lab | 27 | global colour statistics |
| LBP rotation-invariant uniform — (P8,R1), (P16,R2), (P24,R3) | 54 | lesion texture |
| Log-Hu moments | 7 | lesion / leaf shape |
| Shape descriptors — extent, circularity, solidity, eccentricity, aspect, fill | 6 | diffuse vs localised symptoms |

Classifier: `StandardScaler → PCA(128, whiten) → SVC(rbf, class_weight="balanced")`. `C` and `gamma`
are chosen by a grid search (9 candidates × 3 folds = 27 fits, macro-F1) on a stratified 4,000-image
subsample, then the best pipeline is refit on the full training split.

**Split repair.** The supplied `valid` and `test` splits contain only `Healthy` (119 and 19 images),
so they cannot evaluate a 6-class model. The notebook rebuilds a group-aware split from all 8,011
crops — every crop of the same source photo stays in one split — giving **5,641 train / 1,203
validation / 1,167 test**, with zero group overlap and all six classes present in each split.

**Results.** Best hyperparameters `C = 10`, `gamma = 0.001`.

| Split | Accuracy | Macro-F1 |
|---|---|---|
| Train | 87.24% | 0.875 |
| Validation | 80.05% | 0.798 |
| Test | 78.75% | 0.783 |

Refit time: 11.6 s on 5,641 samples (grid search: 149 s). Saved model: 3.8 MB `joblib` bundle.

**Per-class validation performance.**

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Anthracnose | 0.933 | 0.837 | 0.883 |
| Black Spot | 0.597 | 0.605 | 0.601 |
| Canker | 0.798 | 0.794 | 0.796 |
| Greening | 0.818 | 0.800 | 0.809 |
| Healthy | 0.883 | 0.953 | 0.917 |
| Root Rot | 0.760 | 0.808 | 0.783 |

**Comparison with ResNet-50.** The reported ResNet-50 validation accuracy is 80.56%; the SVM reaches
80.05% on a validation set of comparable size (~1,200 images). The 0.5 pp difference is negligible,
while training drops from roughly 40 minutes per epoch (24 epochs) to 11.6 seconds after feature
extraction. The comparison is indicative rather than controlled: the two models were evaluated on
different splits of the data.

**Observations.**

- **Black Spot remains the weak class** (F1 0.601). Its small, high-contrast lesion pattern is not
  captured by colour histograms and LBP alone; most of its errors go to Canker and Root Rot.
- **Healthy and Anthracnose are the strongest classes** (F1 0.917 and 0.883), driven by the
  colour-moment block.
- With `gamma = 0.001` the SVM **under-fits** (train accuracy 87.24%), so richer texture descriptors
  (HOG, GLCM, Gabor) are a more promising next step than further hyperparameter tuning.
- Unlike Grad-CAM on the CNN, the SVM provides **no localisation** of the symptom, so it cannot
  replace the explainability part of the pipeline.

**Takeaway.** A 150-dimension handcrafted descriptor with an RBF SVM is a strong, cheap baseline: it
matches the deep model's per-image accuracy on this dataset and trains in seconds, but it is weaker
on texture-defined classes and offers no visual explanation.
