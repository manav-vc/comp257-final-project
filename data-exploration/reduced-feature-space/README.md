# Reduced feature space

## Purpose

Use principal component analysis (PCA) to examine compression, visualize relationships between people, and inspect unusual positions in a reduced feature space.

## Method

The script loads only the saved training features, labels, and source indices. There are 395 training images with 10,304 pixel features each. These features were standardized by `data_preparation.py` using a `StandardScaler` fitted on training data only.

PCA finds linear combinations of features that capture directions of greatest variance. It does not use person labels when fitting. Labels are used afterward to color the plot.

The script uses deterministic full singular value decomposition, so no random seed is needed. It fits 394 components: centered data with 395 rows has at most 394 nonzero components. Keeping the full available training representation lets us inspect the cumulative variance curve without choosing a final compressed dimension yet.

The first two principal components form the display plane. Six examples are selected by their distance from the origin in this plane: the square root of PC1 squared plus PC2 squared. They are projection extremes, not automatically identified outliers.

Validation and test features are neither loaded nor used to fit PCA. Original training images are loaded only to display the six selected examples.

## Results

- [Individual and cumulative explained variance](results/explained_variance.png)
- [Training projection colored by person](results/person_projection.png)
- [Six farthest images in the displayed plane](results/projection_extremes.png)
- [Explained variance for every fitted component](results/explained_variance.csv)
- [Training image identifiers and first three PCA coordinates](results/training_projection.csv)
- [All training PCA scores](results/training_scores.npz)
- [Fitted PCA model](results/pca.joblib)

The first two PCs explain **32.59%** of standardized training variance: PC1 explains 18.87%, and PC2 explains 13.72%.

| Components retained | Cumulative explained variance |
| --- | ---: |
| 10 | 64.49% |
| 20 | 76.92% |
| 50 | 88.65% |
| 100 | 94.58% |

Reaching 90%, 95%, and 99% explained variance requires 58, 107, and 250 components respectively. These are descriptive thresholds, not validated model settings.

## Observations

1. **Much of the variance can be represented with far fewer than 10,304 features.** The first components explain relatively large shares, followed by progressively smaller contributions. Further components still add information, so compression involves a tradeoff rather than a single obvious cutoff.
2. **Two dimensions do not show the full representation.** The displayed plane leaves 67.41% of standardized training variance outside the view. Overlap in this plot does not prove that people cannot be separated in a higher-dimensional representation.
3. **Some identities form curved tracks rather than compact groups.** Person 1, for example, spans a broad arc through the upper and right parts of the plot. Several identities overlap near the center. This is consistent with appearance changing within each person, but the plot does not measure pose angles or establish the causes of individual components.
4. **All six farthest displayed examples belong to person 1.** They are images 33, 30, 31, 36, 34, and 28, in distance order. The contact sheet shows similar near-frontal views with relatively bright facial regions. Several also appeared among the brightest examples in the brightness/contrast exploration. This association does not prove that either PC measures brightness alone.
5. **Projection extremes are not necessarily faulty images.** The displayed examples show recognizable face images rather than obvious invalid inputs. Their large distance from the center does not justify deletion or establish unusualness within their own class.

## What this means for later experiments

PCA provides candidate feature dimensions for the required clustering and classifier work. Counts such as 10, 20, 50, and 100 can be compared using the same split and validation protocol. Explained variance alone does not determine the representation that best preserves identity or gives the best downstream performance.

The 2D scatter is a visualization, not a completed clustering analysis. No clustering, recognition accuracy, or validation comparison was performed here. A two-component plot also does not satisfy the project's requirement to compare at least two dimensionality-reduction methods.

The earlier pixel-variability analysis used original intensity values. This PCA uses pixel-standardized values, so its variance percentages describe a different feature space and should not be directly compared with the earlier within/between-person percentages.

No final component count was selected, and no images, scaling objects, or splits were changed.

## Saved artifacts and reuse

- `training_projection.csv` stores original zero-based source indices, person labels, one-based image numbers within each person, PC1–PC3, and distance in the PC1/PC2 plane.
- `training_scores.npz` stores all 394 PCA coordinates for each training image, matching person labels and source indices, plus the explained variance ratios.
- `pca.joblib` expects the same 10,304 standardized pixel features used for fitting, not raw images. Reuse the existing `outputs/data_preparation/scaler.joblib` before applying it to flattened original pixels. Retain the original flattening order and use `float64` features to match this script's calculations.

PCA models serialized with Joblib should only be loaded from trusted sources and with a compatible scikit-learn environment.

## Limitations

- PCA is linear and maximizes total variance, not identity separation.
- Appearance, pose, brightness, background, and their relationships are not disentangled.
- Standardization changes the relative importance of pixel locations; raw-pixel PCA was not compared.
- The six ranked examples use distance in two dimensions, not full-space distance, reconstruction error, or a statistical outlier threshold.
- The results describe training data only, not performance on new images.

## Run

From the project root, with NumPy, SciPy, Matplotlib, scikit-learn, and Joblib installed:

```bash
python data-exploration/reduced-feature-space/script.py
```

Alternatively:

```bash
uv run --with numpy --with scipy --with matplotlib --with scikit-learn python data-exploration/reduced-feature-space/script.py
```

Joblib is included as a scikit-learn dependency. The saved splits from `data_preparation.py` must already exist. Running the script regenerates three figures, two CSV files, one NPZ file, and the PCA model in this folder's `results/` directory.

The script ran successfully, and all three figures were visually inspected. Reloading the saved PCA reproduced the training scores and reconstructed the standardized training inputs using all fitted components within numerical tolerance. This full-component training reconstruction is an artifact check, not evidence of compressed or held-out reconstruction quality.
