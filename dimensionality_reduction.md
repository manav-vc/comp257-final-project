# 3. Dimensionality reduction

This stage compares linear principal component analysis (PCA) with a nonlinear
convolutional autoencoder. The autoencoder uses convolutions to encode images
and reconstructs pixels rather than predicting person labels. A CNN that predicts
person labels would be a separate classifier.

## Run

From the project directory, with Python 3.13, NumPy, SciPy, scikit-learn,
Matplotlib, Joblib, and PyTorch installed:

```bash
python dimensionality_reduction.py
```

Run `python data_preparation.py` first if the saved splits and scaler are
missing. The default run compares 10, 20, 50, and 100 features per method.
To run only the 50-feature comparison without overwriting the sweep:

```bash
python dimensionality_reduction.py --dimensions 50 --output-dir outputs/dimensionality_reduction_50
```

Use `--channels` or `--weight-decay` to try different autoencoder sizes or
regularization, changing one setting at a time. For example:

```bash
python dimensionality_reduction.py --dimensions 50 --channels 4 8 16 --output-dir outputs/dimensionality_reduction_smaller
```

## Method

- **Shared inputs:** Both methods use the same 395 training and 85 validation
  images and the same pixel-wise standardization fitted on training data. Neither
  method uses person labels to learn features. The script does not load test
  images, labels, or indices.
- **PCA:** Fit a deterministic full-SVD PCA on the flattened training
  pixels (`10,304` per image). A single fit at the largest requested width
  supplies the leading components for all requested widths. Each reconstruction
  maps its truncated score vector back to the original pixel space.
- **Convolutional autoencoder:** Use three stride-2 convolutions (8, 16, and
  24 channels by default) with ReLU followed by a linear bottleneck. The decoder
  uses a dense expansion and three transposed convolutions. Its output is
  linear because standardized pixels can be negative or exceed 1.
- **Training:** Minimize mean squared error on standardized pixels using
  AdamW (learning rate `0.001`, weight decay `0.0001`, batch size `32`,
  seed `42`). Train for up to 60 epochs, stop after 8 epochs without an
  improvement in validation reconstruction loss, and restore the best
  validation checkpoint. These are starting settings, not tuned choices.
- **Comparison:** Compute validation reconstruction RMSE for both methods in
  original `0–255` pixel units after reversing standardization. Predictions
  are not clipped for the metric; figures use a fixed `0–255` grayscale. The
  two-dimensional plots are for inspection only, not evidence of recognition
  accuracy. The autoencoder plot uses a separate PCA projection fitted only on
  training codes. The full codes are available for the downstream comparison.

## Validation results

| Features per image | Feature-count reduction | PCA variance retained | PCA pixel RMSE ↓ | Autoencoder pixel RMSE ↓ |
| ---: | ---: | ---: | ---: | ---: |
| 10 | 1,030:1 | 64.49% | 24.39 | **18.77** |
| 20 | 515:1 | 76.92% | 20.13 | **16.31** |
| 50 | 206:1 | 88.65% | 15.54 | **14.45** |
| 100 | 103:1 | 94.58% | **12.86** | 13.56 |

The autoencoder reconstructed better at 10, 20, and 50 features; 100-feature
PCA gave the lowest pixel error overall. PCA took about 0.59 s to fit once for
all four sizes. The autoencoder took about 18–19 s per size on the same CPU.
All autoencoder runs reached the 60-epoch cap, and the best checkpoints came
at epoch 59 or 60. These results compare one architecture and seed under a
fixed training budget; they do not show whether longer training or different
regularization would improve the autoencoder.

At 50 features, both methods blur fine details in the reconstruction examples,
and multiple identities overlap in both two-dimensional projections. Pixel
reconstruction and visual separation do not establish which features work
best for clustering or recognition. Use 50 features as a shared starting point
for clustering, and keep 100-feature PCA as the reconstruction benchmark.
The final downstream width should be based on downstream validation results,
not pixel RMSE alone.

The [sweep comparison](outputs/dimensionality_reduction_sweep/comparison.csv)
contains the exact numbers. Reloading the PCA and all four encoders reproduced
their exported features with matching source IDs and person labels.

## Outputs

The default output directory is `outputs/dimensionality_reduction_sweep/`.

| Output | Purpose |
| --- | --- |
| `comparison.csv`, `settings.json` | Validation RMSE, compression, fit times, seed, and run settings. PCA's shared fit time is repeated across widths. |
| `explained_variance.png` | Individual and cumulative PCA explained variance on training data. |
| `projection_050.png`, `reconstructions_050.png` | Validation feature plots and matched examples. |
| `loss_050.png`, `loss_050.csv` | Autoencoder learning curves and the selected epoch. |
| `pca.joblib`, `autoencoder_050.pt` | Fitted PCA and autoencoder weights (encoder and decoder). |
| `features_050.npz` | Full train/validation feature matrices, labels, and original source indices. |

For new images after model selection, flatten in the original row-major order
and apply `outputs/data_preparation/scaler.joblib`. For PCA, use
`pca.transform(...)[:, :k]`. For the autoencoder, load the checkpoint with
`torch.load(..., map_location="cpu", weights_only=True)`, build the encoder with
`make_encoder(checkpoint["dimension"], checkpoint["channels"])`, load
`checkpoint["encoder_state_dict"]`, and pass tensors from `image_tensor(...)`
in evaluation mode. Use the full feature vector, not the plotted projection.
See [Clustering](clustering.md) for the comparison on the exported 50-feature
representations.

## Tuning TODO: compare image normalization

Keep the current `StandardScaler` pipeline as the baseline. Compare
normalization as part of **original pixels → normalization → PCA → classifier**.
Refit PCA for each normalization method; do not reuse the saved PCA or the
already-standardized inputs for this comparison.

1. Reuse the existing train, validation, and test indices to recover the
   original pixels. Compare `StandardScaler` (fit on training images only),
   per-image standardization (subtract each image's mean and divide by its
   standard deviation, guarding against zero variance), and division by
   `255.0`. The [brightness and contrast EDA](data-exploration/README.md#brightness-and-contrast)
   explains why per-image standardization is worth testing.
2. Fit PCA and the classifier on the training split for each option.
   Keep the classifier and candidate component counts (e.g., 10, 20, 50, 100)
   the same across options.
3. Choose normalization and component count using validation macro-F1.
   Use the test set only after those choices are fixed.
