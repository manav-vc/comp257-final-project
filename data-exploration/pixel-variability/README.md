# Pixel variability

## Purpose

Examine where image pixels vary most, how averaging changes facial detail, and how variation within a person compares with differences between person means.

## Method

The script uses the 395 training images from the saved splits. It loads original 112 × 92 grayscale images with pixel values on the 0–255 scale, rather than standardized model inputs. Validation and test images are excluded.

It calculates:

- **Overall mean face:** average intensity at each pixel across all training images.
- **Total pixel variance:** variance at each pixel across all training images.
- **Per-person mean faces and variances:** the same calculations separately for each person.
- **Within-person variance:** average of the person-specific variances, weighted by each person's training image count.
- **Between-person variance:** weighted average squared difference between each person's mean face and the overall mean face.

Population variance is used throughout. Weighting by image counts handles unequal class sizes and gives the decomposition: **total variance = within-person variance + between-person variance** at each pixel. The script checks this relationship numerically.

Heatmaps display the square roots of the variances, giving values in pixel intensity units. All heatmaps share the same color range; all mean faces use the same 0–255 grayscale range. Variances add together, but their square roots do not.

## Results

- [Overall mean face and pixel variability](results/overall_mean_and_variability.png)
- [Mean faces for all 20 people](results/person_mean_faces.png)
- [Within-person and between-person variability](results/within_between_variability.png)
- [Per-person statistics](results/person_statistics.csv)
- [Numerical means, variances, labels, and training counts](results/pixel_statistics.npz)

| Component | Share of summed pixel variance |
| --- | ---: |
| Within-person | 56.75% |
| Between-person | 43.25% |

These percentages divide the sum of each variance component over all pixel locations by the summed total variance. They are not recognition accuracy or percentages of images.

Across pixel locations, total standard deviation ranges from 11.79 to 68.08, with a median of 39.01 intensity units.

## Observations

1. **The overall average is recognizably face-shaped but strongly blurred.** Facial edges and features occupy different positions across the source images. Averaging does not align them, so fine detail is lost.
2. **Per-person averages remain blurred too.** Averaging only one person's images does not remove the effects of changing pose. Several means show smeared or overlapping eye, nose, and mouth regions. Broad differences in hair shape, brightness, and glasses remain visible.
3. **Variability is not uniform across the image.** Strong variation appears near parts of the outer head/background boundary and the upper forehead/hair region. Some central and lower facial regions vary less. The heatmaps describe variation at fixed image coordinates, not precisely identified anatomical regions.
4. **Within-person variation accounts for more summed pixel variance than differences between person means.** The result is consistent with substantial appearance changes within each identity. It does not isolate pose from lighting, expression, background, or image positioning.
5. **Within-person variation differs across people.** Person 1 has the highest average per-pixel standard deviation, about 40.53; person 20 has the lowest, about 17.77. This does not establish that one person is inherently easier to recognize: the available views and intensity distributions differ as well.

## What this means for later analysis

Raw pixel differences include considerable variation that occurs within the same identity. Distance-based clustering or PCA could therefore reflect pose, brightness, hair, or background as well as differences between people. Later experiments need measured clustering and classification results rather than assuming that high-variance pixels are the most useful identity features.

A mean face is a useful summary, not a representative real photograph or a replacement for the original images. The blur also illustrates why averaging across unaligned views can hide meaningful detail.

No cropping, alignment, feature selection, or normalization was introduced. These plots alone do not justify removing high-variance regions or changing the current preprocessing.

## Saved statistics

In `person_statistics.csv`:

- `training_images` is the person's training image count.
- `mean_pixel_sd` is the average of that person's per-pixel standard deviations. This differs from taking the square root of an averaged variance.
- `rms_deviation_from_overall_mean` measures the pixel RMSE between that person's mean face and the overall mean face. It is not an individual-image outlier score.

The NPZ file saves the overall mean, total/within/between variance maps, per-person means and variances, person labels, and training counts. Mean and variance maps preserve the original image dimensions.

## Limitations

- The analysis uses fixed pixel coordinates without aligning facial landmarks.
- Between-person differences include any lighting, background, and pose-distribution differences associated with each person; they are not a pure measure of identity.
- Larger classes contribute more to the overall statistics. This describes the existing training distribution, not an equally weighted population of people.
- Standard deviation measures intensity variation, not feature importance, image quality, or model performance.
- These results describe training data only.

## Run

From the project root, with NumPy, SciPy, and Matplotlib installed:

```bash
python data-exploration/pixel-variability/script.py
```

Alternatively:

```bash
uv run --with numpy --with scipy --with matplotlib python data-exploration/pixel-variability/script.py
```

The saved splits from `data_preparation.py` must already exist. Running the script regenerates three figures, one CSV, and one NPZ file in this folder's `results/` directory. The dataset and splits are unchanged.

The script ran successfully on 395 training images across 20 people. The variance decomposition check passed, and all three figures were visually inspected.
