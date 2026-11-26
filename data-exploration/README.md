# UMIST exploratory data analysis (EDA)

Hersh's exploration covers four questions about the original 112 × 92
grayscale images. The **11 EDA figures** use only the **395 training images
from 20 people**. The near-duplicate audit also uses validation and test
images for numerical comparisons. The three dataset overview figures from
data preparation are included here too. The EDA does not modify the
images, preprocessing settings, or split assignments.

- [Run the EDA](#run-the-eda)
- [Dataset overview](#dataset-overview)
- [Pose variation](#pose-variation)
- [Brightness and contrast](#brightness-and-contrast)
- [Near-duplicates](#near-duplicates)
- [Pixel variability](#pixel-variability)

## Run the EDA

From the project root (the folder containing `umist_cropped.mat`), run:

```bash
python -m pip install numpy scipy matplotlib
python data-exploration/run_eda.py
```

If `outputs/data_preparation/data_splits.npz` is missing, install the preparation
dependencies (`python -m pip install pandas scikit-learn joblib`), then run
`python data_preparation.py` first. That script produces the saved splits and the
three overview figures below.

[`run_eda.py`](run_eda.py) loads the original pixels in dataset order, then
uses the saved indices to select the training images and audit the splits.
Its four analysis functions follow the order of the sections below. It writes
11 PNGs, four CSVs, and one NPZ to [`results/`](results/). CSV `source_index`
values are zero-based row positions in the original dataset; `image_number`
starts at 1 for each person.

To regenerate the EDA results without overwriting the figures in this README:

```bash
python data-exploration/run_eda.py --output-dir eda-preview
```

## Dataset overview

The first figure shows one example per person from the original archive,
before splitting. The second counts the retained images per person before
splitting, and the third shows how those counts are distributed across the
395 training, 85 validation, and 85 test images.

![One original sample face for each of the 20 people](../outputs/data_preparation/sample_faces.png)

![Retained image counts per person before splitting](../outputs/data_preparation/class_distribution.png)

![Image counts per person for the training, validation and test splits](../outputs/data_preparation/split_distribution.png)

Data: [per-person split counts](../outputs/data_preparation/split_counts.csv).

## Pose variation

Each contact sheet shows six training views per person, chosen at evenly
spaced positions in source order. All faces use the same 0–255 display range.
Person 1 goes from profile to nearly frontal, while Person 14 is nearly
frontal at image 7 and back in profile at image 18. Head tilt and reflections
in glasses also vary. Source image numbers are **not** measured pose angles.
These six views per person illustrate variation, not full pose coverage.

![Training pose contact sheet for people 1–5](results/people_01_05.png)

![Training pose contact sheet for people 6–10](results/people_06_10.png)

![Training pose contact sheet for people 11–15](results/people_11_15.png)

![Training pose contact sheet for people 16–20](results/people_16_20.png)

## Brightness and contrast

Brightness is the mean pixel intensity; contrast is the population standard
deviation of pixel intensities. Both include hair and background, so neither
directly measures facial illumination, sharpness, or image quality.

| Measure | Minimum | Median | Maximum |
| --- | ---: | ---: | ---: |
| Brightness | 54.72 | 86.90 | 141.26 |
| Contrast | 30.78 | 43.07 | 66.07 |

![Brightness and contrast histograms](results/distributions.png)

All four brightest examples belong to Person 1; all four highest-contrast
examples belong to Person 4. The darkest photo (Person 12, image 2) still has
above-median contrast. The extremes are ranked examples, not statistical
outliers. Pixel-wise `StandardScaler` does not equalize per-image brightness
or contrast.

![Ranked brightness and contrast extremes](results/extreme_examples.png)

Data: [per-image brightness and contrast](results/image_statistics.csv).

## Near-duplicates

Pixel root mean squared error (RMSE) compares corresponding original pixels
without alignment or brightness correction. A smaller RMSE means more
similar pixels; zero means an exact match. The comparison allowed all
identities, excluded self-comparisons, and counted each pair once.

| Comparison | Pairs compared | Minimum RMSE | Exact matches |
| --- | ---: | ---: | ---: |
| Training / Training | 77,815 | 6.7037 | 0 |
| Training / Validation | 33,575 | 7.9601 | 0 |
| Training / Test | 33,575 | 6.7350 | 0 |
| Validation / Test | 7,225 | 7.8246 | 0 |

All ten closest training pairs are same-person pairs. The closest shows
Person 8, images 1 and 2.

![The ten closest training pairs](results/closest_training_pairs.png)

The histogram counts one distance per training image, not one per unique
pair. The median nearest-neighbor RMSE is **17.09**.

![Nearest-neighbor RMSE for training images](results/nearest_training_distances.png)

The closest training/test pair (Person 20, images 33 and 32) is almost as
similar as the closest pair within training, even though the splits share
no source IDs or exact matches. Similar views across the split could make
evaluation easier; this audit did not measure that effect or establish a
near-duplicate threshold. Held-out images were not plotted or used for model
selection. Pairs wholly within validation or test were not reported.

Data: [closest pairs](results/closest_pairs.csv) and
[comparison summary](results/comparison_summary.csv).

## Pixel variability

The overall mean face and per-person means are blurry because the original
views were not aligned before averaging. Variability is strongest around
parts of the head/background boundary and the upper forehead and hair.

![Overall mean face and per-pixel standard deviation](results/overall_mean_and_variability.png)

![Mean faces of all 20 people](results/person_mean_faces.png)

At each pixel, the count-weighted **within-person variance** plus the
**between-person mean variance** equals the total population variance.
Summed over pixel locations, the split is **56.75% within-person** versus
**43.25% between-person**. The maps display standard deviations in pixel
units on the same scale; the underlying variances add, not their square
roots. These percentages describe raw pixels, not recognition accuracy,
and do not isolate the effects of pose, brightness, or background.

![Within-person and between-person variability maps](results/within_between_variability.png)

Data: [per-person statistics](results/person_statistics.csv) and
[mean and variance arrays](results/pixel_statistics.npz).

See [dimensionality reduction](../dimensionality_reduction.md) for the separate
PCA and autoencoder comparison.
