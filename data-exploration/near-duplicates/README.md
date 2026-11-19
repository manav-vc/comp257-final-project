# Near-duplicates

## Purpose

Find very similar training images and check whether closely related images occur across the existing splits. Exact duplicate removal does not necessarily remove images with small pose, expression, or intensity differences.

## Method

The script loads the original grayscale images and selects the 565 images retained in the saved training, validation, and test splits.

Similarity is measured using **pixel root mean squared error (RMSE)**: subtract the corresponding pixel values, square the differences, average them, and take the square root. Calculations use floating-point values to avoid unsigned-integer subtraction errors.

- Lower RMSE means more similar pixel values; zero means pixel-identical images.
- Images are compared at their original 112 × 92 resolution and 0–255 intensity scale.
- No alignment, resizing, brightness correction, or learned features are used.
- Comparisons include all identities, rather than filtering to the same person.
- Self-comparisons and repeated unordered pairs are excluded.

The script ranks the ten closest pairs within training and in each cross-split comparison. It also finds each training image's closest other training image. Only training pairs are displayed; validation/test pixels are used for the numerical integrity audit, not model selection.

## Results

- [Ten closest training pairs](results/closest_training_pairs.png)
- [Nearest-training-image distance distribution](results/nearest_training_distances.png)
- [Ten closest pairs per comparison](results/closest_pairs.csv)
- [Comparison summary](results/comparison_summary.csv)

| Comparison | Pairs compared | Minimum pixel RMSE | Exact pixel matches |
| --- | ---: | ---: | ---: |
| Training / Training | 77,815 | 6.7037 | 0 |
| Training / Validation | 33,575 | 7.9601 | 0 |
| Training / Test | 33,575 | 6.7350 | 0 |
| Validation / Test | 7,225 | 7.8246 | 0 |

All three cross-split source-ID overlap checks returned zero. The pair comparisons above do not include pairs entirely within validation or entirely within test.

The CSV uses original zero-based source indices and one-based image numbers within each person's image stack. Rankings are separate for each comparison.

## Observations

1. **Visually similar training images remain after exact duplicate removal.** The closest training pair is person 8, images 1 and 2, with RMSE 6.7037. Both show a very similar side view, with small visible differences. These are not pixel-identical copies.
2. **All ten closest training pairs belong to the same person within each pair.** The comparison did not require matching labels. Similar pose and appearance within a person explain the visual resemblance, but this does not establish that pixel distance reliably separates all identities.
3. **Many close pairs are nearby in source order.** Examples include person 1 images 30 and 31, person 20 images 16 and 17, and person 19 images 23 and 24. This is consistent with closely related views in the supplied stacks, but capture timing was not checked.
4. **Some images appear in several close pairs.** Person 1 image 31 appears with images 30 and 33. The ranked list contains pairs, not ten independent groups of images.
5. **The closest pairs are not representative of every training image.** Each training image's nearest-other-image RMSE ranges from 6.7037 to 55.3262, with a median of 17.0922. A large nearest-neighbor distance alone does not establish an invalid image.

## Cross-split integrity findings

The closest training/test pair has RMSE 6.7350, nearly as low as the closest training/training pair. Closely related pixel patterns therefore occur across the split boundary as well as within training.

There is no shared source ID or exact pixel match across the splits. However, those checks cannot guarantee independence between closely related views. A random image-level split may give a more optimistic estimate than an evaluation requiring substantially different poses or capture conditions. This is a risk identified by the audit, not a measured effect on classifier accuracy or proof of duplicate leakage.

This audit deliberately accesses held-out pixels for integrity checking. No held-out images were displayed, and these scores were not used to select a model or preprocessing method. The test set should not be described as completely uninspected.

## Decision and limitations

- No images were removed, and no splits were changed. Similar views can be legitimate examples rather than faulty duplicates.
- There is no chosen near-duplicate threshold or claimed near-duplicate count. The figures show the highest-ranked candidates, not confirmed duplicate groups.
- Pixel RMSE is sensitive to brightness, small shifts, and background differences. It can miss related images when these change and does not isolate identity or pose.
- Only the ten closest training pairs were visually inspected; cross-split findings are numerical.
- The nearest-training histogram counts images, not unique pairs. Mutual nearest neighbors can contribute the same distance twice.
- If evaluation on more independent views is required, it needs a separately defined split protocol using defensible grouping information. This exploration does not establish such groups or justify silently rebuilding the current split.

## Run

From the project root, with NumPy, SciPy, and Matplotlib installed:

```bash
python data-exploration/near-duplicates/script.py
```

Alternatively:

```bash
uv run --with numpy --with scipy --with matplotlib python data-exploration/near-duplicates/script.py
```

The saved splits from `data_preparation.py` must already exist. Running the script regenerates two figures and two CSV files in this folder's `results/` directory and prints the source-ID overlap checks.

The script ran successfully on all 565 retained images. Both figures were visually inspected.
