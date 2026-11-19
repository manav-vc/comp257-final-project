# Pose variation

## Purpose

Examine how the appearance of the same person changes across images. The earlier sample grid showed only one image per person, so it could not show variation within a person.

## Method

The script loads the original images from `umist_cropped.mat` and uses the saved training indices from `outputs/data_preparation/data_splits.npz` to select images.

For each of the 20 people, it selects six training images spread evenly across the available source order. It produces four contact sheets, each containing five people. Rows represent people, and columns show their selected images. Image numbers are the original, one-based positions within each person's image stack.

All images use the same grayscale display range, from 0 to 255. Validation and test images are excluded, and the original dataset and saved splits are unchanged.

## Results

- [People 1–5](results/people_01_05.png)
- [People 6–10](results/people_06_10.png)
- [People 11–15](results/people_11_15.png)
- [People 16–20](results/people_16_20.png)

## Observations

1. **The same person can look substantially different across poses.** Person 1 changes from a side view in image 1 to a near-frontal view in image 38. The side view hides part of the face, while the near-frontal view reveals both eyes and more of the facial structure.
2. **Source order does not always follow one continuous turn.** Person 14 is nearly frontal in image 7 but returns to a side view in image 18. An image's position in the source data should not be treated as a pose angle.
3. **Head tilt also varies.** Some examples show upward or sideways tilt in addition to turning between profile and frontal views.
4. **Glasses reflections change between views.** For people wearing glasses, the visible reflections and appearance of the frames vary across the selected images.
5. **Some selected views look very similar.** For example, person 17's images 4 and 8 show similar side views. Visual similarity alone does not establish that two images are duplicates.

## What this means for later analysis

Pose changes the location and visibility of facial features. As a result, direct comparisons of flattened pixel values may reflect pose differences as well as identity differences. This is a potential difficulty for distance-based clustering, not a measured clustering result.

Later dimensionality-reduction and clustering experiments should check whether images group mainly by person or by pose. A classifier should also be evaluated across different views rather than demonstrated only on near-frontal faces.

The similar-looking views motivate a separate near-duplicate analysis. That analysis is needed before drawing conclusions about whether closely related images appear across the existing splits.

## Limitations

- This is a qualitative visual inspection, not automatic pose estimation. No rotation angles were measured.
- Six images per person do not show every available view. Sampling evenly across source order does not guarantee evenly spaced pose angles or complete pose coverage.
- The sheets contain training images only, so they do not establish pose coverage in validation or test data.
- These observations do not measure recognition accuracy or prove that any particular model will perform better.

## Run

From the project root, with NumPy, SciPy, and Matplotlib installed:

```bash
python data-exploration/pose-variation/script.py
```

Alternatively, use `uv` to provide the dependencies:

```bash
uv run --with numpy --with scipy --with matplotlib python data-exploration/pose-variation/script.py
```

The saved splits from `data_preparation.py` must already exist. Running the exploration regenerates the four contact sheets in this folder's `results/` directory.

The script was run successfully, and all four generated sheets were visually inspected.
