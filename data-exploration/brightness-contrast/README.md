# Brightness and contrast

## Purpose

Check how brightness and contrast vary across training images, and inspect examples at both ends of each range.

## Method

The script loads the original grayscale images from `umist_cropped.mat` and selects the 395 training images using the saved split indices. Validation and test images are excluded.

For each image, it calculates:

- **Brightness:** the mean of all pixel intensities. Higher values mean a brighter image overall.
- **Contrast:** the standard deviation of all pixel intensities, using NumPy's default population standard deviation. Higher values mean a wider spread of light and dark pixels.

These measurements use the original 0–255 pixel values, not the standardized model inputs. They include the entire image: face, hair, clothing, and background.

The script plots both distributions and shows the four darkest, brightest, lowest-contrast, and highest-contrast images. All example images use the same 0–255 display range, so Matplotlib does not independently brighten or darken them.

## Results

- [Brightness and contrast distributions](results/distributions.png)
- [Extreme image examples](results/extreme_examples.png)
- [Statistics for every training image](results/image_statistics.csv)

| Measurement | Minimum | Median | Maximum |
| --- | ---: | ---: | ---: |
| Brightness | 54.72 | 86.90 | 141.26 |
| Contrast | 30.78 | 43.07 | 66.07 |

The CSV records the original zero-based source index, person label, one-based image number within that person's stack, brightness, and contrast.

## Observations

1. **Brightness varies substantially.** The largest concentration of image means is around 85–90, with fewer images at the darker and brighter ends. The four brightest examples all belong to person 1. Their faces and much of their backgrounds appear relatively light.
2. **Dark images are not necessarily low-contrast images.** The darkest example, person 12 image 2, has a mean intensity of 54.72 but a pixel standard deviation of about 46.7, above the training median. Large dark hair regions coexist with lighter face and background regions.
3. **The lowest-contrast examples have a narrower grayscale spread.** Person 9 image 18 has the lowest contrast. The next three examples belong to person 8. They show less separation between light and dark regions than the highest-contrast examples, but facial features remain visible.
4. **The highest-contrast examples all belong to person 4.** These images contain very dark hair alongside a light background and lighter facial regions. This illustrates why whole-image contrast is not a direct measure of facial detail or image quality.
5. **Contrast is not concentrated around a single narrow peak.** The histogram shows concentrations around 40 and the upper 50s. This alone does not establish separate lighting conditions or explain which factors caused the pattern.

## What this means for later analysis

Brightness and contrast differences could influence pixel distances, PCA directions, or clustering alongside identity and pose. The concentration of some extreme examples within one person also means this inspection cannot separate identity-related appearance from lighting, background, and pose effects.

The existing `StandardScaler` standardizes each pixel location using training statistics. It does not force every image to have the same mean brightness or contrast. If different image normalization methods are compared later, their benefit must be measured using validation data rather than assumed from these plots.

No images were removed or corrected. Being relatively dark, bright, or high-contrast is not enough evidence that an image is faulty.

## Limitations

- Mean intensity is a simple brightness summary, not a measurement of illumination on the face alone.
- Pixel standard deviation measures global grayscale variation, not sharpness, blur, or recognition usefulness.
- The four extreme examples in each category are ranked examples, not outliers identified by a statistical threshold.
- Histograms depend on the chosen binning; this script uses 20 bins.
- Only training data was analyzed. These results do not describe validation/test distributions or model accuracy.

## Run

From the project root, with NumPy, SciPy, and Matplotlib installed:

```bash
python data-exploration/brightness-contrast/script.py
```

Alternatively:

```bash
uv run --with numpy --with scipy --with matplotlib python data-exploration/brightness-contrast/script.py
```

The saved splits from `data_preparation.py` must already exist. Running the script regenerates the two figures and the CSV in this folder's `results/` directory. The dataset and splits are unchanged.

The script was run successfully on all 395 training images, and both figures were visually inspected.
