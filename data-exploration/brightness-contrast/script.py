"""Explore brightness and contrast in the original training images."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat


project_dir = Path(__file__).resolve().parents[2]
results_dir = Path(__file__).resolve().parent / "results"
results_dir.mkdir(exist_ok=True)

faces = loadmat(project_dir / "umist_cropped.mat")["facedat"][0]
with np.load(project_dir / "outputs" / "data_preparation" / "data_splits.npz") as splits:
    train_indices = splits["train_indices"]
    train_labels = splits["y_train"]

# Source indices still refer to rows before duplicate removal.
offsets = np.cumsum([0] + [images.shape[2] for images in faces])
images = []
image_numbers = []
brightness = []
contrast = []
for source_index, person in zip(train_indices, train_labels):
    image_index = source_index - offsets[person - 1]
    image = faces[person - 1][:, :, image_index]
    images.append(image)
    image_numbers.append(image_index + 1)
    brightness.append(image.mean())
    contrast.append(image.std())

brightness = np.array(brightness)
contrast = np.array(contrast)

with (results_dir / "image_statistics.csv").open("w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["source_index", "person", "image_number", "brightness", "contrast"])
    writer.writerows(zip(train_indices, train_labels, image_numbers, brightness, contrast))

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, values, title, label in zip(
    axes,
    [brightness, contrast],
    ["Brightness", "Contrast"],
    ["Mean pixel intensity", "Pixel standard deviation"],
):
    ax.hist(values, bins=20, color="steelblue", edgecolor="white")
    ax.set_title(title)
    ax.set_xlabel(label)
    ax.set_ylabel("Number of training images")
fig.suptitle(f"Brightness and contrast: {len(images)} training images")
fig.tight_layout()
fig.savefig(results_dir / "distributions.png", dpi=150)
plt.close(fig)

categories = [
    ("Darkest", np.argsort(brightness)[:4]),
    ("Brightest", np.argsort(-brightness)[:4]),
    ("Lowest contrast", np.argsort(contrast)[:4]),
    ("Highest contrast", np.argsort(-contrast)[:4]),
]
fig, axes = plt.subplots(4, 4, figsize=(10, 12))
for row, (category, indices) in enumerate(categories):
    for column, index in enumerate(indices):
        ax = axes[row, column]
        ax.imshow(images[index], cmap="gray", vmin=0, vmax=255)
        ax.set_title(
            f"Person {train_labels[index]}, image {image_numbers[index]}\n"
            f"Mean {brightness[index]:.1f}, SD {contrast[index]:.1f}",
            fontsize=9,
        )
        ax.set_xticks([])
        ax.set_yticks([])
        if column == 0:
            ax.set_ylabel(category)
fig.suptitle("Relative brightness and contrast extremes: training images only")
fig.tight_layout(rect=(0, 0, 1, 0.96))
fig.savefig(results_dir / "extreme_examples.png", dpi=150)
plt.close(fig)

print(f"Training images analyzed: {len(images)}")
for name, values in [("Brightness", brightness), ("Contrast", contrast)]:
    print(f"{name}: min={values.min():.2f}, median={np.median(values):.2f}, max={values.max():.2f}")
for category, indices in categories:
    examples = [f"person {train_labels[i]}, image {image_numbers[i]}" for i in indices]
    print(f"{category}: {'; '.join(examples)}")
print(f"Results saved to {results_dir}")
