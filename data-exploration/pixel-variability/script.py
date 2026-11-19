"""Explore mean faces and pixel variability using training images only."""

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

# Saved source indices refer to rows before duplicate removal.
offsets = np.cumsum([0] + [person.shape[2] for person in faces])
images = []
for source_index, person in zip(train_indices, train_labels):
    image_index = source_index - offsets[person - 1]
    images.append(faces[person - 1][:, :, image_index])
images = np.array(images, dtype="float64")

overall_mean = images.mean(axis=0)
total_variance = images.var(axis=0)
person_means = []
person_variances = []
counts = []
for person in range(1, len(faces) + 1):
    person_images = images[train_labels == person]
    counts.append(len(person_images))
    person_means.append(person_images.mean(axis=0))
    person_variances.append(person_images.var(axis=0))
person_means = np.array(person_means)
person_variances = np.array(person_variances)

# Population variances weighted by image counts handle unequal class sizes.
within_variance = np.average(person_variances, axis=0, weights=counts)
between_variance = np.average((person_means - overall_mean) ** 2, axis=0, weights=counts)
assert np.allclose(total_variance, within_variance + between_variance)

total_sd = np.sqrt(total_variance)
within_sd = np.sqrt(within_variance)
between_sd = np.sqrt(between_variance)

fig, axes = plt.subplots(1, 2, figsize=(8, 5), layout="constrained")
axes[0].imshow(overall_mean, cmap="gray", vmin=0, vmax=255)
axes[0].set_title("Overall mean face (0–255)")
heatmap = axes[1].imshow(total_sd, cmap="inferno", vmin=0, vmax=total_sd.max())
axes[1].set_title("Pixel standard deviation")
fig.colorbar(heatmap, ax=axes[1], label="Pixel intensity units", shrink=0.75)
for ax in axes:
    ax.axis("off")
fig.suptitle(f"Mean and variability: {len(images)} training images")
fig.savefig(results_dir / "overall_mean_and_variability.png", dpi=150)
plt.close(fig)

fig, axes = plt.subplots(4, 5, figsize=(10, 10))
for person, ax in enumerate(axes.flat):
    ax.imshow(person_means[person], cmap="gray", vmin=0, vmax=255)
    ax.set_title(f"Person {person + 1} (n={counts[person]})", fontsize=10)
    ax.axis("off")
fig.suptitle("Per-person mean faces: training only, shared grayscale range 0–255")
fig.tight_layout(rect=(0, 0, 1, 0.96))
fig.savefig(results_dir / "person_mean_faces.png", dpi=150)
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(8, 5), layout="constrained")
for ax, values, title in zip(
    axes, [within_sd, between_sd], ["Within-person variability", "Between-person mean variability"]
):
    heatmap = ax.imshow(values, cmap="inferno", vmin=0, vmax=total_sd.max())
    ax.set_title(title, fontsize=11)
    ax.axis("off")
fig.colorbar(heatmap, ax=axes, label="Pixel intensity units (SD)", shrink=0.75)
fig.suptitle("Count-weighted variance components: training images only")
fig.savefig(results_dir / "within_between_variability.png", dpi=150)
plt.close(fig)

with (results_dir / "person_statistics.csv").open("w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["person", "training_images", "mean_pixel_sd", "rms_deviation_from_overall_mean"])
    for person in range(len(faces)):
        writer.writerow([
            person + 1, counts[person], np.sqrt(person_variances[person]).mean(),
            np.sqrt(np.mean((person_means[person] - overall_mean) ** 2)),
        ])

np.savez_compressed(
    results_dir / "pixel_statistics.npz",
    overall_mean=overall_mean, total_variance=total_variance,
    within_variance=within_variance, between_variance=between_variance,
    person_means=person_means, person_variances=person_variances,
    person_labels=np.arange(1, len(faces) + 1), training_counts=np.array(counts),
)

print(f"Training images analyzed: {len(images)}; people: {len(faces)}")
print(f"Total pixel SD: min={total_sd.min():.2f}, median={np.median(total_sd):.2f}, max={total_sd.max():.2f}")
for name, variance in [("Within-person", within_variance), ("Between-person", between_variance)]:
    print(f"{name}: {100 * variance.sum() / total_variance.sum():.2f}% of summed pixel variance")
print("Verified: total variance = within-person + between-person variance at every pixel")
print(f"Results saved to {results_dir}")
