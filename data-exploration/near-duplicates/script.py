"""Rank similar image pairs and audit cross-split similarity."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat
from scipy.spatial.distance import pdist, squareform


project_dir = Path(__file__).resolve().parents[2]
results_dir = Path(__file__).resolve().parent / "results"
results_dir.mkdir(exist_ok=True)

faces = loadmat(project_dir / "umist_cropped.mat")["facedat"][0]
original_images = np.concatenate([np.moveaxis(person, 2, 0) for person in faces])
original_labels = np.repeat(np.arange(1, len(faces) + 1), [person.shape[2] for person in faces])
original_numbers = np.concatenate([np.arange(1, person.shape[2] + 1) for person in faces])

with np.load(project_dir / "outputs" / "data_preparation" / "data_splits.npz") as splits:
    train_indices = splits["train_indices"]
    val_indices = splits["val_indices"]
    test_indices = splits["test_indices"]

# Keep only images retained by data preparation, in training/validation/test order.
source_indices = np.concatenate([train_indices, val_indices, test_indices])
images = original_images[source_indices]
labels = original_labels[source_indices]
image_numbers = original_numbers[source_indices]
subset = np.repeat(
    ["Training", "Validation", "Test"],
    [len(train_indices), len(val_indices), len(test_indices)],
)

# Float conversion avoids unsigned-integer subtraction errors.
# Euclidean distance divided by sqrt(pixel count) is pixel RMSE.
pixels = images.reshape(len(images), -1).astype("float64")
distances = squareform(pdist(pixels, metric="euclidean") / np.sqrt(pixels.shape[1]))
np.fill_diagonal(distances, np.inf)

# Each unordered pair appears once; images are compared across all identities.
left, right = np.triu_indices(len(images), k=1)
comparisons = [
    ("Training", "Training"),
    ("Training", "Validation"),
    ("Training", "Test"),
    ("Validation", "Test"),
]
summary = []
pair_rows = []
for first_subset, second_subset in comparisons:
    mask = (subset[left] == first_subset) & (subset[right] == second_subset)
    pair_left, pair_right = left[mask], right[mask]
    scores = distances[pair_left, pair_right]
    closest = np.argsort(scores)[:10]
    comparison = f"{first_subset} / {second_subset}"
    summary.append([comparison, len(scores), scores.min(), np.count_nonzero(scores == 0)])
    for rank, position in enumerate(closest, start=1):
        a, b = pair_left[position], pair_right[position]
        pair_rows.append([
            comparison, rank,
            source_indices[a], subset[a], labels[a], image_numbers[a],
            source_indices[b], subset[b], labels[b], image_numbers[b],
            distances[a, b],
        ])
    if first_subset == second_subset:
        training_pairs = list(zip(pair_left[closest], pair_right[closest]))
    print(f"{comparison}: {len(scores)} pairs, minimum RMSE={scores.min():.4f}, exact matches={np.count_nonzero(scores == 0)}")

with (results_dir / "closest_pairs.csv").open("w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow([
        "comparison", "rank",
        "source_index_a", "subset_a", "person_a", "image_number_a",
        "source_index_b", "subset_b", "person_b", "image_number_b", "pixel_rmse",
    ])
    writer.writerows(pair_rows)

with (results_dir / "comparison_summary.csv").open("w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["comparison", "pairs_compared", "minimum_pixel_rmse", "exact_matches"])
    writer.writerows(summary)

for first, second, name in [
    (train_indices, val_indices, "Training / Validation"),
    (train_indices, test_indices, "Training / Test"),
    (val_indices, test_indices, "Validation / Test"),
]:
    print(f"{name}: overlapping source IDs={len(np.intersect1d(first, second))}")

fig, axes = plt.subplots(5, 4, figsize=(11, 12))
for pair_number, (a, b) in enumerate(training_pairs):
    row, column = pair_number // 2, (pair_number % 2) * 2
    for offset, index in enumerate([a, b]):
        ax = axes[row, column + offset]
        ax.imshow(images[index], cmap="gray", vmin=0, vmax=255)
        ax.set_title(
            f"Pair {pair_number + 1}: person {labels[index]}, image {image_numbers[index]}\n"
            f"RMSE {distances[a, b]:.2f}",
            fontsize=9,
        )
        ax.axis("off")
fig.suptitle("Ten closest training-image pairs (lower pixel RMSE = more similar)")
fig.tight_layout(rect=(0, 0, 1, 0.96))
fig.savefig(results_dir / "closest_training_pairs.png", dpi=150)
plt.close(fig)

nearest_training = distances[:len(train_indices), :len(train_indices)].min(axis=1)
fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(nearest_training, bins=20, color="steelblue", edgecolor="white")
ax.set_title("Distance to each training image's closest other training image")
ax.set_xlabel("Pixel RMSE (original 0–255 intensity units)")
ax.set_ylabel("Number of training images")
fig.tight_layout()
fig.savefig(results_dir / "nearest_training_distances.png", dpi=150)
plt.close(fig)

print(f"Retained images analyzed: {len(images)}; training images: {len(train_indices)}")
print(f"Nearest training RMSE: min={nearest_training.min():.4f}, median={np.median(nearest_training):.4f}, max={nearest_training.max():.4f}")
print(f"Results saved to {results_dir}")
