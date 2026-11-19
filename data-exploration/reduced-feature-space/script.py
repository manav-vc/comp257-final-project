"""Explore training images with principal component analysis (PCA)."""

import csv
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat
from sklearn.decomposition import PCA


project_dir = Path(__file__).resolve().parents[2]
results_dir = Path(__file__).resolve().parent / "results"
results_dir.mkdir(exist_ok=True)

with np.load(project_dir / "outputs" / "data_preparation" / "data_splits.npz") as splits:
    X_train = splits["X_train"].astype("float64")
    labels = splits["y_train"]
    source_indices = splits["train_indices"]

# Centered training data has at most n_samples - 1 nonzero components.
pca = PCA(n_components=min(X_train.shape[0] - 1, X_train.shape[1]), svd_solver="full")
scores = pca.fit_transform(X_train)
variance_ratio = pca.explained_variance_ratio_
cumulative = np.cumsum(variance_ratio)
components = np.arange(1, len(variance_ratio) + 1)

with (results_dir / "explained_variance.csv").open("w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["component", "explained_variance_ratio", "cumulative_variance_ratio"])
    writer.writerows(zip(components, variance_ratio, cumulative))

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].bar(components[:50], variance_ratio[:50] * 100, color="steelblue")
axes[0].set_title("Individual explained variance: first 50 PCs")
axes[0].set_xlabel("Principal component")
axes[0].set_ylabel("Explained variance (%)")
axes[1].plot(components, cumulative * 100, color="steelblue")
for threshold in [90, 95, 99]:
    axes[1].axhline(threshold, linestyle="--", linewidth=0.8, label=f"{threshold}%")
axes[1].set_title("Cumulative explained variance: all fitted PCs")
axes[1].set_xlabel("Number of components")
axes[1].set_ylabel("Cumulative variance (%)")
axes[1].legend()
fig.suptitle("PCA of standardized training pixels")
fig.tight_layout()
fig.savefig(results_dir / "explained_variance.png", dpi=150)
plt.close(fig)

# These are extremes only in the displayed plane, not confirmed outliers.
plane_distance = np.sqrt(scores[:, 0] ** 2 + scores[:, 1] ** 2)
extreme_indices = np.argsort(-plane_distance)[:6]

fig, ax = plt.subplots(figsize=(10, 7), layout="constrained")
colors = plt.get_cmap("tab20")
markers = ["o", "s", "^", "D"]
for person in np.unique(labels):
    mask = labels == person
    ax.scatter(
        scores[mask, 0], scores[mask, 1], color=colors(person - 1),
        marker=markers[(person - 1) // 5], s=30, alpha=0.8, label=f"Person {person}",
    )
ax.scatter(
    scores[extreme_indices, 0], scores[extreme_indices, 1],
    facecolors="none", edgecolors="black", s=100, linewidths=1, label="Plane extremes",
)
ax.set_xlabel(f"PC1 ({variance_ratio[0] * 100:.2f}% explained variance)")
ax.set_ylabel(f"PC2 ({variance_ratio[1] * 100:.2f}% explained variance)")
ax.set_title("Training images in the first two PCs\nBlack outlines mark six farthest points from the plane's center")
ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=9)
fig.savefig(results_dir / "person_projection.png", dpi=150)
plt.close(fig)

faces = loadmat(project_dir / "umist_cropped.mat")["facedat"][0]
offsets = np.cumsum([0] + [person.shape[2] for person in faces])
image_numbers = source_indices - offsets[labels - 1] + 1
fig, axes = plt.subplots(2, 3, figsize=(8, 8), layout="constrained")
for rank, (ax, index) in enumerate(zip(axes.flat, extreme_indices), start=1):
    person = labels[index]
    image_number = image_numbers[index]
    ax.imshow(faces[person - 1][:, :, image_number - 1], cmap="gray", vmin=0, vmax=255)
    ax.set_title(
        f"{rank}: person {person}, image {image_number}\n"
        f"PC1/PC2 distance {plane_distance[index]:.1f}", fontsize=10,
    )
    ax.axis("off")
fig.suptitle("Six farthest training images in the displayed PCA plane")
fig.savefig(results_dir / "projection_extremes.png", dpi=150)
plt.close(fig)

with (results_dir / "training_projection.csv").open("w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["source_index", "person", "image_number", "pc1", "pc2", "pc3", "pc1_pc2_distance"])
    writer.writerows(zip(source_indices, labels, image_numbers, scores[:, 0], scores[:, 1], scores[:, 2], plane_distance))

np.savez_compressed(
    results_dir / "training_scores.npz", scores=scores, person_labels=labels,
    source_indices=source_indices, explained_variance_ratio=variance_ratio,
)
joblib.dump(pca, results_dir / "pca.joblib", compress=3)

print(f"Training matrix: {X_train.shape}; PCA scores: {scores.shape}")
print(f"First two PCs explain {cumulative[1] * 100:.2f}% of standardized training variance")
for count in [10, 20, 50, 100]:
    print(f"{count} components: {cumulative[count - 1] * 100:.2f}% cumulative variance")
for threshold in [0.90, 0.95, 0.99]:
    count = np.searchsorted(cumulative, threshold) + 1
    print(f"Components for {threshold * 100:.0f}% variance: {count}")
for rank, index in enumerate(extreme_indices, start=1):
    print(f"Plane extreme {rank}: person {labels[index]}, image {image_numbers[index]}, distance={plane_distance[index]:.2f}")
print(f"Results saved to {results_dir}")
