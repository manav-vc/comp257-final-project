"""Prepare, explore, and split the UMIST face dataset.

Run: python data_preparation.py
Packages: numpy, pandas, scipy, scikit-learn, matplotlib, joblib
"""

# Setup

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.io import loadmat
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


project_dir = Path(__file__).resolve().parent
output_dir = project_dir / "outputs" / "data_preparation"
output_dir.mkdir(parents=True, exist_ok=True)


# PART 1 - DATA PREPARATION
# ============================================================================

# 1.1 Load the dataset.
mat = loadmat(project_dir / "umist_cropped.mat")
faces = mat["facedat"][0]
print("Dataset variables:", [name for name in mat if not name.startswith("__")])
print("facedat shape:", mat["facedat"].shape)

# 1.2 Extract images and person labels.
images = []
labels = []
for person, person_images in enumerate(faces, start=1):
    images.extend(np.moveaxis(person_images, 2, 0))
    labels.extend([person] * person_images.shape[2])

# 1.3 Flatten images into a labeled DataFrame.
images = np.array(images)
pixels = images.reshape(len(images), -1)
df = pd.DataFrame(pixels, columns=[f"pixel_{i}" for i in range(pixels.shape[1])])
df["person"] = labels

# 1.4 Check data quality.
print(f"\nImages: {len(images)} | People: {df['person'].nunique()}")
print(f"Image shape: {images.shape[1:]} | Pixel type: {images.dtype}")
print(f"Pixel range: {pixels.min()} to {pixels.max()}")
print("DataFrame shape:", df.shape)
print("Missing values:", df.isna().sum().sum())
print("Duplicate images:", df.drop(columns="person").duplicated().sum())
print("\nDataFrame preview:")
print(df.iloc[:5, [0, 1, 2, -1]])

# 1.5 Remove duplicates before splitting.
df = df.drop_duplicates()
print(f"\nImages after removing exact duplicates: {len(df)}")


# PART 2 - DATA SPLITTING AND EXPLORATION
# ============================================================================

# 2.1 Show one image per person.
fig, axes = plt.subplots(4, 5, figsize=(10, 9))
for person, ax in enumerate(axes.flat, start=1):
    ax.imshow(faces[person - 1][:, :, 0], cmap="gray", vmin=0, vmax=255)
    ax.set_title(f"Person {person}")
    ax.axis("off")
fig.suptitle("UMIST sample faces")
fig.tight_layout()
fig.savefig(output_dir / "sample_faces.png", dpi=150)
plt.close(fig)

# 2.2 Plot images per person.
class_counts = df["person"].value_counts().sort_index()
print("\nImages per person:")
print(class_counts.to_string())
ax = class_counts.plot.bar(figsize=(11, 4), color="steelblue", rot=0)
ax.set(title="Images per person before splitting", xlabel="Person", ylabel="Images")
ax.figure.tight_layout()
ax.figure.savefig(output_dir / "class_distribution.png", dpi=150)
plt.close(ax.figure)

# 2.3 Split 70/15/15, preserving class proportions.
X = df.drop(columns="person").astype("float32")
y = df["person"]
# Reserve 30% for validation and testing.
X_train, X_holdout, y_train, y_holdout = train_test_split(
    X, y, test_size=0.30, stratify=y, random_state=42
)
# Split the holdout equally.
X_val, X_test, y_val, y_test = train_test_split(
    X_holdout, y_holdout, test_size=0.50, stratify=y_holdout, random_state=42
)

# 2.4 Print and save subset counts.
split_counts = pd.DataFrame({
    "Training": y_train.value_counts(),
    "Validation": y_val.value_counts(),
    "Test": y_test.value_counts(),
}).sort_index()
split_counts.index.name = "Person"
split_counts.to_csv(output_dir / "split_counts.csv")
print("\nImages per person after splitting:")
print(split_counts)
print("\nSubset sizes:")
print(split_counts.sum())

# 2.5 Plot class counts in each subset.
fig, axes = plt.subplots(1, 3, figsize=(16, 4), sharey=True)
for ax, subset in zip(axes, split_counts.columns):
    split_counts[subset].plot.bar(ax=ax, color="steelblue", rot=0)
    ax.set_title(f"{subset} ({split_counts[subset].sum()} images)")
    ax.set_xlabel("Person")
axes[0].set_ylabel("Images")
fig.suptitle("Images per person after stratified splitting")
fig.tight_layout()
fig.savefig(output_dir / "split_distribution.png", dpi=150)
plt.close(fig)

# 2.6 Standardize using training statistics only.
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)

# 2.7 Save splits, source indices, and scaler.
np.savez_compressed(
    output_dir / "data_splits.npz",
    X_train=X_train, X_val=X_val, X_test=X_test,
    y_train=y_train.to_numpy(), y_val=y_val.to_numpy(), y_test=y_test.to_numpy(),
    train_indices=y_train.index.to_numpy(),
    val_indices=y_val.index.to_numpy(),
    test_indices=y_test.index.to_numpy(),
    image_shape=np.array(images.shape[1:]),
)
joblib.dump(scaler, output_dir / "scaler.joblib")
print(f"\nPlots, split counts, scaled data, and scaler saved to:\n{output_dir}")
