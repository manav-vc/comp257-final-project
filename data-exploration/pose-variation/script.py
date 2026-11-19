"""Show pose variation using six training images per person."""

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

# Saved indices refer to the original rows, before duplicate removal.
offsets = np.cumsum([0] + [images.shape[2] for images in faces])

for first_person in range(0, len(faces), 5):
    fig, axes = plt.subplots(5, 6, figsize=(10, 10))
    for row in range(5):
        person = first_person + row
        image_indices = np.sort(train_indices[train_labels == person + 1]) - offsets[person]
        positions = np.linspace(0, len(image_indices) - 1, 6, dtype=int)

        for column, image_index in enumerate(image_indices[positions]):
            ax = axes[row, column]
            ax.imshow(faces[person][:, :, image_index], cmap="gray", vmin=0, vmax=255)
            ax.set_title(f"Image {image_index + 1}", fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
            if column == 0:
                ax.set_ylabel(f"Person {person + 1}")

    fig.suptitle(
        f"Pose variation: people {first_person + 1}–{first_person + 5}\n"
        "Training images only; image numbers follow original source order"
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    output_path = results_dir / f"people_{first_person + 1:02d}_{first_person + 5:02d}.png"
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Saved {output_path}")
