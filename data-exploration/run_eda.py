"""Explore the original UMIST pixels without changing the saved data splits.

All plots use training images. The near-duplicate audit also compares images
across splits and reports those comparisons as numbers, not images.
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat
from scipy.spatial.distance import cdist, pdist, squareform


EDA_DIR = Path(__file__).resolve().parent
PROJECT_DIR = EDA_DIR.parent
SPLIT_KEYS = {
    "Training": "train_indices",
    "Validation": "val_indices",
    "Test": "test_indices",
}


def load_data():
    """Load raw images in source order and recover the saved split indices."""
    person_stacks = loadmat(PROJECT_DIR / "umist_cropped.mat")["facedat"][0]
    # MATLAB stores each person as (height, width, image). Put images first,
    # then concatenate in the same person order used by data_preparation.py.
    images_by_person = [np.moveaxis(stack, 2, 0) for stack in person_stacks]
    image_counts = [len(images) for images in images_by_person]
    images = np.concatenate(images_by_person)
    person_labels = np.repeat(np.arange(1, len(person_stacks) + 1), image_counts)
    image_numbers = np.concatenate([np.arange(1, count + 1) for count in image_counts])

    splits_path = PROJECT_DIR / "outputs" / "data_preparation" / "data_splits.npz"
    with np.load(splits_path) as saved_splits:
        split_indices = {name: saved_splits[key] for name, key in SPLIT_KEYS.items()}
        if not np.array_equal(person_labels[split_indices["Training"]], saved_splits["y_train"]):
            raise ValueError("Saved training labels do not match the original UMIST image order.")
    return images, person_labels, image_numbers, split_indices


def save_figure(fig, path):
    """Save and close a figure so repeated plots do not accumulate in memory."""
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_csv(path, headers, rows):
    """Write column names followed by the result rows."""
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(headers)
        writer.writerows(rows)


def show_face(ax, image, *, keep_frame=False):
    """Use the same grayscale for every face so brightness stays comparable."""
    ax.imshow(image, cmap="gray", vmin=0, vmax=255)
    if keep_frame:
        ax.set(xticks=[], yticks=[])
    else:
        ax.axis("off")


def plot_pose_variation(images, labels, image_numbers, output_dir):
    """Show six evenly spaced training views per person in source order."""
    person_count = int(labels.max())
    for first_person in range(1, person_count + 1, 5):
        last_person = min(first_person + 4, person_count)
        fig, axes = plt.subplots(5, 6, figsize=(10, 10))
        people = range(first_person, last_person + 1)
        for person, row in zip(people, axes):
            person_indices = np.flatnonzero(labels == person)
            source_order = np.argsort(image_numbers[person_indices])
            ordered_indices = person_indices[source_order]
            positions = np.linspace(0, len(ordered_indices) - 1, 6, dtype=int)
            row[0].set_ylabel(f"Person {person}")
            for ax, index in zip(row, ordered_indices[positions]):
                show_face(ax, images[index], keep_frame=True)
                ax.set_title(f"Image {image_numbers[index]}", fontsize=9)
        for unused_panel in axes[len(people):].flat:
            unused_panel.axis("off")

        fig.suptitle(
            f"Pose variation: people {first_person}–{last_person}\n"
            "Training images only; image numbers follow original source order"
        )
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        save_figure(fig, output_dir / f"people_{first_person:02d}_{last_person:02d}.png")


def analyze_brightness_contrast(images, labels, image_numbers, source_indices, output_dir):
    """Measure the mean and standard deviation of the pixels in each image."""
    # Average over the two spatial axes, leaving one value per image.
    brightness = images.mean(axis=(1, 2))
    contrast = images.std(axis=(1, 2))
    write_csv(
        output_dir / "image_statistics.csv",
        ["source_index", "person", "image_number", "brightness", "contrast"],
        zip(source_indices, labels, image_numbers, brightness, contrast),
    )

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    measures = [
        ("Brightness", "Mean pixel intensity", brightness),
        ("Contrast", "Pixel standard deviation", contrast),
    ]
    for ax, (title, x_label, values) in zip(axes, measures):
        ax.hist(values, bins=20, color="steelblue", edgecolor="white")
        ax.set(title=title, xlabel=x_label, ylabel="Number of training images")
        print(f"{title}: min={values.min():.2f}, median={np.median(values):.2f}, max={values.max():.2f}")
    fig.suptitle(f"Brightness and contrast: {len(images)} training images")
    fig.tight_layout()
    save_figure(fig, output_dir / "distributions.png")

    categories = [
        ("Darkest", np.argsort(brightness)[:4]),
        ("Brightest", np.argsort(-brightness)[:4]),
        ("Lowest contrast", np.argsort(contrast)[:4]),
        ("Highest contrast", np.argsort(-contrast)[:4]),
    ]
    fig, axes = plt.subplots(4, 4, figsize=(10, 12))
    for row, (category, indices) in zip(axes, categories):
        row[0].set_ylabel(category)
        for ax, index in zip(row, indices):
            show_face(ax, images[index], keep_frame=True)
            ax.set_title(
                f"Person {labels[index]}, image {image_numbers[index]}\n"
                f"Mean {brightness[index]:.1f}, SD {contrast[index]:.1f}",
                fontsize=9,
            )
    fig.suptitle("Relative brightness and contrast extremes: training images only")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save_figure(fig, output_dir / "extreme_examples.png")


def audit_near_duplicates(images, labels, image_numbers, split_indices, output_dir):
    """Rank the closest pairs and check for exact matches and split overlap."""
    retained_count = sum(len(indices) for indices in split_indices.values())
    print(f"Retained images audited: {retained_count}")

    pixels = images.reshape(len(images), -1).astype("float64")
    # Euclidean distance / sqrt(number of pixels) = pixel RMSE.
    rmse_divisor = np.sqrt(pixels.shape[1])

    comparisons = [
        ("Training", "Training"),
        ("Training", "Validation"),
        ("Training", "Test"),
        ("Validation", "Test"),
    ]
    summary_rows, closest_pair_rows = [], []
    for first_split, second_split in comparisons:
        first_ids = split_indices[first_split]
        second_ids = split_indices[second_split]
        if first_split == second_split:
            # pdist returns each distinct pair once, in upper-triangle order.
            distances = pdist(pixels[first_ids], metric="euclidean")
            rows, columns = np.triu_indices(len(first_ids), k=1)
        else:
            # Each row belongs to the first split; each column to the second.
            distance_grid = cdist(pixels[first_ids], pixels[second_ids], metric="euclidean")
            distances = distance_grid.ravel()
            rows, columns = np.indices(distance_grid.shape).reshape(2, -1)

        scores = distances / rmse_divisor
        closest = np.argsort(scores)[:10]
        closest_pairs = list(zip(first_ids[rows[closest]], second_ids[columns[closest]], scores[closest]))

        comparison = f"{first_split} / {second_split}"
        minimum_rmse = scores.min()
        exact_matches = np.count_nonzero(scores == 0)
        summary_rows.append((comparison, len(scores), minimum_rmse, exact_matches))
        for rank, (first_id, second_id, rmse) in enumerate(closest_pairs, start=1):
            closest_pair_rows.append((
                comparison, rank,
                first_id, first_split, labels[first_id], image_numbers[first_id],
                second_id, second_split, labels[second_id], image_numbers[second_id],
                rmse,
            ))
        print(
            f"{comparison}: {len(scores)} pairs, minimum RMSE={minimum_rmse:.4f}, "
            f"exact matches={exact_matches}"
        )
        if first_split == second_split:
            # Only the within-training comparison produces figures.
            plot_training_neighbors(images, labels, image_numbers, closest_pairs, scores, output_dir)

    write_csv(
        output_dir / "closest_pairs.csv",
        [
            "comparison", "rank",
            "source_index_a", "subset_a", "person_a", "image_number_a",
            "source_index_b", "subset_b", "person_b", "image_number_b",
            "pixel_rmse",
        ],
        closest_pair_rows,
    )
    write_csv(
        output_dir / "comparison_summary.csv",
        ["comparison", "pairs_compared", "minimum_pixel_rmse", "exact_matches"],
        summary_rows,
    )
    for first_split, second_split in comparisons[1:]:
        overlap = np.intersect1d(split_indices[first_split], split_indices[second_split]).size
        print(f"{first_split} / {second_split}: overlapping source IDs={overlap}")


def plot_training_neighbors(images, labels, image_numbers, closest_pairs, pair_rmse, output_dir):
    """Show the closest training pairs and one nearest distance per image."""
    fig, axes = plt.subplots(5, 4, figsize=(11, 12))
    pair_panels = axes.reshape(-1, 2)
    for rank, ((first_id, second_id, rmse), panels) in enumerate(
        zip(closest_pairs, pair_panels), start=1
    ):
        for ax, index in zip(panels, (first_id, second_id)):
            show_face(ax, images[index])
            ax.set_title(
                f"Pair {rank}: person {labels[index]}, image {image_numbers[index]}\n"
                f"RMSE {rmse:.2f}",
                fontsize=9,
            )
    fig.suptitle("Ten closest training-image pairs (lower pixel RMSE = more similar)")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save_figure(fig, output_dir / "closest_training_pairs.png")

    training_distances = squareform(pair_rmse)
    # Ignore each image's distance to itself when finding its nearest neighbor.
    np.fill_diagonal(training_distances, np.inf)
    nearest = training_distances.min(axis=1)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(nearest, bins=20, color="steelblue", edgecolor="white")
    ax.set_title("Distance to each training image's closest other training image")
    ax.set_xlabel("Pixel RMSE (original 0–255 intensity units)")
    ax.set_ylabel("Number of training images")
    fig.tight_layout()
    save_figure(fig, output_dir / "nearest_training_distances.png")
    print(f"Nearest training RMSE: min={nearest.min():.4f}, median={np.median(nearest):.4f}, max={nearest.max():.4f}")


def analyze_pixel_variability(images, labels, output_dir):
    """Compare how much each pixel varies within and between people."""
    images = images.astype("float64")
    overall_mean = images.mean(axis=0)
    total_variance = images.var(axis=0)
    people = np.unique(labels)
    images_by_person = [images[labels == person] for person in people]
    counts = np.array([len(group) for group in images_by_person])
    person_means = np.array([group.mean(axis=0) for group in images_by_person])
    person_variances = np.array([group.var(axis=0) for group in images_by_person])

    # Weight each person by their image count, so every image contributes
    # equally. Within measures spread around each person's mean; between
    # measures how far those means are from the overall mean face.
    squared_mean_differences = (person_means - overall_mean) ** 2
    within_variance = np.average(person_variances, axis=0, weights=counts)
    between_variance = np.average(squared_mean_differences, axis=0, weights=counts)
    if not np.allclose(total_variance, within_variance + between_variance):
        raise ValueError("Within- and between-person variances do not sum to total pixel variance.")

    # Plot SD (not variance) to put all heatmaps in original intensity units.
    total_sd = np.sqrt(total_variance)
    max_sd = total_sd.max()

    fig, axes = plt.subplots(1, 2, figsize=(8, 5), layout="constrained")
    show_face(axes[0], overall_mean)
    axes[0].set_title("Overall mean face (0–255)")
    heatmap = axes[1].imshow(total_sd, cmap="inferno", vmin=0, vmax=max_sd)
    axes[1].set_title("Pixel standard deviation")
    fig.colorbar(heatmap, ax=axes[1], label="Pixel intensity units", shrink=0.75)
    axes[1].axis("off")
    fig.suptitle(f"Mean and variability: {len(images)} training images")
    save_figure(fig, output_dir / "overall_mean_and_variability.png")

    fig, axes = plt.subplots(4, 5, figsize=(10, 10))
    for ax, person, mean, count in zip(axes.flat, people, person_means, counts):
        show_face(ax, mean)
        ax.set_title(f"Person {person} (n={count})", fontsize=10)
    fig.suptitle("Per-person mean faces: training only, shared grayscale range 0–255")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save_figure(fig, output_dir / "person_mean_faces.png")

    fig, axes = plt.subplots(1, 2, figsize=(8, 5), layout="constrained")
    variance_maps = [
        ("Within-person variability", within_variance),
        ("Between-person mean variability", between_variance),
    ]
    for ax, (title, variance) in zip(axes, variance_maps):
        heatmap = ax.imshow(np.sqrt(variance), cmap="inferno", vmin=0, vmax=max_sd)
        ax.set_title(title, fontsize=11)
        ax.axis("off")
    fig.colorbar(heatmap, ax=axes, label="Pixel intensity units (SD)", shrink=0.75)
    fig.suptitle("Count-weighted variance components: training images only")
    save_figure(fig, output_dir / "within_between_variability.png")

    mean_pixel_sd = np.sqrt(person_variances).mean(axis=(1, 2))
    rms_from_overall_mean = np.sqrt(squared_mean_differences.mean(axis=(1, 2)))
    write_csv(
        output_dir / "person_statistics.csv",
        ["person", "training_images", "mean_pixel_sd", "rms_deviation_from_overall_mean"],
        zip(people, counts, mean_pixel_sd, rms_from_overall_mean),
    )
    np.savez_compressed(
        output_dir / "pixel_statistics.npz",
        overall_mean=overall_mean, total_variance=total_variance,
        within_variance=within_variance, between_variance=between_variance,
        person_means=person_means, person_variances=person_variances,
        person_labels=people, training_counts=counts,
    )
    print(f"Total pixel SD: min={total_sd.min():.2f}, median={np.median(total_sd):.2f}, max={total_sd.max():.2f}")
    for name, variance in [("Within-person", within_variance), ("Between-person", between_variance)]:
        print(f"{name}: {100 * variance.sum() / total_variance.sum():.2f}% of summed pixel variance")


def main():
    """Load once and run the analyses in the same order as the README."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=EDA_DIR / "results",
        help="where to save the figures and data files (default: data-exploration/results)",
    )
    output_dir = parser.parse_args().output_dir
    try:
        images, labels, image_numbers, split_indices = load_data()
    except FileNotFoundError as error:
        parser.exit(1, f"{error}\nEnsure umist_cropped.mat exists and run python data_preparation.py first.\n")
    output_dir.mkdir(parents=True, exist_ok=True)
    train_indices = split_indices["Training"]
    train_images = images[train_indices]
    train_labels = labels[train_indices]
    train_image_numbers = image_numbers[train_indices]
    print(f"Exploring {len(train_images)} training images across {len(np.unique(train_labels))} people.")

    plot_pose_variation(train_images, train_labels, train_image_numbers, output_dir)
    analyze_brightness_contrast(
        train_images, train_labels, train_image_numbers, train_indices, output_dir
    )
    audit_near_duplicates(images, labels, image_numbers, split_indices, output_dir)
    analyze_pixel_variability(train_images, train_labels, output_dir)
    print(f"Results saved to {output_dir.resolve()}")


if __name__ == "__main__":
    main()
