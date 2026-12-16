"""Compare K-means and hierarchical clustering on the UMIST validation split."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from scipy.cluster.hierarchy import cut_tree, dendrogram, linkage
from scipy.linalg import qr
from scipy.spatial.distance import pdist
from sklearn.cluster import KMeans
from sklearn.metrics import (adjusted_rand_score, normalized_mutual_info_score,
                             pairwise_distances, pairwise_distances_argmin, silhouette_score)
from threadpoolctl import threadpool_limits


from project_paths import OUTPUTS_DIR, PREPARATION_DIR, REDUCTION_DIR


SUBSETS = ("train", "val")
REPRESENTATIONS = ("Standardized pixels", "PCA", "Autoencoder")
METHODS = ("K-means", "Hierarchical")
LINKAGES = ("ward", "average")


def load_inputs(features_dir, dimension):
    with np.load(PREPARATION_DIR / "data_splits.npz") as splits:
        raw = tuple(splits[f"X_{subset}"] for subset in SUBSETS)
        labels = tuple(splits[f"y_{subset}"] for subset in SUBSETS)
        ids = tuple(splits[f"{subset}_indices"] for subset in SUBSETS)
    with np.load(features_dir / f"features_{dimension:03d}.npz") as reduced:
        for subset, y, source_ids in zip(SUBSETS, labels, ids):
            if not (np.array_equal(source_ids, reduced[f"{subset}_indices"])
                    and np.array_equal(y, reduced[f"y_{subset}"])):
                raise ValueError(f"Source IDs or labels differ in the saved {subset} features.")
        pca = tuple(reduced[f"pca_{subset}"] for subset in SUBSETS)
        autoencoder = tuple(reduced[f"autoencoder_{subset}"] for subset in SUBSETS)
    if np.intersect1d(*ids).size:
        raise ValueError("Training and validation source IDs overlap.")
    for features in (pca, autoencoder):
        if any(X.shape != (len(y), dimension) or not np.isfinite(X).all()
               for X, y in zip(features, labels)):
            raise ValueError("Invalid reduced features.")
    return dict(zip(REPRESENTATIONS, (raw, pca, autoencoder))), labels, ids


def cluster_metrics(groups, distances):
    occupied = len(np.unique(groups))
    silhouette = (float(silhouette_score(distances, groups, metric="precomputed"))
                  if 2 <= occupied < len(groups) else None)
    return occupied, silhouette


def group_composition(groups, labels, cluster_count, people):
    counts = np.zeros((cluster_count, len(people)), dtype=int)
    np.add.at(counts, (groups, np.searchsorted(people, labels)), 1)
    return counts


def tune_representation(name, train, val, counts, seed):
    distances = pairwise_distances(val, metric="euclidean")
    np.fill_diagonal(distances, 0)
    candidates = []

    def record(method, linkage_name, k, train_groups, val_groups, seconds, artifact):
        occupied, silhouette = cluster_metrics(val_groups, distances)
        candidates.append({
            "representation": name, "features": train.shape[1], "method": method,
            "linkage": linkage_name, "requested_clusters": k,
            "train_clusters": len(np.unique(train_groups)), "val_clusters": occupied,
            "val_silhouette": silhouette, "fit_seconds": seconds,
            "train_groups": train_groups, "val_groups": val_groups, "artifact": artifact,
        })

    kmeans_train = train
    projection_seconds = 0.0
    kmeans_tol = 1e-4
    projected = train.shape[1] > 2 * len(train)
    if projected:
        # Thin QR preserves every training distance, without truncating any PCs.
        start = perf_counter()
        centered = train.T.astype(np.float64, order="F")
        mean = centered.mean(axis=1)
        centered -= mean[:, None]
        basis, coordinates = qr(centered, mode="economic", overwrite_a=True)
        kmeans_train = np.ascontiguousarray(coordinates.T)
        projection_seconds = perf_counter() - start
    # sklearn scales tol by the mean feature variance, not the total variance.
    fit_tol = kmeans_tol * kmeans_train.shape[1] / train.shape[1] if projected else kmeans_tol

    for k in counts:
        start = perf_counter()
        model = KMeans(n_clusters=k, init="k-means++", n_init=20, random_state=seed, tol=fit_tol)
        train_groups = model.fit_predict(kmeans_train)
        if projected:
            # Keep the saved estimator usable on the original standardized pixels.
            model.cluster_centers_ = np.ascontiguousarray(
                model.cluster_centers_ @ basis.T + mean, dtype=train.dtype,
            )
            model.n_features_in_ = train.shape[1]
            model.tol = kmeans_tol
        seconds = perf_counter() - start + projection_seconds
        record("K-means", "", k, train_groups, model.predict(val), seconds, {"model": model})

    # Reuse the same training distances and one tree per linkage across cuts.
    start = perf_counter()
    condensed = pdist(train, metric="euclidean")
    distance_seconds = perf_counter() - start
    for linkage_name in LINKAGES:
        start = perf_counter()
        tree = linkage(condensed, method=linkage_name)
        tree_seconds = perf_counter() - start + distance_seconds
        for k in counts:
            start = perf_counter()
            train_groups = cut_tree(tree, n_clusters=k).ravel()
            centers = np.stack([train[train_groups == label].mean(axis=0) for label in range(k)])
            seconds = perf_counter() - start + tree_seconds
            # Agglomerative clustering does not natively predict on new images.
            val_groups = pairwise_distances_argmin(val, centers, metric="euclidean")
            record("Hierarchical", linkage_name, k, train_groups, val_groups, seconds,
                   {"tree": tree, "centers": centers})
    return candidates


def select_candidates(candidates):
    selected = []
    for name in REPRESENTATIONS:
        for method in METHODS:
            eligible = [
                run for run in candidates if run["representation"] == name
                and run["method"] == method and run["val_silhouette"] is not None
            ]
            if not eligible:
                raise ValueError(f"No valid validation silhouette for {name}, {method}.")
            selected.append(max(eligible, key=lambda run: (
                run["val_silhouette"], -run["requested_clusters"],
            )))
    return selected


def composition_rows(composition, people):
    for group, row in enumerate(composition):
        size = int(row.sum())
        most_common = "/".join(str(p) for p in people[row == row.max()]) if size else ""
        yield {
            "cluster": group + 1, "size": size, "most_common_person": most_common,
            "distinct_people": int(np.count_nonzero(row)),
            "purity": float(row.max() / size) if size else "",
            **{f"person_{p}": int(count) for p, count in zip(people, row)},
        }


def write_csv(path, rows):
    rows = list(rows)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def title_for(run):
    suffix = f", {run['linkage'].capitalize()}" if run["linkage"] else ""
    return f"{run['representation']} · {run['method']}{suffix} (k={run['requested_clusters']})"


def plot_assignments(selected, coords, path):
    fig, axes = plt.subplots(3, 2, figsize=(11, 11), sharex=True, sharey=True, layout="constrained")
    largest = max(run["requested_clusters"] for run in selected)
    palette = [color for name in ("tab20", "tab20b", "tab20c") for color in plt.get_cmap(name).colors]
    cmap = ListedColormap(palette[:largest])
    norm = BoundaryNorm(np.arange(0.5, largest + 1.5), cmap.N)
    for ax, run in zip(axes.flat, selected):
        points = ax.scatter(coords[:, 0], coords[:, 1], c=run["val_groups"] + 1, cmap=cmap,
                            norm=norm, s=30, alpha=0.9, edgecolors="#333333", linewidths=0.35)
        ax.set_title(title_for(run), fontsize=10)
    for ax in axes[-1]:
        ax.set_xlabel("Training pixel PCA: PC1")
    for ax in axes[:, 0]:
        ax.set_ylabel("Training pixel PCA: PC2")
    colorbar = fig.colorbar(points, ax=axes, ticks=np.arange(1, largest + 1), fraction=0.035)
    colorbar.ax.tick_params(labelsize=7)
    colorbar.set_label("Cluster ID (local to each panel)")
    fig.suptitle("Validation cluster assignments in the same 2D projection")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_compositions(selected, people, path):
    fig, axes = plt.subplots(3, 2, figsize=(11, 12), layout="constrained")
    largest = max(run["val_composition"].max() for run in selected)
    for ax, run in zip(axes.flat, selected):
        counts = run["val_composition"]
        pixels = ax.imshow(counts, cmap="Blues", vmin=0, vmax=largest, aspect="auto")
        ax.set_title(title_for(run), fontsize=10)
        ax.set_xticks(np.arange(len(people)), people, fontsize=7)
        ax.set_yticks(np.arange(0, len(counts), max(1, len(counts) // 10)))
        ax.set_yticklabels(ax.get_yticks() + 1, fontsize=8)
        ax.set_ylabel("Cluster ID")
        ax.set_xlabel("Person label")
    fig.colorbar(pixels, ax=axes, fraction=0.035, label="Validation images")
    fig.suptitle("Cluster composition on validation images")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_tree(selected, path):
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), layout="constrained")
    for ax, run in zip(axes, (run for run in selected if run["method"] == "Hierarchical")):
        dendrogram(run["artifact"]["tree"], truncate_mode="lastp", p=13, color_threshold=0,
                   above_threshold_color="steelblue", leaf_font_size=8, ax=ax)
        ax.set(title=title_for(run), ylabel="Merge distance")
    axes[-1].set_xlabel("Leaf (parentheses show number of training images in collapsed branches)")
    fig.suptitle("Training dendrograms (top merges only)")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def report(output, selected, candidates, labels, ids, display_coordinates):
    people = np.unique(np.concatenate(labels))
    rows = []
    selected_ids = {id(run) for run in selected}
    for run in candidates:
        clusters = run["requested_clusters"]
        validation = group_composition(run["val_groups"], labels[1], clusters, people)
        metrics = {
            "val_silhouette": run["val_silhouette"],
            "val_purity": float(validation.max(axis=1).sum() / len(labels[1])),
            "val_ari": float(adjusted_rand_score(labels[1], run["val_groups"])),
            "val_nmi": float(normalized_mutual_info_score(labels[1], run["val_groups"])),
            "val_mixed_clusters": int(np.count_nonzero(np.count_nonzero(validation, axis=1) > 1)),
            "val_people_split": int(np.count_nonzero(np.count_nonzero(validation, axis=0) > 1)),
        }
        rows.append({
            **{key: run[key] for key in (
                "representation", "features", "method", "linkage",
                "requested_clusters", "train_clusters", "val_clusters", "fit_seconds",
            )},
            **metrics, "selected": id(run) in selected_ids,
        })
        if id(run) in selected_ids:
            run["val_composition"] = validation
    write_csv(output / "tuning.csv", rows)
    write_csv(output / "selected.csv", (row for row in rows if row["selected"]))

    models = {}
    for run in selected:
        suffix = f"{run['representation']}_{run['method']}".lower().replace(" ", "_").replace("-", "_")
        models[suffix] = {
            **run["artifact"], "requested_clusters": run["requested_clusters"],
            "linkage": run["linkage"], "features": run["features"],
        }
        for subset, y, source_ids in zip(SUBSETS, labels, ids):
            groups = run[f"{subset}_groups"]
            table = group_composition(groups, y, run["requested_clusters"], people)
            write_csv(output / f"{suffix}_{subset}_composition.csv", composition_rows(table, people))
            write_csv(output / f"{suffix}_{subset}_assignments.csv", (
                {"source_index": image, "person": person, "cluster": group + 1}
                for image, person, group in zip(source_ids, y, groups)
            ))
    joblib.dump(models, output / "models.joblib", compress=3)
    plot_assignments(selected, display_coordinates, output / "validation_clusters.png")
    plot_compositions(selected, people, output / "validation_composition.png")
    plot_tree(selected, output / "training_dendrograms.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dimension", type=int, default=50)
    parser.add_argument("--counts", type=int, nargs="+", default=[10, 15, 20, 25, 30])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--features-dir", type=Path, default=REDUCTION_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUTS_DIR / "clustering" / "initial")
    parser.add_argument("--follow-up-output-dir", type=Path,
                        help="also report the 30, 35, and 40 cluster sweep in this folder")
    args = parser.parse_args()
    counts = sorted(set(args.counts))
    if min(counts) < 2 or args.dimension < 2 or args.threads < 1:
        parser.error("counts and dimensions must be at least two; threads must be positive")
    sweeps = [(args.output_dir, counts)]
    if args.follow_up_output_dir is not None:
        sweeps.append((args.follow_up_output_dir, [30, 35, 40]))
    all_counts = sorted({k for _, sweep_counts in sweeps for k in sweep_counts})
    try:
        datasets, labels, ids = load_inputs(args.features_dir, args.dimension)
        pca = joblib.load(args.features_dir / "pca.joblib")
    except FileNotFoundError as error:
        raise SystemExit(f"Missing prepared data or PCA/autoencoder artifacts: {error}") from error
    if max(all_counts) > len(labels[0]):
        parser.error("cluster count cannot exceed the number of training images")
    if max(all_counts) > 60:
        parser.error("up to 60 cluster IDs can be displayed with the categorical plot colors")
    candidates = []
    with threadpool_limits(limits=args.threads):
        for name, (train, val) in datasets.items():
            print(f"Tuning K-means and hierarchical on {name}: {train.shape[1]} features", flush=True)
            candidates.extend(tune_representation(name, train, val, all_counts, args.seed))
        coordinates = pca.transform(datasets["Standardized pixels"][1])[:, :2]
        for output, sweep_counts in sweeps:
            output.mkdir(parents=True, exist_ok=True)
            runs = [run for run in candidates if run["requested_clusters"] in sweep_counts]
            report(output, select_candidates(runs), runs, labels, ids, coordinates)
            settings = {
                "seed": args.seed, "threads": args.threads, "reduced_dimension": args.dimension,
                "cluster_counts": sweep_counts, "train_size": len(labels[0]), "validation_size": len(labels[1]),
                "distance": "euclidean", "kmeans_init": "k-means++", "kmeans_n_init": 20,
                "hierarchical_linkages": LINKAGES,
                "hierarchical_validation_assignment": "nearest training cluster centroid",
                "selection": "validation silhouette, then fewer clusters on a tied score",
                "test_split_used": False,
            }
            (output / "settings.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
            print(f"Results saved to {output}")


if __name__ == "__main__":
    main()
