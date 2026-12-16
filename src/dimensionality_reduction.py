"""Compare training-fitted PCA and a convolutional autoencoder on UMIST."""

import argparse
import csv
import json
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sklearn
import torch
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits
from torch import nn
from torch.utils.data import DataLoader


from project_paths import PREPARATION_DIR, REDUCTION_DIR


IMAGE_SHAPE = (112, 92)
PIXELS = IMAGE_SHAPE[0] * IMAGE_SHAPE[1]


def make_encoder(dimension, channels):
    c1, c2, c3 = channels
    return nn.Sequential(
        nn.Conv2d(1, c1, 3, stride=2, padding=1), nn.ReLU(),
        nn.Conv2d(c1, c2, 3, stride=2, padding=1), nn.ReLU(),
        nn.Conv2d(c2, c3, 3, stride=2, padding=1), nn.ReLU(),
        nn.Flatten(), nn.Linear(c3 * 14 * 12, dimension),
    )


def make_decoder(dimension, channels):
    c1, c2, c3 = channels
    return nn.Sequential(
        nn.Linear(dimension, c3 * 14 * 12), nn.ReLU(),
        nn.Unflatten(1, (c3, 14, 12)),
        # 14 x 12 -> 28 x 23 -> 56 x 46 -> 112 x 92.
        nn.ConvTranspose2d(c3, c2, 3, stride=2, padding=1, output_padding=(1, 0)),
        nn.ReLU(),
        nn.ConvTranspose2d(c2, c1, 3, stride=2, padding=1, output_padding=1),
        nn.ReLU(),
        nn.ConvTranspose2d(c1, 1, 3, stride=2, padding=1, output_padding=1),
    )


def load_fit_splits(path):
    # Do not access any *_test arrays while selecting the representations.
    keys = ("X_train", "X_val", "y_train", "y_val", "train_indices", "val_indices")
    with np.load(path) as data:
        if tuple(data["image_shape"]) != IMAGE_SHAPE:
            raise ValueError(f"Expected grayscale images of shape {IMAGE_SHAPE}.")
        splits = {key: data[key] for key in keys}
    for subset in ("train", "val"):
        X, y, ids = (splits[key] for key in (f"X_{subset}", f"y_{subset}", f"{subset}_indices"))
        if X.ndim != 2 or not len(X) or X.shape[1] != PIXELS or not np.isfinite(X).all():
            raise ValueError(f"Invalid standardized pixels in the {subset} split.")
        if y.shape != (len(X),) or ids.shape != y.shape or np.unique(ids).size != len(ids):
            raise ValueError(f"Invalid labels or source indices in the {subset} split.")
    if np.intersect1d(splits["train_indices"], splits["val_indices"]).size:
        raise ValueError("Training and validation share source indices.")
    return splits


def image_tensor(pixels):
    return torch.from_numpy(pixels.astype("float32", copy=False)).reshape(-1, 1, *IMAGE_SHAPE)


def fit_autoencoder(train, val, dimension, args):
    torch.manual_seed(args.seed)
    encoder = make_encoder(dimension, args.channels)
    decoder = make_decoder(dimension, args.channels)
    model = nn.Sequential(encoder, decoder).to(device=train.device, memory_format=torch.channels_last)
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay,
    )
    batches = DataLoader(
        range(len(train)), batch_size=args.batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
    )
    best_loss = float("inf")
    best_epoch = 0
    best_state = None
    history = []
    started = perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for indices in batches:
            batch = train[indices]
            optimizer.zero_grad()
            loss = loss_fn(model(batch), batch)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch)
        model.eval()
        with torch.inference_mode():
            val_loss = loss_fn(model(val), val).item()
        if not np.isfinite(val_loss):
            raise ValueError(f"Non-finite validation loss in epoch {epoch}.")
        history.append({"epoch": epoch, "train_mse": total / len(train), "val_mse": val_loss})
        if val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())
        if epoch == 1 or epoch % 10 == 0:
            print(f"  Epoch {epoch}/{args.epochs}: validation MSE {val_loss:.5f}", flush=True)
        if epoch - best_epoch >= args.patience:
            break
    elapsed = perf_counter() - started
    model.load_state_dict(best_state)
    return encoder, decoder, history, best_epoch, elapsed


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_variance(pca, path):
    ratios = pca.explained_variance_ratio_ * 100
    counts = np.arange(1, len(ratios) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    axes[0].bar(counts, ratios, color="steelblue")
    axes[0].set(ylabel="Explained variance (%)", title="Individual")
    axes[1].plot(counts, np.cumsum(ratios), color="steelblue")
    axes[1].set(ylabel="Cumulative explained variance (%)", title="Cumulative", ylim=(0, 100))
    for ax in axes:
        ax.set_xlabel("Number of principal components")
    fig.suptitle("PCA on standardized training pixels")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_learning_curves(history, best_epoch, dimension, path):
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    epochs = [row["epoch"] for row in history]
    ax.plot(epochs, [row["train_mse"] for row in history], label="Training")
    ax.plot(epochs, [row["val_mse"] for row in history], label="Validation")
    ax.axvline(best_epoch, color="gray", linestyle="--", label=f"Best epoch: {best_epoch}")
    ax.set(xlabel="Epoch", ylabel="MSE on standardized pixels",
           title=f"Convolutional autoencoder: {dimension} features")
    ax.legend()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_projections(pca_val, latent_val_2d, labels, dimension, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), layout="constrained")
    colors = plt.get_cmap("tab20")
    markers = ("o", "s", "^", "D")
    for ax, values, title, axis_prefix in zip(
        axes, (pca_val, latent_val_2d), ("PCA scores", "Autoencoder latent codes"),
        ("PC", "Latent PC"),
    ):
        for i, person in enumerate(np.unique(labels)):
            x, y = values[labels == person, :2].T
            ax.scatter(x, y, color=colors(i % 20), marker=markers[(i // 5) % 4],
                       label=str(person), s=26, alpha=0.8)
        ax.set(xlabel=f"{axis_prefix} 1", ylabel=f"{axis_prefix} 2", title=title)
    axes[1].legend(title="Person", bbox_to_anchor=(1.02, 1), loc="upper left", ncol=2)
    fig.suptitle(f"Validation views of {dimension}-feature representations\n"
                 "Both projection planes fitted on training data")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_reconstructions(original, pca, autoencoder, labels, ids, dimension, path):
    order = np.argsort(ids)
    examples = order[np.linspace(0, len(order) - 1, num=min(6, len(order)), dtype=int)]
    fig, axes = plt.subplots(3, len(examples), figsize=(10, 5), squeeze=False,
                             layout="constrained")
    for col, index in enumerate(examples):
        for row, (pixels, name) in enumerate(zip((original, pca, autoencoder),
                                                  ("Original", "PCA", "Autoencoder"))):
            ax = axes[row, col]
            ax.imshow(pixels[index].reshape(IMAGE_SHAPE), cmap="gray", vmin=0, vmax=255)
            ax.set_xticks([])
            ax.set_yticks([])
            if col == 0:
                ax.set_ylabel(name)
            if row == 0:
                ax.set_title(f"Person {labels[index]}\nSource {ids[index]}", fontsize=9)
    fig.suptitle(f"Validation reconstructions at {dimension} features")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def comparison_row(method, dimension, expected, reconstructed, fit_seconds,
                   *, variance="", best_epoch="", seed=""):
    rmse = np.sqrt(np.mean(np.square(expected - reconstructed, dtype=np.float64)))
    return {
        "method": method,
        "features": dimension,
        "compression_ratio": round(PIXELS / dimension, 2),
        "validation_pixel_rmse": round(float(rmse), 5),
        "training_seconds": round(fit_seconds, 3),
        "explained_variance_pct": variance,
        "best_epoch": best_epoch,
        "seed": seed,
    }


def run(args):
    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("CUDA is unavailable. Use a CUDA-enabled PyTorch environment or run with --device cpu.")
        torch.backends.cudnn.deterministic = True
        print(f"Autoencoder device: {torch.cuda.get_device_name(device)}", flush=True)
    try:
        splits = load_fit_splits(PREPARATION_DIR / "data_splits.npz")
        scaler = joblib.load(PREPARATION_DIR / "scaler.joblib")
    except FileNotFoundError as exc:
        raise SystemExit("Run python src/data_preparation.py first to produce the saved splits and scaler.") from exc
    X_train, X_val = splits["X_train"], splits["X_val"]
    y_train, y_val = splits["y_train"], splits["y_val"]
    train_ids, val_ids = splits["train_indices"], splits["val_indices"]
    dimensions = sorted(set(args.dimensions))
    if max(dimensions) > min(len(X_train) - 1, X_train.shape[1]):
        raise SystemExit("A requested dimension exceeds the rank limit of the centered training matrix.")
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    train, val = (image_tensor(pixels).to(device) for pixels in (X_train, X_val))
    original_val = scaler.inverse_transform(X_val)

    # One deterministic fit provides the first k components for every candidate k.
    started = perf_counter()
    pca = PCA(n_components=max(dimensions), svd_solver="full").fit(X_train)
    pca_seconds = perf_counter() - started
    pca_train, pca_val = pca.transform(X_train), pca.transform(X_val)
    joblib.dump(pca, output / "pca.joblib", compress=3)
    plot_variance(pca, output / "explained_variance.png")
    rows = []
    for dimension in dimensions:
        suffix = f"{dimension:03d}"
        pca_reconstruction = pca_val[:, :dimension] @ pca.components_[:dimension] + pca.mean_
        pca_pixels = scaler.inverse_transform(pca_reconstruction)
        variance = float(pca.explained_variance_ratio_[:dimension].sum() * 100)
        rows.append(comparison_row(
            "PCA", dimension, original_val, pca_pixels, pca_seconds, variance=round(variance, 3),
        ))

        print(f"Training autoencoder with {dimension} features...", flush=True)
        encoder, decoder, history, best_epoch, ae_seconds = fit_autoencoder(train, val, dimension, args)
        with torch.inference_mode():
            latent_train = encoder(train).cpu().numpy()
            encoded_val = encoder(val)
            latent_val = encoded_val.cpu().numpy()
            ae_reconstruction = decoder(encoded_val).reshape(-1, PIXELS).cpu().numpy()
        ae_pixels = scaler.inverse_transform(ae_reconstruction)
        rows.append(comparison_row(
            "Convolutional autoencoder", dimension, original_val, ae_pixels, ae_seconds,
            best_epoch=best_epoch, seed=args.seed,
        ))
        torch.save({
            "dimension": dimension,
            "channels": list(args.channels),
            "image_shape": list(IMAGE_SHAPE),
            "encoder_state_dict": encoder.cpu().state_dict(),
            "decoder_state_dict": decoder.cpu().state_dict(),
        }, output / f"autoencoder_{suffix}.pt")
        np.savez_compressed(
            output / f"features_{suffix}.npz",
            pca_train=pca_train[:, :dimension], pca_val=pca_val[:, :dimension],
            autoencoder_train=latent_train, autoencoder_val=latent_val,
            y_train=y_train, y_val=y_val, train_indices=train_ids, val_indices=val_ids,
        )
        latent_projection = PCA(n_components=2, svd_solver="full").fit(latent_train)
        plot_projections(pca_val, latent_projection.transform(latent_val), y_val, dimension,
                         output / f"projection_{suffix}.png")
        plot_reconstructions(original_val, pca_pixels, ae_pixels, y_val, val_ids, dimension,
                             output / f"reconstructions_{suffix}.png")
        plot_learning_curves(history, best_epoch, dimension, output / f"loss_{suffix}.png")
        write_csv(output / f"loss_{suffix}.csv", history)
        print(f"  Validation RMSE: PCA {rows[-2]['validation_pixel_rmse']:.2f}, "
              f"autoencoder {rows[-1]['validation_pixel_rmse']:.2f}; "
              f"best epoch {best_epoch}/{len(history)}.", flush=True)

    write_csv(output / "comparison.csv", rows)
    settings = {
        **{key: value for key, value in vars(args).items() if key != "output_dir"},
        "dimensions": dimensions,
        "image_shape": IMAGE_SHAPE,
        "training_images": len(train),
        "validation_images": len(val),
        "optimizer": "AdamW",
        "loss": "MSE on standardized pixels",
        "scaler": "outputs/data_preparation/scaler.joblib",
        "pca_fit_seconds_shared_across_dimensions": True,
        "versions": {"numpy": np.__version__, "scikit_learn": sklearn.__version__,
                     "torch": torch.__version__, "matplotlib": matplotlib.__version__},
    }
    (output / "settings.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    print(f"Results saved to {output}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dimensions", type=int, nargs="+", default=[10, 20, 50, 100],
                        help="Matched PCA and latent dimensions (default: 10 20 50 100).")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    parser.add_argument("--channels", type=int, nargs=3, default=[8, 16, 24])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu",
                        help="device for autoencoder training (default: cpu)")
    parser.add_argument("--output-dir", type=Path, default=REDUCTION_DIR)
    args = parser.parse_args()
    if min(args.dimensions) < 2:
        parser.error("each dimension must be at least 2 for the projection plots")
    if min(args.epochs, args.patience, args.batch_size, args.threads, *args.channels) < 1:
        parser.error("epochs, patience, batch size, threads, and channels must be positive")
    if not np.isfinite([args.learning_rate, args.weight_decay]).all() or (
        args.learning_rate <= 0 or args.weight_decay < 0
    ):
        parser.error("learning rate must be positive and weight decay must be nonnegative")
    return args


if __name__ == "__main__":
    args = parse_args()
    with threadpool_limits(limits=args.threads, user_api="blas"):
        run(args)
