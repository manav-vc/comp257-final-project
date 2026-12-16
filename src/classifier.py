"""Train and evaluate a PCA-based ANN for the 20 UMIST identities."""

import argparse
import csv
from copy import deepcopy
from itertools import product
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.io import loadmat
from sklearn.metrics import (
    ConfusionMatrixDisplay, confusion_matrix, f1_score, precision_recall_fscore_support,
)
from threadpoolctl import threadpool_limits
from torch import nn
from torch.utils.data import DataLoader

from dimensionality_reduction import IMAGE_SHAPE, load_fit_splits, write_csv
from project_paths import DATASET_PATH, OUTPUTS_DIR, PREPARATION_DIR, REDUCTION_DIR


OUTPUT_DIR = OUTPUTS_DIR / "classifier"
SPLITS_PATH = PREPARATION_DIR / "data_splits.npz"
PCA_PATH = REDUCTION_DIR / "pca.joblib"
PEOPLE = np.arange(1, 21)
SEED = 42
MAX_EPOCHS = 60
PATIENCE = 8


def make_model(features, dropout):
    return nn.Sequential(nn.Linear(features, 64), nn.ReLU(), nn.Dropout(dropout),
                         nn.Linear(64, len(PEOPLE)))


def load_model(checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = make_model(checkpoint["features"], checkpoint["dropout"])
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.eval(), checkpoint


def fit_trial(settings, train_scores, val_scores, train_targets, val_targets):
    width = settings["features"]
    train = train_scores[:, :width].contiguous()
    val = val_scores[:, :width].contiguous()

    # Reset both initialization and shuffle seeds so trials are comparable.
    torch.manual_seed(SEED)
    model = make_model(width, settings["dropout"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"],
                                  weight_decay=0.0001)
    loss_fn = nn.CrossEntropyLoss()
    batches = DataLoader(range(len(train)), batch_size=settings["batch_size"],
                         shuffle=True, generator=torch.Generator().manual_seed(SEED))
    history = []
    best_rank = (-1.0, float("-inf"), 0)
    best = None

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        for indices in batches:
            scores, targets = train[indices], train_targets[indices]
            optimizer.zero_grad()
            loss = loss_fn(model(scores), targets)
            loss.backward()
            optimizer.step()

        # Measure both splits with dropout off and the same epoch-end weights.
        model.eval()
        with torch.inference_mode():
            train_logits = model(train)
            val_logits = model(val)
            train_loss = loss_fn(train_logits, train_targets).item()
            val_loss = loss_fn(val_logits, val_targets).item()
            train_predictions = train_logits.argmax(dim=1)
            val_predictions = val_logits.argmax(dim=1)
            train_accuracy = (train_predictions == train_targets).double().mean().item()
            val_accuracy = (val_predictions == val_targets).double().mean().item()
        if not np.isfinite([train_loss, val_loss]).all():
            raise ValueError(f"Non-finite loss in trial {settings['trial']}, epoch {epoch}.")
        macro_f1 = f1_score(val_targets.numpy(), val_predictions.numpy(),
                            labels=PEOPLE - 1, average="macro", zero_division=0)
        history.append(dict(epoch=epoch, train_loss=train_loss, val_loss=val_loss,
                            train_accuracy=train_accuracy, val_accuracy=val_accuracy))
        rank = (macro_f1, -val_loss, -epoch)
        if rank > best_rank:
            best_rank = rank
            best = dict(settings, best_epoch=epoch, val_macro_f1=macro_f1, val_loss=val_loss,
                        model_state_dict=deepcopy(model.state_dict()))
        if epoch - best["best_epoch"] >= PATIENCE:
            break

    best["epochs_run"] = len(history)
    return best, history


def trial_rank(trial):
    return (-trial["val_macro_f1"], trial["val_loss"], trial["best_epoch"], trial["trial"])


def save_metrics(output, split, truth, predictions):
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, predictions, labels=PEOPLE, zero_division=0)
    metrics = dict(split=split, accuracy=float(np.mean(truth == predictions)),
                   macro_precision=float(precision.mean()), macro_recall=float(recall.mean()),
                   macro_f1=float(f1.mean()), images=len(truth))
    per_class = [
        dict(split=split, person=person, precision=p, recall=r, f1=f, support=n)
        for person, p, r, f, n in zip(PEOPLE, precision, recall, f1, support)
    ]
    for name, rows in (("metrics.csv", [metrics]), ("per_class.csv", per_class)):
        path = output / name
        if split == "test":
            with path.open(newline="", encoding="utf-8") as file:
                rows = [row for row in csv.DictReader(file) if row["split"] == "validation"] + rows
        write_csv(path, rows)
    print(f"{split.capitalize()}: accuracy {metrics['accuracy']:.4f}, "
          f"macro-F1 {metrics['macro_f1']:.4f}", flush=True)


def train_classifier(output):
    splits = load_fit_splits(SPLITS_PATH)
    for split, size in (("train", 395), ("val", 85)):
        labels = splits[f"y_{split}"]
        if len(labels) != size or not np.array_equal(np.unique(labels), PEOPLE):
            raise ValueError(f"Unexpected labels or image count in the {split} split.")

    pca = joblib.load(PCA_PATH)
    if pca.n_components_ < 100 or pca.n_samples_ != 395:
        raise ValueError("The classifier requires the PCA sweep fitted on the 395 training images.")
    train_scores = torch.from_numpy(pca.transform(splits["X_train"])[:, :100].astype(np.float32))
    val_scores = torch.from_numpy(pca.transform(splits["X_val"])[:, :100].astype(np.float32))
    train_targets = torch.from_numpy((splits["y_train"] - 1).astype(np.int64))
    val_targets = torch.from_numpy((splits["y_val"] - 1).astype(np.int64))

    settings = [
        dict(features=width, learning_rate=rate, batch_size=32, dropout=0.20)
        for width, rate in product((50, 100), (0.001, 0.003))
    ]
    trials = []
    histories = {}
    for trial_number in range(1, 9):
        config = settings[trial_number - 1]
        trial, history = fit_trial(dict(config, trial=trial_number), train_scores, val_scores,
                                   train_targets, val_targets)
        trials.append(trial)
        histories[trial_number] = history
        print(f"Trial {trial_number}: validation macro-F1 {trial['val_macro_f1']:.4f} "
              f"at epoch {trial['best_epoch']}", flush=True)
        if trial_number == 4:
            winner = min(trials, key=trial_rank)
            base = settings[winner["trial"] - 1]
            # Each follow-up changes one setting from the same initial winner.
            settings.extend([dict(base, batch_size=16), dict(base, batch_size=64),
                             dict(base, dropout=0.10), dict(base, dropout=0.35)])

    winner = min(trials, key=trial_rank)
    winner["people"] = PEOPLE.tolist()
    winner["seed"] = SEED
    output.mkdir(parents=True, exist_ok=True)
    torch.save(winner, output / "classifier.pt")
    write_csv(output / "label_mapping.csv", [
        dict(output_index=index, person=person) for index, person in enumerate(PEOPLE)
    ])
    write_csv(output / "tuning.csv", [
        {**{key: trial[key] for key in ("trial", "features", "learning_rate", "batch_size",
                                       "dropout", "best_epoch", "epochs_run", "val_macro_f1",
                                       "val_loss")}, "selected": trial is winner}
        for trial in trials
    ])
    history = histories[winner["trial"]]
    write_csv(output / "selected_history.csv", history)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
    for axis, metric, title in zip(axes, ("loss", "accuracy"), ("Cross-entropy loss", "Accuracy")):
        epochs = [row["epoch"] for row in history]
        axis.plot(epochs, [row[f"train_{metric}"] for row in history], label="Training")
        axis.plot(epochs, [row[f"val_{metric}"] for row in history], label="Validation")
        axis.axvline(winner["best_epoch"], color="0.4", linestyle="--", label="Selected epoch")
        axis.set(xlabel="Epoch", ylabel=title)
        axis.legend()
    fig.savefig(output / "learning_curves.png", dpi=170)
    plt.close(fig)

    model, checkpoint = load_model(output / "classifier.pt")
    with torch.inference_mode():
        indices = model(val_scores[:, :checkpoint["features"]]).argmax(dim=1).numpy()
    save_metrics(output, "validation", splits["y_val"], PEOPLE[indices])
    # A new model invalidates artifacts from an earlier test evaluation in this folder.
    for name in ("test_predictions.csv", "test_confusion_matrix.png", "test_examples.png"):
        (output / name).unlink(missing_ok=True)
    print(f"Selected trial {winner['trial']}.", flush=True)


def evaluate_test(output):
    model, checkpoint = load_model(output / "classifier.pt")
    people = np.asarray(checkpoint["people"])
    if not np.array_equal(people, PEOPLE):
        raise ValueError("The saved classifier has an unexpected label mapping.")
    with np.load(SPLITS_PATH) as splits:
        raw_cells = loadmat(DATASET_PATH)["facedat"][0]
        raw_images = np.concatenate([np.moveaxis(cell, -1, 0) for cell in raw_cells])
        raw_labels = np.repeat(people, [cell.shape[2] for cell in raw_cells])
        test_ids, truth = splits["test_indices"], splits["y_test"]
        split_ids = [splits[f"{split}_indices"] for split in ("train", "val", "test")]
        if ([len(ids) for ids in split_ids] != [395, 85, 85]
                or len(np.unique(np.concatenate(split_ids))) != 565
                or not np.array_equal(np.unique(truth), people)
                or not np.array_equal(raw_labels[test_ids], truth)):
            raise ValueError("Saved test images or labels do not match the UMIST split.")
        images = raw_images[test_ids]
        scaler = joblib.load(PREPARATION_DIR / "scaler.joblib")
        pixels = images.reshape(len(images), -1).astype(np.float32)
        standardized = scaler.transform(pd.DataFrame(pixels, columns=scaler.feature_names_in_))
        np.testing.assert_allclose(standardized, splits["X_test"], rtol=0, atol=1e-12)

    pca = joblib.load(PCA_PATH)
    scores = pca.transform(standardized)[:, :checkpoint["features"]].astype(np.float32)
    with torch.inference_mode():
        predictions = people[model(torch.from_numpy(scores)).argmax(dim=1).numpy()]
    save_metrics(output, "test", truth, predictions)
    write_csv(output / "test_predictions.csv", [
        dict(source_index=source, true_person=actual, predicted_person=predicted)
        for source, actual, predicted in zip(test_ids, truth, predictions)
    ])

    fig, axis = plt.subplots(figsize=(7, 6), layout="constrained")
    matrix = confusion_matrix(truth, predictions, labels=people)
    display = ConfusionMatrixDisplay(matrix, display_labels=people)
    display.plot(ax=axis, colorbar=False, cmap="Blues", include_values=False)
    for actual, predicted in zip(*np.nonzero(matrix)):
        count = int(matrix[actual, predicted])
        axis.text(predicted, actual, str(count), ha="center", va="center", fontsize=7,
                  color="white" if count > matrix.max() / 2 else "black")
    axis.set(xlabel="Predicted person", ylabel="True person")
    fig.savefig(output / "test_confusion_matrix.png", dpi=180)
    plt.close(fig)

    incorrect = np.flatnonzero(truth != predictions)
    correct = np.flatnonzero(truth == predictions)
    # Leave up to half the grid for errors, then fill any spare cells.
    errors_shown = min(len(incorrect), max(4, 8 - len(correct)))
    examples = np.concatenate([incorrect[:errors_shown], correct[:8 - errors_shown]])
    fig, axes = plt.subplots(2, 4, figsize=(8, 4.4), layout="constrained")
    for axis, index in zip(axes.flat, examples):
        axis.imshow(images[index].reshape(IMAGE_SHAPE), cmap="gray", vmin=0, vmax=255)
        axis.set_title(f"True {truth[index]} | Predicted {predictions[index]}", fontsize=9,
                       color="black" if truth[index] == predictions[index] else "firebrick")
        axis.axis("off")
    fig.savefig(output / "test_examples.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--evaluate-test", action="store_true",
                      help="evaluate the saved classifier on the reserved test split")
    mode.add_argument("--train-and-evaluate", action="store_true",
                      help="train and select the classifier, then evaluate it on the reserved test split")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        if not args.evaluate_test:
            train_classifier(args.output_dir)
        if args.evaluate_test or args.train_and_evaluate:
            evaluate_test(args.output_dir)
        else:
            print("Run with --evaluate-test for the final score.", flush=True)
