# COMP 257 UMIST Project

Group 4 compared PCA and a convolutional autoencoder, tested K-means and
hierarchical clustering, and trained a neural network to recognize the 20
people in UMIST. The selected classifier correctly labeled 83 of 85 test
images (97.6% accuracy and 97.2% macro F1).

[Final report](report/PROJECT_REPORT.pdf) · [Group demonstration](docs/DEMO.md)

## Run the full project

Extract the ZIP and open a terminal in `Group4_comp257Project`. Run with
Python 3.13.

```sh
python run_project.py
```

The runner installs the pinned packages in `.venv` if needed. That first
setup requires internet access. It then prepares the splits, runs EDA, fits
PCA and the autoencoders, performs both clustering sweeps, trains the
classifier, and evaluates it on the test split.

Each run prints its results folder under `runs/`. Open `classifier/metrics.csv`
inside that folder for the validation and test scores.

## Project files

| Path | Contents |
| --- | --- |
| [`src/`](src/) | Python scripts for all five stages |
| [`data/`](data/) | Original `umist_cropped.mat` dataset |
| [`outputs/`](outputs/) | Saved models, figures, and results used in the report |
| [`report/`](report/) | Final report in PDF and Word formats |
| [`docs/`](docs/) | Demo and analysis notes |

| Stage | Submitted results |
| --- | --- |
| Preparation | [Splits, scaler, and distribution plots](outputs/data_preparation/) |
| EDA | [Analysis](docs/data_exploration.md) and [figures and tables](outputs/data_exploration/) |
| Dimensionality reduction | [Method comparison](docs/dimensionality_reduction.md) and [models and figures](outputs/dimensionality_reduction/) |
| Clustering | [Method comparison](docs/clustering.md), [initial sweep](outputs/clustering/initial/), and [30/35/40 follow-up](outputs/clustering/follow_up/) |
| Classification | [Checkpoint, learning curves, and test predictions](outputs/classifier/) |
