# COMP 257 UMIST Project

Group 4 compared two ways to reduce the size of face images, tested K-means
and hierarchical clustering, and trained a neural network to recognize the 20
people in UMIST. The selected classifier correctly labeled 83 of 85 test
images (97.6% accuracy and 97.2% macro F1).

Start with the [project report](PROJECT_REPORT.pdf) or the [group demo guide](DEMO.md).

## Set up the environment

Open PowerShell in the folder containing `umist_cropped.mat`. The results were
generated with Python 3.13.2 and the CPU build of PyTorch 2.11.0.

```powershell
py -3.13 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -r requirements.txt
& $python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.11.0+cpu"
```

## Evaluate the saved classifier

Copy the checkpoint and its validation CSVs to a scratch folder and run the test
evaluation there. This is the quickest way to reproduce the predictions.

```powershell
$demoOutput = Join-Path ([System.IO.Path]::GetTempPath()) ("umist-evaluation-" + [guid]::NewGuid())
Copy-Item -LiteralPath outputs/classifier -Destination $demoOutput -Recurse
& $python classifier.py --evaluate-test --output-dir $demoOutput
$demoOutput
```

The command loads the original test images using the saved split indices,
applies the training-fitted scaler and PCA, and runs the saved classifier. The
scratch folder contains the accuracy and macro scores in `metrics.csv`, plus
per-person metrics, predictions, a confusion matrix, and labeled examples.

## Rebuild from the dataset

Run these commands in a separate extracted copy to preserve the supplied
results. Use the same environment setup in that copy. The last command uses
the checkpoint selected on validation data by the preceding training command.

```powershell
& $python data_preparation.py
& $python data-exploration/run_eda.py
& $python dimensionality_reduction.py
& $python clustering.py
& $python clustering.py --counts 30 35 40 --output-dir outputs/clustering_k35
& $python classifier.py
& $python classifier.py --evaluate-test
```

| Stage | Where to look |
| --- | --- |
| Preparation | [Saved splits, scaler, and class counts](outputs/data_preparation/) |
| Exploration | [Training image analysis and split audit](data-exploration/README.md) |
| Reduction | [PCA and autoencoder results](dimensionality_reduction.md) and [saved models and figures](outputs/dimensionality_reduction_sweep/) |
| Clustering | [Method comparison](clustering.md), [initial sweep](outputs/clustering/), and [30/35/40 follow-up](outputs/clustering_k35/) |
| Classification | [Checkpoint, label mapping, learning curves, and test results](outputs/classifier/) |

## Prepare the final upload

Keep the `Group4_comp257Project` folder name when creating the final archive.
Include the [PDF report](PROJECT_REPORT.pdf), Python scripts, dataset, saved
models, and supporting files. Each team member submits their own contribution
summary and teammate ratings through the Peer Evaluation Assignment dropbox.
