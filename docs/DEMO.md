# Group 4 UMIST demo

Open the [project report](../report/PROJECT_REPORT.pdf) and set up the
[Python environment](../README.md#run-the-full-project) before presenting.
Divide the sections among the group so everyone presents a part and can
explain how it connects to the next stage.

## Data preparation and exploration

- Show how `data_preparation.py` loads the MATLAB file, keeps each image's
  original index, and assigns its person label. Open the
  [labeled sample faces](../outputs/data_preparation/sample_faces.png) and the
  [pose examples](../outputs/data_exploration/people_01_05.png) for people 1 to 5.
- Show the [split distribution](../outputs/data_preparation/split_distribution.png).
  Removing 10 exact duplicates left 565 images. The stratified split has 395
  training, 85 validation, and 85 test images, with all 20 people in each set.
  The scaler learned its means and standard deviations from training pixels.

## PCA and autoencoder

- Open the [explained-variance plot](../outputs/dimensionality_reduction/explained_variance.png)
  and [50-feature reconstructions](../outputs/dimensionality_reduction/reconstructions_050.png).
  PCA learns linear combinations of pixels. The autoencoder learns a nonlinear
  representation by reconstructing the input images.
- At 50 features, the autoencoder had lower validation reconstruction error
  (14.45 versus 15.54 pixel RMSE). PCA retained 94.6% of training variance at
  100 features. Clustering and recognition measure different outcomes from
  reconstruction.

## Clustering

- Show the [validation cluster plot](../outputs/clustering/initial/validation_clusters.png)
  and [cluster-by-person counts](../outputs/clustering/initial/validation_composition.png).
  K-means learns centers. Ward linkage builds a tree by merging groups. For
  validation, we assign each image to its nearest training cluster center.
- Explain that person labels were used afterward to measure agreement. PCA
  with Ward linkage reached an adjusted Rand index of 0.401, close to 0.403
  on standardized pixels. In the [K-means follow-up](clustering.md#going-past-30-k-means),
  both validation silhouette and adjusted Rand index were lower at 35 and 40
  than at 30 for each input representation.

## Classifier and live prediction

- Show the report's architecture table and the
  [learning curves](../outputs/classifier/learning_curves.png). The selected
  network uses 100 PCA features, a 64-unit ReLU layer, dropout, and 20 output
  scores. Validation macro F1 and loss guided checkpoint selection.
- Run the saved classifier evaluation below.
  Open `test_confusion_matrix.png` and `test_examples.png` in the printed folder.
  Expect 83 correct predictions out of 85. The errors are Person 2 predicted as
  Person 3 and Person 15 predicted as Person 17.
- Explain that the test set is made up of held-out views of the same 20 people.
  A split with more distinct poses would help measure how recognition changes
  on less similar views. If the live run is interrupted, show the
  [saved test examples](../outputs/classifier/test_examples.png) and [metrics](../outputs/classifier/metrics.csv).

## Evaluate the saved classifier

After the project packages are installed, use these PowerShell commands from
the project root to regenerate predictions and plots in a scratch folder.

```powershell
$python = "python"
if (Test-Path -LiteralPath ".venv/Scripts/python.exe") {
    $python = ".venv/Scripts/python.exe"
}
$demoOutput = Join-Path ([System.IO.Path]::GetTempPath()) ("umist-evaluation-" + [guid]::NewGuid())
Copy-Item -LiteralPath outputs/classifier -Destination $demoOutput -Recurse
& $python src/classifier.py --evaluate-test --output-dir $demoOutput
$demoOutput
```
