# 4. Clustering and feature analysis

We compared K-means and hierarchical clustering on standardized pixels, PCA
scores, and convolutional autoencoder codes. The unreduced pixels give us a
baseline for measuring the effect of reducing 10,304 features to 50.

## Run

From the project directory, after generating the data preparation and
[dimensionality reduction](dimensionality_reduction.md) outputs:

```bash
python clustering.py
```

The default uses `outputs/dimensionality_reduction_sweep/features_050.npz`.
To use a standalone 50-feature run, pass its directory with `--features-dir`.
To check a different width from the sweep without overwriting the default run:

```bash
python clustering.py --dimension 100 --output-dir outputs/clustering_100
```

## Method and tuning

- Both algorithms use Euclidean geometry. No additional standardization or
  whitening is applied to PCA scores or autoencoder codes; their original
  feature scales are part of the comparison.
- **K-means** uses k-means++ initialization with 20 starts and seed 42.
  It fits centroids on 395 training images and assigns each validation
  image to its nearest centroid.
- **Hierarchical clustering** builds a separate training tree for Ward and
  average linkage. Ward merges clusters to minimize the increase in
  within-cluster variance. Average linkage compares the average pairwise
  distance between the clusters' members. To assign new images, we take
  the mean of each cluster at the chosen cut and use its nearest centroid.
  This is an out-of-sample rule, not a second hierarchical fit.
- We considered 10, 15, 20, 25, and 30 clusters. Twenty is a reference because
  there are 20 people, not an assumption that each person forms one cluster.
  We chose the count, and linkage where applicable, by validation silhouette
  for each method and input representation. A tie favors fewer clusters.
  Silhouette measures cohesion and separation in the feature space used
  for that run. Comparing silhouette across different feature spaces should
  not be interpreted as comparing person recognition.
- Person labels were used only after assignments were made. We report purity
  (weighted fraction assigned to the most frequent person in each cluster),
  adjusted Rand index (ARI), and normalized mutual information (NMI).
  Purity can increase with many small clusters; ARI adjusts for chance and
  reflects both mixing people and splitting a person across clusters.
  The test set was not loaded.

## Validation results

We compared 45 settings. The table shows the six configurations selected by
validation silhouette. Several selected cuts hit 30, the upper end of our
search, so 30 should not be read as the optimal number of clusters. Ward
was selected over average linkage in all three representations.

| Representation | Method | Chosen `k` | Occupied on validation | Silhouette | Purity | ARI | NMI |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Standardized pixels | K-means | 30 | 26 | 0.163 | 71.8% | 0.394 | 0.791 |
| Standardized pixels | Ward | 30 | 28 | 0.157 | 72.9% | 0.403 | 0.802 |
| PCA (50) | K-means | 30 | 29 | 0.238 | 74.1% | 0.385 | 0.798 |
| PCA (50) | Ward | 30 | 30 | 0.216 | 75.3% | 0.401 | 0.811 |
| Autoencoder (50) | K-means | 30 | 29 | 0.236 | 69.4% | 0.341 | 0.777 |
| Autoencoder (50) | Ward | 25 | 25 | 0.205 | 68.2% | 0.391 | 0.787 |

**PCA was the stronger reduced representation in this run.** At the same
30-cluster cut, PCA + Ward nearly matched unreduced pixels + Ward on
identity agreement (ARI 0.401 vs. 0.403), with higher purity and fewer
features. For 30-cluster K-means, the measured clustering fit went from
16.66 seconds on pixels to 0.34 seconds on PCA scores on the same CPU,
excluding the cost of learning the reduced representation. The
autoencoder's lower 50-feature reconstruction error did not translate
into better identity agreement.

Purity is not recognition accuracy. In the
[PCA + Ward composition table](outputs/clustering/pca_hierarchical_val_composition.csv),
cluster 4 contained five images of person 20 and two of person 7, while
person 19's seven images were split across clusters 6, 7, and 28. Overall,
10 of 30 occupied clusters mixed people, and 18 of 20 people appeared in
more than one cluster. Pose, lighting, and other changes in appearance
can affect Euclidean distance, but this run did not isolate which caused
the splits. Class imbalance and only 85 validation images also make the
small ARI differences uncertain. The validation set was used to tune the
settings, so these are comparisons on that split, not final test estimates.

## Outputs

The default output directory is `outputs/clustering/`.

| Output | Contents |
| --- | --- |
| `tuning.csv`, `selected.csv`, `settings.json` | Candidate settings, validation metrics, fit time, and run settings. Hierarchical timings include the shared distance and tree computations. |
| `validation_clusters.png` | The same validation images and training-fitted pixel-PCA display axes in every panel. Cluster IDs are local to each panel; the plotted 2D coordinates were not used to fit the clusters. |
| `validation_composition.png` | Number of validation images per cluster and person. Empty rows are training clusters that received no validation assignments. |
| `*_composition.csv`, `*_assignments.csv` | Per-cluster sizes, most frequent people (all listed for ties), person counts, and source IDs for training and validation. |
| `training_dendrograms.png` | Top merges of the selected hierarchy for each representation. |
| `models.joblib` | Selected K-means models and hierarchical centroid mappings. Use features in the same representation and width as when training. |

Reloading the six selected models reproduced their saved validation
assignments. Source IDs, person labels, and composition totals were also
checked against the original splits.
