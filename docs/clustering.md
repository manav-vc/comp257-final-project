# Clustering

Group the face photos without labels, then check how well the groups match the 20 people.

## Results

| Input | Method | k | Silhouette | Purity | ARI |
| --- | --- | ---: | ---: | ---: | ---: |
| Pixels | K-means | 30 | 0.163 | 71.8% | 0.394 |
| Pixels | Ward | 30 | 0.157 | 72.9% | **0.403** |
| PCA | K-means | 30 | **0.238** | 74.1% | 0.385 |
| PCA | Ward | 30 | 0.216 | **75.3%** | 0.401 |
| Autoencoder | K-means | 30 | 0.236 | 69.4% | 0.341 |
| Autoencoder | Ward | 25 | 0.205 | 68.2% | 0.391 |

- Best overall: **Pixels + Ward** (ARI 0.403).
- PCA + Ward is nearly as good with far fewer features.
- Ward beat average linkage every time.
- Smaller k did worse: at k = 10, purity was only about 35%.

## Going past 30 (K-means)

| Input | k = 30 ARI | k = 35 ARI | k = 40 ARI |
| --- | ---: | ---: | ---: |
| Pixels | **0.394** | 0.343 | 0.334 |
| PCA | **0.385** | 0.380 | 0.370 |
| Autoencoder | **0.341** | 0.335 | 0.322 |

Of the tested counts, **k = 30** had the highest validation ARI and silhouette
for each of the three input representations.

## Limits

- k = 30 is more groups than people (20), so some people get split.
- Only 85 validation photos, so small gaps are uncertain.
- No DBSCAN, no outlier handling, no test-set score.

