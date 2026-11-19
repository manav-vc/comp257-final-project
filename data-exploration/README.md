# Dataset exploration

Additional analysis of the UMIST face dataset.

## Explorations

- [Pose variation](pose-variation/README.md): compare multiple training images per person to examine changes in facial view and appearance.
- [Brightness and contrast](brightness-contrast/README.md): measure image intensity variation and inspect relatively dark, bright, low-contrast, and high-contrast training examples.
- [Near-duplicates](near-duplicates/README.md): inspect similar training-image pairs and numerically audit cross-split similarity and overlap.
- [Pixel variability](pixel-variability/README.md): examine mean faces, pixel variability, and within-person versus between-person variation.
- [Reduced feature space](reduced-feature-space/README.md): explore training-fitted PCA, explained variance, identity overlap, and projection extremes.

Each exploration folder contains `script.py`, a `results/` directory, and a `README.md` explaining its findings and how to run it.
