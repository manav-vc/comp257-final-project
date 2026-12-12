"""Paths shared by the UMIST project stages."""

import os
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_DIR / "data" / "umist_cropped.mat"
OUTPUTS_DIR = Path(os.environ.get("UMIST_OUTPUT_DIR", PROJECT_DIR / "outputs")).resolve()
PREPARATION_DIR = OUTPUTS_DIR / "data_preparation"
REDUCTION_DIR = OUTPUTS_DIR / "dimensionality_reduction"
