"""Run every stage of the COMP 257 UMIST project."""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from src.project_paths import DATASET_PATH, PROJECT_DIR


REQUIREMENTS = PROJECT_DIR / "requirements.txt"
TORCH_VERSION = "2.11.0"
TORCH_INDEX = "https://download.pytorch.org/whl/cpu"


def packages_ready(python):
    pins = dict(
        line.split("==", 1)
        for line in REQUIREMENTS.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    )
    pins["torch"] = TORCH_VERSION
    command = (
        "import json; from importlib.metadata import distributions; "
        "print(json.dumps({d.metadata['Name'].lower(): d.version.split('+')[0] "
        "for d in distributions() if d.metadata['Name']}))"
    )
    installed = json.loads(subprocess.check_output([python, "-c", command], text=True))
    return all(installed.get(name) == version for name, version in pins.items())


def project_python():
    if packages_ready(sys.executable):
        return sys.executable

    environment = PROJECT_DIR / ".venv"
    python = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not python.is_file():
        print("Creating the project environment...", flush=True)
        subprocess.run([sys.executable, "-m", "venv", environment], check=True)

    if not packages_ready(python):
        print("Installing the project packages and CPU PyTorch...", flush=True)
        pip = [python, "-m", "pip", "--disable-pip-version-check", "install"]
        subprocess.run([*pip, "-r", REQUIREMENTS], check=True)
        subprocess.run([*pip, "--index-url", TORCH_INDEX, f"torch=={TORCH_VERSION}+cpu"], check=True)

    return python


def main():
    if not DATASET_PATH.is_file():
        raise SystemExit(f"Missing dataset: {DATASET_PATH}. Extract the entire submission ZIP and retry.")

    try:
        python = project_python()
    except (OSError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"Package setup failed. Check that Python 3.13 and internet access are available.\n{error}")

    runs = PROJECT_DIR / "runs"
    runs.mkdir(exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix="run-", dir=runs))
    print(f"Results will be written to {output}", flush=True)
    stages = [
        ("Prepare and split the data", "data_preparation.py", []),
        ("Explore the data and audit the splits", "data_exploration.py", []),
        ("Fit PCA and train the autoencoders", "dimensionality_reduction.py", []),
        ("Run the initial clustering comparison", "clustering.py", []),
        (
            "Run the 30, 35, and 40 cluster follow-up",
            "clustering.py",
            ["--counts", "30", "35", "40", "--output-dir", output / "clustering" / "follow_up"],
        ),
        ("Train and select the classifier", "classifier.py", []),
        ("Evaluate the classifier on the test split", "classifier.py", ["--evaluate-test"]),
    ]
    env = {**os.environ, "UMIST_OUTPUT_DIR": str(output)}
    for number, (label, script, arguments) in enumerate(stages, start=1):
        print(f"\n[{number}/{len(stages)}] {label}", flush=True)
        try:
            subprocess.run(
                [python, "-u", PROJECT_DIR / "src" / script, *arguments],
                cwd=PROJECT_DIR,
                env=env,
                check=True,
            )
        except subprocess.CalledProcessError as error:
            raise SystemExit(f"Stage failed: {label} (exit {error.returncode}). Partial results: {output}")

    print(f"\nProject complete. Results: {output}")
    print(f"Final metrics: {output / 'classifier' / 'metrics.csv'}")


if __name__ == "__main__":
    main()
