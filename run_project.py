"""Run every stage of the COMP 257 UMIST project."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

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
    started_at = perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu",
                        help="device for autoencoder training (default: cpu)")
    args = parser.parse_args()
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
    phases = (
        (("Prepare and split the data", "data_preparation.py", []),),
        (
            ("Explore the data and audit the splits", "data_exploration.py", []),
            ("Fit PCA and train the autoencoders", "dimensionality_reduction.py", ["--device", args.device]),
        ),
        (
            ("Run both clustering comparisons", "clustering.py",
             ["--follow-up-output-dir", output / "clustering" / "follow_up"]),
            ("Train, select, and evaluate the classifier", "classifier.py", ["--train-and-evaluate"]),
        ),
    )
    env = {**os.environ, "UMIST_OUTPUT_DIR": str(output)}

    def run_stage(label, script, arguments):
        try:
            subprocess.run(
                [python, "-u", PROJECT_DIR / "src" / script, *arguments],
                cwd=PROJECT_DIR,
                env=env,
                check=True,
            )
        except subprocess.CalledProcessError as error:
            raise SystemExit(f"Stage failed: {label} (exit {error.returncode}). Partial results: {output}")

    worker_count = 2 if (os.process_cpu_count() or 1) >= 8 else 1
    total = sum(map(len, phases))
    number = 0
    with ThreadPoolExecutor(max_workers=worker_count) as pool:
        for phase in phases:
            jobs = []
            for label, script, arguments in phase:
                number += 1
                print(f"\n[{number}/{total}] {label}", flush=True)
                jobs.append(pool.submit(run_stage, label, script, arguments))
            for job in jobs:
                job.result()

    elapsed = perf_counter() - started_at
    print(f"\nProject complete. Results: {output}")
    print(f"Final metrics: {output / 'classifier' / 'metrics.csv'}")
    print(f"Total runtime: {elapsed:.2f} seconds")


if __name__ == "__main__":
    main()
