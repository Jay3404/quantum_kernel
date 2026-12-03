"""Portable paths and unchanged mathematical primitives from the recorded experiment."""
import os
from pathlib import Path
import sys

for name in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[name] = "1"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import revision_exact_core_20261202 as core

read, write, sha, now = core.read, core.write, core.sha, core.now
DATASETS = ["german_numeric", "south_german", "hmeq", "taiwan"]
SEEDS = list(range(10, 101, 10))
PROTOCOL = ROOT / "docs/cmc_revision_full_exact_protocol_20261202.json"


def source_hashes():
    paths = list((ROOT / "reproduction").glob("*.py"))
    paths += list((ROOT / "code/_shared").glob("*.py"))
    paths += [ROOT / "code" / n for n in ["revision_exact_core_20261202.py", "download_data.py",
        "analyze_revision_full_exact_20261202.py", "analyze_revision_auxiliary_20261202.py", "run_revision_archive_20261202.py"]]
    paths += [PROTOCOL, ROOT / "environments/reproduction-cpu.txt", ROOT / "data/checksums.json"]
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(paths)}


def manifest(output):
    metadata = read(output / "metadata.json")
    for name, expected in metadata["source_hashes"].items():
        if sha(ROOT / name) != expected:
            raise RuntimeError(f"Source changed since initialization: {name}; preserve this run and use a new output")
    return metadata


def can_fit(output):
    if (output / "selection_lock.json").exists() or (output / "test_release.json").exists():
        raise RuntimeError("All fitting and model selection are forbidden after the global selection lock")


def case_folder(output, dataset, seed):
    return output / "prepared" / dataset / f"seed_{seed:04d}"


def arrays(output, job, test=False):
    folder = case_folder(output, job["dataset"], job["seed"])
    receipt = read(folder / "complete.json")
    for filename, digest in receipt["sha256"].items():
        if sha(folder / filename) != digest:
            raise RuntimeError(f"Prepared input changed: {folder / filename}")
    if test and not (output / "test_release.json").exists():
        raise RuntimeError("Test scores are sealed until all selections and thresholds are locked")
    import numpy as np
    with np.load(folder / ("test.npz" if test else "train_validation.npz"), allow_pickle=False) as saved:
        values = {name: saved[name] for name in saved.files}
    return values, read(folder / "audit.json")
