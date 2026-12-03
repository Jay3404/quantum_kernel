"""Public command line: download -> prepare -> train -> lock -> test -> results."""
import argparse
import importlib.metadata
from pathlib import Path
import platform
import sys

from .common import DATASETS, PROTOCOL, ROOT, SEEDS, core, manifest, now, read, sha, source_hashes, write


def download(data_dir, datasets):
    from download_data import acquire, SOURCES
    expected = read(ROOT / "data/checksums.json")
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / "acquisition_manifest.json"
    records = read(path) if path.exists() else {}
    for dataset in datasets:
        target = data_dir / SOURCES[dataset][2]
        if target.exists():
            if sha(target) != expected[dataset]["sha256"]:
                raise RuntimeError(f"Existing input hash differs: {target}; preserve it and use another data directory")
            print(f"verified existing {dataset}", flush=True)
        else:
            records[dataset] = acquire(dataset, data_dir, None)
            if sha(target) != expected[dataset]["sha256"]:
                raise RuntimeError(f"Downloaded {dataset} differs from the recorded source; file preserved, not used")
            print(f"downloaded and hash-verified {dataset}", flush=True)
        write(path, records)


def initialize(args):
    output = args.output.resolve()
    if output.exists():
        raise RuntimeError("Output already exists; use explicit stage commands for verified completed jobs or a fresh output")
    config = read(PROTOCOL)
    config.update(device=args.device, memory_limit_gib=args.memory_limit_gib, native_eta_grid=[.1, 1., 10.])
    groups = core.plan(config)
    groups = [j for j in groups if j["dataset"] in args.datasets and j["seed"] in args.seeds]
    if args.profile == "smoke":
        config.update(lambdas=[.5], C_grid=[1.], native_eta_grid=[1.],
                      geometries=[dict(reps=1, alpha=.5, gamma_factor=1.)])
    expected = read(ROOT / "data/checksums.json")
    for dataset in args.datasets:
        path = args.data_dir / expected[dataset]["filename"]
        if not path.exists() or sha(path) != expected[dataset]["sha256"]:
            raise RuntimeError(f"Missing or changed data: {dataset}; run the download stage first")
    output.mkdir(parents=True)
    versions = {name: importlib.metadata.version(name) for name in
                ["numpy", "scipy", "pandas", "scikit-learn", "xgboost", "qiskit", "qiskit-aer", "joblib"]}
    write(output / "metadata.json", dict(status="initialized", utc=now(), profile=args.profile,
        full_study=args.profile == "full" and args.datasets == DATASETS and args.seeds == SEEDS,
        datasets=args.datasets, seeds=args.seeds, data_dir=str(args.data_dir.resolve()), groups=groups, protocol=config,
        source_hashes=source_hashes(), python=platform.python_version(), package_versions=versions,
        lineage="Raw-data portable adapter for the recorded20261202exact-selection protocol; no archived parent models or scores required",
        test_data_read=False), True)
    print(f"initialized {len(groups)} jobs; profile={args.profile}; output={output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["download", "init", "prepare", "train", "lock", "evaluate", "summarize", "geometry", "validate", "all"])
    parser.add_argument("--output", type=Path, default=ROOT / "runs/raw_reproduction")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    parser.add_argument("--profile", choices=["full", "smoke"], default="full")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--memory-limit-gib", type=float, default=16.)
    parser.add_argument("--download", action="store_true", help="Acquire missing, hash-verified sources before initializing")
    parser.add_argument("--all-candidates", action="store_true", help="Replay every saved candidate, not only selected models")
    args = parser.parse_args()
    args.datasets = [d for d in DATASETS if d in args.datasets]
    args.seeds = sorted(set(args.seeds))
    args.output = args.output.resolve()
    if args.stage == "download" or args.download:
        download(args.data_dir, args.datasets)
    if args.stage == "download":
        return
    if args.stage in ["init", "all"]:
        initialize(args)
    else:
        manifest(args.output)
    if args.stage == "init":
        return
    stages = ["prepare", "train", "lock", "evaluate", "validate", "summarize", "geometry"] if args.stage == "all" else [args.stage]
    for stage in stages:
        if stage == "prepare":
            from .prepare import run
            run(args.output)
        elif stage == "train":
            from .train import run
            run(args.output, args.workers)
        elif stage == "lock":
            from .evaluate import lock
            lock(args.output)
        elif stage == "evaluate":
            from .evaluate import run
            run(args.output)
        elif stage == "validate":
            from .evaluate import validate
            validate(args.output, args.all_candidates)
        elif stage == "summarize":
            from .report import summarize
            summarize(args.output)
        elif stage == "geometry":
            from .report import geometry
            geometry(args.output)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"Stopped: {error}. Existing artifacts are preserved; no automatic scientific retry.", file=sys.stderr)
        raise
