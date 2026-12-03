# Risk-Conditioned Kernel Learning

This repository contains the code and results for the **CMC credit-classification
study only**. Unrelated research projects and manuscript files are not included.

Code and aggregated results for cost-sensitive credit classification with
classical RBF and simulated quantum fidelity kernels. The study separates risk
information utility, incremental kernel-fusion value, and the relationship
between kernel geometry and classification cost.

## Train CMC Models From Original Data

The public workflow downloads and verifies the benchmark sources, recreates
splits and train-only preprocessing, fits cross-fitted risk estimators, performs
full-row exact SVC searches, locks every model/threshold before testing, and
produces metrics, paired statistics and matched geometry. **No private server,
archived parent scores, pretrained models or credentials are required.**

This is a training workflow, not just a result checker:
[preparation](reproduction/prepare.py) fits preprocessing and OOF/full risk
estimators, and [training](reproduction/train.py) calls `SVC.fit`,
`RandomForestClassifier.fit` and `XGBClassifier.fit` and saves the new models.
Published result CSVs are not training inputs.

Use Python 3.10 on Linux or WSL. The recorded fitting version was 3.10.12.

```bash
git clone https://github.com/Jay3404/quantum_kernel.git
cd quantum_kernel
python3.10 -m venv .venv-reproduce
source .venv-reproduce/bin/activate
python -m pip install -r environments/reproduction-cpu.txt
python -m reproduction download --data-dir data

# Small software integration check, not a paper-result reproduction.
python -m reproduction all --profile smoke --datasets german_numeric --seeds 10 \
  --data-dir data --output runs/smoke --all-candidates

# Complete exact-selection revision; computationally expensive.
python -m reproduction all --profile full --data-dir data --output runs/exact \
  --workers 1 --device cpu --all-candidates
```

CUDA Gram construction is optional: install `environments/reproduction-cuda.txt`
instead, then use `--device cuda`. Quantum states still use exact double CPU
Aer; this is not a quantum-hardware run. The full Taiwan training Gram is
24,000 x 24,000 float64 (4.2915 GiB). Start with one worker and at least 16 GiB
available RAM. See [complete instructions](docs/END_TO_END.md) for resources,
stages, failure preservation and validation scope.

## Recalculate Published Results Without Training

This faster path needs no raw data, Qiskit or GPU. The verified analysis
environment is Python 3.14.4 with the root `requirements.txt`.

```bash
python3.14 -m venv .venv-analysis
source .venv-analysis/bin/activate
python -m pip install -r requirements.txt
python analysis/reproduce_aggregates.py --output-dir /tmp/original-statistics
python analysis/reproduce_revision.py --output-dir /tmp/exact-statistics
python analysis/reproduce_runtime_components.py --output-dir /tmp/runtime-replay
python -m unittest discover -s tests -v
```

The original replay reconstructs 632 submitted comparisons and their seven
original Holm families. The exact-revision replay reconstructs 276 comparisons
from 2,760 seed differences, Holm176/100/276 and historical Holm936 sensitivity.
These scripts check aggregate records, not customer-level predictions or fitting.
Keep this analysis environment separate from the pinned fitting environment.
The replay scripts also run in the fitting environment without replacing its
dependencies; installing the root analysis pins there is unnecessary.

## Repository Layout

| Path | Contents |
| --- | --- |
| `reproduction/` | Portable raw-data-to-results exact-selection workflow |
| `code/` | Recorded scientific implementations and historical dependencies |
| `analysis/` | Lightweight aggregate-statistics replay |
| `results/revision_exact/` | New exact-search results, controls, geometry and runtime summaries |
| Other `results/` directories | Original submitted results, unchanged |
| `data/` | Acquisition instructions and checksums; downloads are generated locally |
| `docs/` | Reproduction instructions, statistical definitions and frozen protocols |
| `environments/` | Pinned analysis, CPU fitting and optional CUDA dependencies |
| `tests/` | Numerical contracts and aggregate replay tests |

The exact revision and earlier approximate-selection results are separate
lineages. For example, earlier HMEQ QSVC baseline/Rank Append means were
216.1/140.7; the exact revision means are 206.1/138.9. Source maps identify
unchanged original records. `PUBLIC_MANIFEST.json` hashes the published files.

## Scientific Protocol

- German Numeric, South German, HMEQ and Taiwan; ten stratified 80/10/10 splits,
  seeds 10,20,...,100. The German representations are related, not independent
  source populations.
- Fold-local preprocessing and five-fold OOF training risk; calibrated LR uses
  inner three-fold sigmoid calibration with `ensemble=False`.
- Fixed XGB160 risk estimates, Soft Gate and Rank Append, independent and
  parameter-matched Shuffled/Random controls, and independent Risk-only tuning.
- Exact revision search: 20 positive lambdas x three C values x three geometries,
  with separate nine-candidate baselines. No Nyström/LinearSVC selection or
  post-selection winner refit.
- At 5:1 and 2:1, candidates and thresholds are selected by validation cost.
  Training weights/teachers stay fixed. Earlier fixed-model 2:1/10:1 threshold
  sensitivity remains separately identified.
- Alignment uses centered Grams; effective rank uses uncentered Grams. Matched
  geometry is distinguished from separately tuned classifier cost. Repeated
  controls are averaged within split; inference still uses ten pairs.

See [End-to-End Reproduction](docs/END_TO_END.md),
[CMC Repository Scope](docs/CMC_SCOPE.md),
[Result Inventory](docs/REPRODUCIBILITY.md), and
[Statistical Definitions](docs/STATISTICS.md).

## License

Project code is distributed under the [MIT License](LICENSE). Benchmark data
retain their original providers' terms and are downloaded from those sources.
