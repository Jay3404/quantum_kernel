# End-to-End Reproduction

## Scope

`python -m reproduction` starts from downloaded benchmark files, not internal
prepared inputs or previously fitted teacher/student models. Data/output paths
are supplied by the user. No SSH, server account or private archive is needed.
Recorded mathematical primitives and preprocessing are reused without changing
the frozen scientific sources. Historical runners under `code/` preserve their
deployment lineage; the portable public entry point is `reproduction/`.

The workflow covers the latest exact main models, original-feature RBF/tree
references, independent Risk-only, Shuffled/Random controls, the alternate LR
teacher, restricted search, full-grid 7D/8D bandwidth normalization, 5:1/2:1
candidate/threshold re-selection, and matched geometry/subset sensitivity.
Older PCA9, calibration, proxy-selection audits and fixed-model 10:1 analyses
retain their implementations and published results. They are not silently
rerun as new exact-selection experiments by this command.

## Installation and Acquisition

Use Linux/WSL and Python 3.10, preferably the recorded 3.10.12. Install the pinned
`environments/reproduction-cpu.txt`, or `reproduction-cuda.txt` for CUDA12 Gram
algebra. CPU mode needs no CuPy/CUDA. Aer statevectors run on CPU in both modes.
Use a separate environment for the Python3.14 lightweight aggregate replay.

```bash
python3.10 -m venv .venv-reproduce
source .venv-reproduce/bin/activate
python -m pip install -r environments/reproduction-cpu.txt
python -m reproduction download --data-dir data
```

Sources are the original distributions of
[German Numeric](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data),
[South German](https://archive.ics.uci.edu/dataset/522/south+german+credit),
[Taiwan](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients),
and the [fixed SAS HMEQ file](https://github.com/sassoftware/sas-viya-dmml-pipelines/blob/cf9f13a0ce15c8968c879e9e6dcba11deeff200b/data/hmeq.csv).
The command checks extracted-file SHA-256 against `data/checksums.json` and
records acquisition metadata. A changed existing file or changed upstream
distribution stops execution; it is not silently accepted or overwritten.

## Run

```bash
# Real German data, reduced grid and one seed: software check only.
python -m reproduction all --profile smoke --datasets german_numeric --seeds 10 \
  --data-dir data --output runs/smoke --all-candidates

# Original180positive-candidate grid, all four representations and ten seeds.
python -m reproduction all --profile full --data-dir data --output runs/exact \
  --device cpu --workers 1 --memory-limit-gib 16 --all-candidates
```

The default is `full`, not the smoke grid. Smoke uses positive lambda .5, C=1
and one geometry; its outputs are not paper results. `--datasets` and `--seeds`
can restrict the cohort while retaining the full grid. Partial runs produce
descriptive summaries only, never partial-family p-values. Random controls keep
the original four-dataset indexing even when running a subset.

The complete portable run has 1,060 jobs and 149,360 student/reference fitting
calls: the recorded 149,000 plus 360 native original-feature RBF fits that the
recorded campaign reused from E01 but this workflow trains from scratch. There
are 149,040 SVC and 320 tree fits. Preprocessing and 720 top-level teacher pipeline
fits are additional; internal calibration fits belong to their LR pipelines.

A Taiwan training Gram is4,608,000,000bytes(4.2915GiB), before cross-Grams,
SVC and state arrays. The16GiB default is a conservative per-worker working
budget, not an exact observed peak. Host/cgroup available memory is checked
before dense fitting. Start with one worker; up to8single-thread workers are
supported if resources permit. Expect multiple gigabytes and hundreds of
thousands of files for the full archive. CPU/GPU times differ substantially;
there is no completion-time guarantee. GPU row batching retains every row and
column and is not a low-rank approximation.

## Explicit Stages and Safeguards

```bash
python -m reproduction init --profile full --output runs/exact --data-dir data
python -m reproduction prepare --output runs/exact
python -m reproduction train --output runs/exact --workers 1
python -m reproduction lock --output runs/exact
python -m reproduction evaluate --output runs/exact
python -m reproduction validate --output runs/exact --all-candidates
python -m reproduction summarize --output runs/exact
python -m reproduction geometry --output runs/exact
```

Device, grid, data paths and memory budget are fixed by `init`; later stages
use metadata, not fresh defaults. Sources are hash-bound. Preparation fits
fold-local OOF teachers and full-training teachers for validation/test scores.
It saves18teacher pipelines per split, feature transforms, fold memberships
and separate train/validation and sealed test files. Loading the source for
splitting necessarily reads its label column, but test labels do not enter
fitting or selection.

Every candidate and validation margin/threshold is retained. `lock` requires
all jobs and hashes their receipts; only then can `evaluate` release test
artifacts. Fitting and re-selection are forbidden afterwards. Validation
replays preprocessing, OOF/full teachers, ranks, thresholds and test outcomes
without fitting. By default it replays selected candidates; `--all-candidates`
also replays every candidate's validation predictions. Summaries require a
passed validation receipt.

Completed preparations/jobs are skipped only after hash verification. A failed
or incomplete scientific job/cache is preserved and blocks continuation; it is
not automatically retrained. Worker failure stops new admission while healthy
fits drain. Interrupted test evaluation is not silently restarted. Diagnose
the retained state and use a fresh output for a new attempt. Generated files
remain ignored by Git. Load only locally generated, verified joblib artifacts,
not untrusted pickle files.

## Outputs and Interpretation

| Output path | Contents |
| --- | --- |
| `metadata.json` | Protocol, cohort, source hashes, package versions |
| `prepared/` | Splits, folds, transforms, teacher models, OOF/full scores |
| `jobs/` | Candidate models, validation scores, thresholds and timings |
| `states/` | Hash-verified exact statevector caches |
| `selection_lock.json`, `test_release.json` | Global fit/selection barrier |
| `evaluation/`, `selected_seed_metrics.csv` | Locked-model test scores and seed counts |
| `validation_all_candidates.json` or `validation_selected.json` | Saved-model replay scope and outcome |
| `summary/` | Mean/sampleSD metrics; complete276comparisons for a full study |
| `geometry/` | Matched geometry, subset/permutation cases, descriptive correlations |

The full-run statistics retain primaryHolm176, sensitivityHolm100 and
jointHolm276. Individual95%corrected-resampled intervals use df9 and variance
multiplier .225; they are not simultaneous intervals. Controls are averaged
within seed and n stays10. No tests are added for partial families or descriptive
geometry correlations. Published Holm936 sensitivity includes historical
comparisons, not a claim that all earlier models were refitted here.

Numerical values may vary slightly across BLAS, simulator versions and CPU/GPU
algebra, especially at tied validation costs. Versions and tie-breaking rules
are part of reproduction; timestamps, compression bytes and runtimes need not
match bit-for-bit. The public adapter was checked against recorded preparation
and exact-model outputs for a full German seed. This is a software reproduction
check, not independent new-dataset validation.

## Aggregate-Only Replay

```bash
python analysis/reproduce_aggregates.py --output-dir /tmp/submitted-replay
python analysis/reproduce_revision.py --output-dir /tmp/exact-replay
```

The first preserves the submitted632comparisons, including PCA9/earlier controls.
The second checks276new comparisons,2,760seed differences,4,280metric rows and
the historical Holm936 adjustment. These commands need only the root analysis
dependencies and do not reconstruct customer scores or train models.

## Figures

Install the optional plotting dependency in either the analysis or fitting
environment. The figures contain mean/sampleSD costs and matched-backbone
geometry associations; they add no tests or causal claims.

```bash
python -m pip install -r environments/plotting.txt
# Published exact results:
python analysis/plot_revision.py --output-dir /tmp/published-figures
# Freshly reproduced results:
python analysis/plot_revision.py --input-dir runs/exact/summary \
  --geometry-csv runs/exact/geometry/matched_geometry_primary.csv \
  --output-dir runs/exact/figures
```
