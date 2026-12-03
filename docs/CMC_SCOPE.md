# CMC Repository Scope

This repository supports the CMC study on risk-conditioned kernel learning for
cost-sensitive credit classification. It does not publish the other research
projects or manuscript drafts present in the author's working directory.

## Actual Training

`python -m reproduction all --profile full` runs preparation, fitting,
validation-only selection, test evaluation, saved-model validation, statistics
and geometry analysis. The `train` stage performs new SVC and tree-model fits;
the preparation stage fits new OOF and full-training risk estimators. Neither
stage reads published outcome CSVs or requires pretrained models.

The maintained CMC command accepts exactly these four representations:
German Numeric, South German, HMEQ and Taiwan. Its primary constructions are
XGB Soft Gate and Rank Append, with the specified classical references,
Risk-only, shuffled/random controls, alternate LR teacher and sensitivities.

## File Roles

| Location | Role in the CMC study | Fits models? |
| --- | --- | --- |
| `reproduction/prepare.py` | Fresh preprocessing, calibrated LR and XGB risk estimation with OOF training scores | Yes |
| `reproduction/train.py` | Full-row exact SVC candidates, Risk-only and classical references | Yes |
| `reproduction/evaluate.py` | Locked-model test evaluation and saved-model validation | No |
| `reproduction/report.py` | Statistics and matched-kernel geometry from a newly fitted run | No |
| `analysis/` | Replay and plots of supplied aggregate results | No |
| `results/` | CMC seed-level and aggregate results | No |
| `code/` | Recorded CMC implementations and their transitive historical dependencies | Depends on the runner |

Older CMC PCA9, calibration and ablation files are retained for the submitted
study's lineage. Frozen helper modules may contain unused loader branches;
these do not add datasets to the maintained four-representation CMC command.
They are kept unchanged to preserve source provenance and dependency behavior.

## Training Verification

GitHub Actions first checks the published statistics and numerical contracts.
It then moves the supplied `results/` directory out of the checkout and runs
the complete raw-data smoke workflow. Thus its successful fit/evaluation
cannot be a replay of the supplied result CSVs. The smoke run verifies new
teacher and student fits; the separately documented full profile retains the
study's complete candidate grid.

Raw source downloads and generated transforms, checkpoints, model files,
customer scores and predictions are created locally and ignored by Git.
The public repository contains the code needed to generate them, not private
server access or author manuscript files.
