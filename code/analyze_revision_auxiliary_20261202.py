"""Prespecified E01/E02 paired statistics from independently validated saved results."""
from pathlib import Path
import tarfile

import numpy as np
import pandas as pd

from run_revision_archive_20261202 import corrected, holm, now, sha
from revision_exact_core_20261202 import read, write

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "code/results"
OUTPUT = RESULTS / "cmc_revision_auxiliary_statistics_20261202"
DATASETS = ["german_numeric", "south_german", "hmeq", "taiwan"]
SEEDS = list(range(10, 101, 10))


def ordered(frame, **filters):
    for key, value in filters.items():
        frame = frame[frame[key] == value]
    assert len(frame) == 10 and sorted(frame.seed) == SEEDS
    return frame.set_index("seed").loc[SEEDS, "cost"].to_numpy(dtype=float)


def pair(identifier, dataset, family, left, right, derived=False):
    difference = left - right
    row = dict(comparison_id=identifier, dataset=dataset, family=family, family_size=int(family.rsplit("Holm", 1)[1]),
               left_mean=float(left.mean()), right_mean=float(right.mean()), **corrected(difference), n_seeds=10,
               ratio_of_mean_cost_improvement=None if derived or left.mean() == 0 else float(difference.mean() / left.mean()),
               mean_seed_cost_improvement=None if derived or np.any(left == 0) else float(np.mean(difference / left)),
               derived_gain_difference=derived)
    seeds = [dict(comparison_id=identifier, dataset=dataset, seed=s, left_cost=a, right_cost=b, difference=d)
             for s, a, b, d in zip(SEEDS, left, right, difference)]
    return row, seeds


def collect():
    native = pd.read_csv(RESULTS / "cmc_revision_native_rbf_20261202/selected_seed_metrics.csv")
    bandwidth = pd.read_csv(RESULTS / "cmc_revision_append_bandwidth_20261202/selected_seed_metrics.csv")
    old = pd.read_csv(RESULTS / "cmc_revision_archive_20261202/existing_error_seed_metrics.csv")
    teacher = pd.read_csv(RESULTS / "cmc_revision_archive_20261202/matched_teacher_seed_metrics.csv")
    rows, seed_rows = [], []
    def add(*args, **kwargs):
        row, seeds = pair(*args, **kwargs)
        rows.append(row)
        seed_rows.extend(seeds)
    for dataset in DATASETS:
        raw = ordered(native, dataset=dataset, representation="original")
        comparators = [("new_PCA7", ordered(native, dataset=dataset, representation="pca7_angles"))]
        for kernel in ["RBF-SVM", "QSVC"]:
            comparators.append(("legacy_" + kernel + "_baseline", ordered(old, dataset=dataset, kernel=kernel, method="baseline", arm="normal", role="baseline")))
            for method in ["gbdt_soft_gate", "gbdt_rank_append"]:
                comparators.append(("legacy_" + kernel + "_" + method, ordered(old, dataset=dataset, kernel=kernel, method=method, arm="normal", role="proposed")))
        comparators.append(("matched_XGB160", ordered(teacher, dataset=dataset, policy="primary")))
        assert len(comparators) == 8
        for name, scores in comparators:
            add(f"E01:{dataset}:{name}_minus_original_RBF", dataset, "E01_native_RBF_Holm32", scores, raw)
        z7 = ordered(bandwidth, dataset=dataset, normalization="reference7", role="baseline")
        z8 = ordered(bandwidth, dataset=dataset, normalization="augmented8", role="baseline")
        p7 = ordered(bandwidth, dataset=dataset, normalization="reference7", role="proposed")
        p8 = ordered(bandwidth, dataset=dataset, normalization="augmented8", role="proposed")
        for name, left, right, derived in [("zero7_minus_zero8", z7, z8, False), ("positive7_minus_positive8", p7, p8, False),
               ("zero7_minus_positive7", z7, p7, False), ("zero8_minus_positive8", z8, p8, False),
               ("gain7_minus_gain8", z7 - p7, z8 - p8, True)]:
            add(f"E02:{dataset}:{name}", dataset, "E02_append_bandwidth_Holm20", left, right, derived)
    frame = pd.DataFrame(rows)
    for family, group in frame.groupby("family", sort=False):
        expected = int(group.family_size.iloc[0])
        assert len(group) == expected
        frame.loc[group.index, "adjusted_p"] = holm(group.raw_p)
    return frame, pd.DataFrame(seed_rows), native, bandwidth


def main():
    assert not OUTPUT.exists()
    inputs = []
    for run in ["cmc_revision_native_rbf_20261202", "cmc_revision_append_bandwidth_20261202"]:
        root = RESULTS / run
        assert read(root / "metadata.json")["status"] == "completed" and read(root / "validation_receipt.json")["status"] == "passed"
        inputs.extend(root / name for name in ["metadata.json", "validation_receipt.json", "selected_seed_metrics.csv"])
    archive = RESULTS / "cmc_revision_archive_20261202"
    assert read(archive / "independent_validation_receipt.json")["status"] == "passed"
    inputs.extend(archive / name for name in ["existing_error_seed_metrics.csv", "matched_teacher_seed_metrics.csv", "independent_validation_receipt.json"])
    inputs += [ROOT / "code/run_revision_archive_20261202.py", ROOT / "code/revision_exact_core_20261202.py"]
    bindings = {str(p.relative_to(ROOT)): sha(p) for p in inputs}
    OUTPUT.mkdir()
    write(OUTPUT / "started.json", dict(utc=now(), source_sha256=sha(Path(__file__)), inputs=bindings, new_fits=0), True)
    with tarfile.open(OUTPUT / "source_snapshot.tar.gz", "w:gz") as bundle:
        bundle.add(Path(__file__), arcname="code/" + Path(__file__).name)
    frame, seeds, native, bandwidth = collect()
    assert len(frame) == 52 and len(seeds) == 520
    frame.to_csv(OUTPUT / "paired_statistics.csv", index=False)
    seeds.to_csv(OUTPUT / "paired_seed_differences.csv", index=False)
    summaries = []
    for campaign, data, keys in [("E01", native, ["dataset", "representation"]), ("E02", bandwidth, ["dataset", "normalization", "role"])]:
        for key, group in data.groupby(keys, sort=False):
            assert len(group) == 10
            row = dict(campaign=campaign, **dict(zip(keys, key)))
            for metric in ["cost", "cost_per_customer", "fn", "fp", "recall", "f1", "balanced_accuracy"]:
                row[metric + "_mean"], row[metric + "_sd"] = group[metric].mean(), group[metric].std(ddof=1)
            summaries.append(row)
    pd.DataFrame(summaries).to_csv(OUTPUT / "metric_summary.csv", index=False)
    replay, replay_seeds, _, _ = collect()
    pd.testing.assert_frame_equal(frame, replay)
    pd.testing.assert_frame_equal(seeds, replay_seeds)
    for _, group in seeds.groupby("comparison_id"):
        d = group.left_cost.to_numpy() - group.right_cost.to_numpy()
        np.testing.assert_array_equal(d, group.difference)
        stat = frame[frame.comparison_id == group.comparison_id.iloc[0]].iloc[0]
        for key, value in corrected(d).items():
            assert np.isclose(stat[key], value, equal_nan=True)
    assert all(sha(ROOT / n) == h for n, h in bindings.items())
    write(OUTPUT / "verification_receipt.json", dict(status="passed", utc=now(), paired_comparisons=52, seed_pairs=520,
          families=dict(E01_native_RBF_Holm32=32, E02_append_bandwidth_Holm20=20), inputs_unchanged=True, new_fits=0), True)
    print("passed:32native-RBF and20bandwidth contrasts,520seed pairs")


if __name__ == "__main__":
    main()
