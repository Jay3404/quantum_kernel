"""Enumerate every prespecified exact-selection contrast, without fitting or reselection."""
from pathlib import Path
import tarfile

import numpy as np
import pandas as pd

from revision_exact_core_20261202 import read, write
from run_revision_archive_20261202 import corrected, holm, now, sha
from analyze_revision_auxiliary_20261202 import pair

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "code/results"
RUN = RESULTS / "cmc_revision_full_exact_20261202"
OUTPUT = RESULTS / "cmc_revision_exact_statistics_20261202"
SEEDS = list(range(10, 101, 10))


def collect(metadata, frame):
    groups, config = metadata["groups"], metadata["protocol"]
    rows, seeds = [], []
    def indices(**filters):
        return [i for i, job in enumerate(groups) if all(job[k] == v for k, v in filters.items())]
    def scores(role="selected", context=False, **filters):
        selected = indices(**filters)
        data = frame[(frame.role == role) & frame["context_job" if context else "job_index"].isin(selected) & (frame.rho == 5)]
        assert len(data) and sorted(data.seed.unique()) == SEEDS
        count = data.groupby("seed").size()
        assert count.nunique() == 1 and count.iloc[0] in [1, 3]
        if count.iloc[0] == 3:
            assert data.draw.nunique() == 3
        return data.groupby("seed", sort=True).cost.mean().loc[SEEDS].to_numpy()
    def add(dataset, kernel, method, question, name, left, right, family, derived=False):
        identifier = ":".join([family, dataset, kernel, method, name])
        row, paired = pair(identifier, dataset, family, left, right, derived)
        rows.append(dict(**row, kernel=kernel, method=method, question=question, contrast=name))
        seeds.extend(paired)
    primary, sensitivity = "ExactPrimary_Holm176", "ExactSensitivity_Holm100"
    for dataset in config["datasets"]:
        for kernel in config["kernels"]:
            for method in config["methods"]:
                cell = dict(kind="kernel", dataset=dataset, kernel=kernel, method=method, teacher="gbdt", arm="actual", normalization="reference7")
                actual = scores(**cell)
                baseline = scores(kind="kernel", dataset=dataset, kernel=kernel, method="baseline", normalization="reference7")
                matched = scores("matched_backbone", True, **cell)
                shuffled = scores(**{**cell, "arm": "shuffled"})
                shuffled_matched = scores("matched_shuffled", True, **cell)
                for name, left in [("independent_baseline_minus_actual", baseline), ("matched_backbone_minus_actual", matched),
                                   ("independent_shuffled_minus_actual", shuffled), ("matched_shuffled_minus_actual", shuffled_matched)]:
                    add(dataset, kernel, method, "information_utility", name, left, actual, primary)
                if dataset in config["large_datasets"] and method == "ra":
                    random = scores(**{**cell, "teacher": "random", "arm": "random"})
                    random_matched = scores("matched_random", True, **cell)
                    for name, left in [("independent_random_minus_actual", random), ("matched_random_minus_actual", random_matched)]:
                        add(dataset, kernel, method, "information_utility", name, left, actual, primary)
                form = "sg" if method == "sg" else ("qra" if kernel == "QSVC" else "rra")
                risk_only = scores(kind="risk_only", dataset=dataset, method=form, teacher="gbdt")
                reference = dict(kind="reference", dataset=dataset)
                fusion = [("tuned_risk_only", risk_only)]
                for role in ["XGB160", "RF-original", "XGB-original", "RBF-original", "best10"]:
                    fusion.append((role, scores(role, **reference)))
                assert len(fusion) == 6
                for name, left in fusion:
                    add(dataset, kernel, method, "fusion_value", name + "_minus_actual", left, actual, primary)
                restricted = scores("restricted9", **cell)
                for name, left, right in [("baseline9_minus_restricted9", baseline, restricted), ("restricted9_minus_full180", restricted, actual),
                                          ("risk_only_minus_restricted9", risk_only, restricted)]:
                    add(dataset, kernel, method, "restricted_search", name, left, right, sensitivity)
                if dataset in config["large_datasets"]:
                    lr = scores(**{**cell, "teacher": "raw_lr"})
                    lr_only = scores(kind="risk_only", dataset=dataset, method=form, teacher="raw_lr")
                    lr_standalone = scores("LR-original", **reference)
                    for name, left, right, derived in [("baseline_minus_LRfull", baseline, lr, False),
                            ("LRrisk_only_minus_LRfull", lr_only, lr, False), ("LRstandalone_minus_LRfull", lr_standalone, lr, False),
                            ("XGBgain_minus_LRgain", baseline - actual, baseline - lr, True)]:
                        add(dataset, kernel, method, "risk_estimator", name, left, right, sensitivity, derived)
        for method in config["methods"]:
            gain = {}
            for kernel in config["kernels"]:
                baseline = scores(kind="kernel", dataset=dataset, kernel=kernel, method="baseline", normalization="reference7")
                actual = scores(kind="kernel", dataset=dataset, kernel=kernel, method=method, teacher="gbdt", arm="actual", normalization="reference7")
                gain[kernel] = baseline - actual
            add(dataset, "QSVC-minus-RBF", method, "information_utility", "difference_of_gains_from_separately_selected_baselines",
                gain["QSVC"], gain["RBF-SVM"], primary, True)
        z7 = scores(kind="kernel", dataset=dataset, kernel="RBF-SVM", method="baseline", normalization="reference7")
        z8 = scores(kind="kernel", dataset=dataset, kernel="RBF-SVM", method="baseline", normalization="augmented8")
        p7 = scores(kind="kernel", dataset=dataset, kernel="RBF-SVM", method="ra", teacher="gbdt", arm="actual", normalization="reference7")
        p8 = scores(kind="kernel", dataset=dataset, kernel="RBF-SVM", method="ra", teacher="gbdt", arm="actual", normalization="augmented8")
        for name, left, right, derived in [("zero7_minus_zero8", z7, z8, False), ("positive7_minus_positive8", p7, p8, False),
                ("zero7_minus_positive7", z7, p7, False), ("zero8_minus_positive8", z8, p8, False), ("gain7_minus_gain8", z7 - p7, z8 - p8, True)]:
            add(dataset, "RBF-SVM", "ra", "bandwidth_normalization", name, left, right, sensitivity, derived)
    result = pd.DataFrame(rows)
    assert not result.comparison_id.duplicated().any() and len(result) == 276
    assert result.groupby("family").size().to_dict() == {primary: 176, sensitivity: 100}
    assert result[result.family == primary].groupby("question").size().to_dict() == dict(fusion_value=96, information_utility=80)
    for family, group in result.groupby("family", sort=False):
        result.loc[group.index, "adjusted_p"] = holm(group.raw_p)
    result["adjusted_p_joint_Holm276"] = holm(result.raw_p)
    return result, pd.DataFrame(seeds)


def main():
    assert not OUTPUT.exists()
    metadata = read(RUN / "metadata.json")
    assert metadata["status"] == "completed" and read(RUN / "validation_receipt.json")["status"] == "passed"
    auxiliary = RESULTS / "cmc_revision_auxiliary_statistics_20261202"
    assert read(auxiliary / "verification_receipt.json")["status"] == "passed"
    archive = RESULTS / "cmc_revision_archive_20261202"
    paths = [RUN / n for n in ["metadata.json", "validation_receipt.json", "selection_lock.json", "selected_seed_metrics.csv"]]
    paths += [auxiliary / "paired_statistics.csv", auxiliary / "verification_receipt.json", archive / "All_archived_cost_Holm592.csv", archive / "matched_teacher_pairs_Holm16.csv"]
    sources = [Path(__file__), ROOT / "code/analyze_revision_auxiliary_20261202.py", ROOT / "code/run_revision_archive_20261202.py"]
    bindings = {str(p.relative_to(ROOT)): sha(p) for p in paths + sources}
    frame = pd.read_csv(RUN / "selected_seed_metrics.csv", keep_default_na=False)
    assert len(frame) == 4280 and set(frame.rho) == {2, 5}
    primary, paired = collect(metadata, frame)
    OUTPUT.mkdir()
    write(OUTPUT / "started.json", dict(utc=now(), input_source_sha256=bindings, new_fits=0), True)
    with tarfile.open(OUTPUT / "source_snapshot.tar.gz", "w:gz") as bundle:
        for path in sources:
            bundle.add(path, arcname=str(path.relative_to(ROOT)))
    primary.to_csv(OUTPUT / "paired_statistics.csv", index=False)
    paired.to_csv(OUTPUT / "paired_seed_differences.csv", index=False)
    old = pd.read_csv(archive / "All_archived_cost_Holm592.csv")
    teachers = pd.read_csv(archive / "matched_teacher_pairs_Holm16.csv")
    aux = pd.read_csv(auxiliary / "paired_statistics.csv")
    assert len(old) == 592 and len(teachers) == 16 and len(aux) == 52
    teachers = teachers.assign(comparison_id=[f"E03matched:{i}" for i in range(16)])
    broad = pd.concat([old, teachers, aux, primary], ignore_index=True, sort=False)
    assert len(broad) == 936 and broad.raw_p.notna().all() and not broad.comparison_id.duplicated().any()
    broad["adjusted_p_sensitivity_Holm936"] = holm(broad.raw_p)
    broad.to_csv(OUTPUT / "all_cost_sensitivity_Holm936.csv", index=False)
    summary = []
    summary_frame = frame.copy()
    for field in ["kind", "dataset", "kernel", "method", "teacher", "arm", "normalization"]:
        summary_frame["context_" + field] = [metadata["groups"][int(i)][field] for i in frame.context_job]
    keys = ["context_" + k for k in ["kind", "dataset", "kernel", "method", "teacher", "arm", "normalization"]] + ["role", "rho"]
    for key, group in summary_frame.groupby(keys, sort=False, dropna=False):
        by_seed = group.groupby("seed", sort=True)
        assert sorted(by_seed.groups) == SEEDS
        record = dict(zip(keys, key))
        record["within_seed_rows"] = by_seed.size().iloc[0]
        for metric in ["cost", "validation_cost", "cost_per_customer", "fn", "fp", "recall", "f1", "balanced_accuracy"]:
            values = by_seed[metric].mean()
            record[metric + "_mean"], record[metric + "_sd"] = values.mean(), values.std(ddof=1)
        summary.append(record)
    pd.DataFrame(summary).to_csv(OUTPUT / "metric_summary.csv", index=False)
    expected, expected_paired = collect(metadata, frame)
    pd.testing.assert_frame_equal(primary, expected)
    pd.testing.assert_frame_equal(paired, expected_paired)
    for _, group in paired.groupby("comparison_id", sort=False):
        np.testing.assert_array_equal(group.left_cost - group.right_cost, group.difference)
        row = primary[primary.comparison_id == group.comparison_id.iloc[0]].iloc[0]
        for key, value in corrected(group.difference).items():
            assert np.isclose(row[key], value, equal_nan=True)
    assert all(sha(ROOT / p) == h for p, h in bindings.items())
    write(OUTPUT / "verification_receipt.json", dict(status="passed", utc=now(), new_fits=0, paired_comparisons=276,
          seed_pairs=2760, primary_family=176, sensitivity_family=100, joint_family=276, broad_historical_family=936,
          source_input_hashes_unchanged=True, uncertainty="Individual corrected-resampled intervals are not simultaneous intervals"), True)
    print("passed: Holm176, Holm100, joint276 and historical sensitivity936")


if __name__ == "__main__":
    main()
