"""Execute new, hash-bound revision analyses without refitting any model."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys
import tarfile
import traceback

import numpy as np
import pandas as pd
import scipy
from scipy import stats
import sklearn
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "docs/cmc_revision_archive_protocol_20261202.json"


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(2 ** 20), b""):
            value.update(block)
    return value.hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def threshold(y, score, stable=False):
    y, score = np.asarray(y, dtype=int), np.asarray(score, dtype=float)
    assert len(y) == len(score) and len(y) and np.isfinite(score).all()
    assert np.isin(y, [0, 1]).all()
    order = np.argsort(-score, kind="stable")
    sorted_score = score[order]
    ends = np.r_[np.flatnonzero(sorted_score[1:] != sorted_score[:-1]), len(y) - 1]
    cuts = np.r_[np.nextafter(sorted_score[0], np.inf), sorted_score[ends]]
    fn = np.r_[y.sum(), y.sum() - np.cumsum(y[order])[ends]]
    fp = np.r_[0, np.cumsum(1 - y[order])[ends]]
    costs = 5 * fn + fp
    best = np.flatnonzero(costs == costs.min())
    index = best[0] if stable else best[np.argmin(abs(cuts[best] - 1 / 6))]
    return {"threshold": float(cuts[index]), "validation_cost": int(costs[index]),
            "validation_fn": int(fn[index]), "validation_fp": int(fp[index]),
            "validation_tied_cuts": len(best)}


def classify(y, score, cut):
    y, score = np.asarray(y), np.asarray(score)
    predicted = score >= cut
    fn, fp = int(np.sum((y == 1) & ~predicted)), int(np.sum((y == 0) & predicted))
    tp, tn = int(np.sum((y == 1) & predicted)), int(np.sum((y == 0) & ~predicted))
    recall, specificity = tp / (tp + fn), tn / (tn + fp)
    return {"cost": 5 * fn + fp, "cost_per_customer": (5 * fn + fp) / len(y),
            "fn": fn, "fp": fp, "tp": tp, "tn": tn, "n_eval": len(y),
            "recall": recall, "f1": 2 * tp / (2 * tp + fn + fp) if tp else 0.,
            "balanced_accuracy": (recall + specificity) / 2}


def corrected(values):
    x = np.asarray(values, dtype=float)
    assert x.shape == (10,) and np.isfinite(x).all()
    mu, sd = float(x.mean()), float(x.std(ddof=1))
    se = np.sqrt(.225) * sd
    half = float(stats.t.ppf(.975, 9) * se) if se else np.nan
    return {"mean_difference": mu, "sd_difference": sd,
            "ci_low": mu - half, "ci_high": mu + half,
            "raw_p": float(2 * stats.t.sf(abs(mu / se), 9)) if se else 1.,
            "wins": int(sum(x > 0)), "ties": int(sum(x == 0)), "losses": int(sum(x < 0))}


def holm(values):
    values = np.asarray(values, dtype=float)
    assert np.isfinite(values).all() and ((values >= 0) & (values <= 1)).all()
    order = np.argsort(values, kind="stable")
    output = np.empty(len(values))
    output[order] = np.minimum(1., np.maximum.accumulate(values[order] * np.arange(len(values), 0, -1)))
    return output


def probability(y, scores):
    y, scores = np.asarray(y), np.asarray(scores, dtype=float)
    assert np.isfinite(scores).all() and ((scores >= 0) & (scores <= 1)).all()
    bins = np.minimum((scores * 10).astype(int), 9)
    ece = 0.
    for index in range(10):
        selected = bins == index
        if selected.any():
            ece += selected.mean() * abs(scores[selected].mean() - y[selected].mean())
    result = {"n": len(y), "mean": float(scores.mean()), "sd": float(scores.std(ddof=1)),
              "prevalence": float(y.mean()), "auroc": float(roc_auc_score(y, scores)),
              "ap": float(average_precision_score(y, scores)),
              "brier": float(brier_score_loss(y, scores)),
              "logloss": float(log_loss(y, scores, labels=[0, 1])), "ece10": float(ece),
              "unique_fraction": len(np.unique(scores)) / len(scores)}
    for quantile in [0., .1, .25, .5, .75, .9, 1.]:
        result[f"quantile_{quantile:g}"] = float(np.quantile(scores, quantile))
    return result


def summarize(frame, groups, columns):
    return frame.groupby(groups, dropna=False)[columns].agg(["mean", "std"]).pipe(
        lambda f: f.set_axis([f"{a}_{b}" for a, b in f.columns], axis=1)).reset_index()


def execute(output):
    config = read(CONFIG)
    parent = ROOT / "code/results" / config["parent_run"]
    assert read(parent / "metadata.json")["status"] == "completed"
    assert read(parent / "validation_receipt.json")["status"] == "passed"
    assert not output.exists(), "Preserve all attempts; no automatic retry"
    inputs = {}

    def bind(path):
        path = Path(path)
        name = str(path.relative_to(ROOT))
        inputs[name] = sha(path)
        return path

    bind(CONFIG)
    bind(Path(__file__))
    bind(ROOT / "code/tests/test_revision_archive_20261202.py")
    for name, digest in read(parent / "metadata.json")["source_sha256"].items():
        assert sha(bind(ROOT / name)) == digest, name
    bind(parent / "metadata.json")
    bind(parent / "validation_receipt.json")
    prepared = {}
    for dataset in config["datasets"]:
        for seed in config["seeds"]:
            folder = parent / "full/prepared" / dataset / f"seed_{seed:04d}"
            audit = read(bind(folder / "audit.json"))
            split = read(bind(folder / "split.json"))["actual"]
            assert split == read(folder / "split.json")["outer"]
            assert not set(split["train"]) & set(split["validation"] + split["test"])
            assert not set(split["validation"]) & set(split["test"])
            assert sha(bind(folder / "inputs.npz")) == audit["input_sha256"]
            bind(folder / "oof.json")
            prepared[dataset, seed] = folder
    statistics = ROOT / "results/statistics"
    for name in ["comparison_index.csv", "paired_statistics.csv", "paired_seed_differences.csv"]:
        bind(statistics / name)
    bind(ROOT / "results/pca7/seed_metrics.csv")
    supplied = ROOT / "manuscript/submission/Supplementary_S1/evidence/cost_ratio"
    bind(supplied / "analysis_specifications.json")
    bind(supplied / "frozen_heldout_scores.npz")
    output.mkdir(parents=True)
    write(output / "protocol.json", config)
    write(output / "input_manifest.json", inputs)
    with tarfile.open(output / "source_snapshot.tar.gz", "w:gz") as snapshot:
        for path in [CONFIG, Path(__file__), ROOT / "code/tests/test_revision_archive_20261202.py"]:
            snapshot.add(path, arcname=str(path.relative_to(ROOT)))
    write(output / "started.json", {"utc": now(), "status": "running", "new_fits": 0,
          "python": sys.version, "platform": platform.platform(), "numpy": np.__version__,
          "pandas": pd.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__,
          "test_data_previously_examined": True})

    selections, variance = [], []
    for (dataset, seed), folder in prepared.items():
        with np.load(folder / "inputs.npz", allow_pickle=False) as arrays:
            y = arrays["y_tune"]
            scores = arrays["gbdt_tune"]
            primary, stable = threshold(y, scores), threshold(y, scores, True)
            selections.append({"dataset": dataset, "seed": seed,
                               "primary": primary, "rank_stable": stable})
            raw, pca = arrays["raw_train"], arrays["train"]
            centered = raw - raw.mean(axis=0)
            singular = np.linalg.svd(centered, compute_uv=False, full_matrices=False)
            mass = singular ** 2
            retained = np.sum((pca - pca.mean(axis=0)) ** 2, axis=0)
            np.testing.assert_allclose(retained, mass[:7], rtol=2e-8, atol=2e-8)
            row = {"dataset": dataset, "seed": seed, "n_train": len(raw),
                   "encoded_features": raw.shape[1], "pca7_variance_fraction": float(mass[:7].sum() / mass.sum()),
                   "pca9_variance_fraction_from_training_spectrum": float(mass[:9].sum() / mass.sum())}
            row.update({f"pc{i + 1}_variance_fraction": float(v / mass.sum()) for i, v in enumerate(mass[:9])})
            variance.append(row)
    assert len(selections) == 40
    write(output / "teacher_threshold_lock.json", {"utc": now(), "models_fitted": 0,
          "test_scores_opened_in_this_analysis": False, "test_labels_opened_in_this_analysis": False,
          "choices": selections})

    specs = read(supplied / "analysis_specifications.json")
    label_indices = {(r["dataset"], int(r["seed"])): i for i, r in enumerate(specs)
                     if r["kind"] == "kernel" and r["kernel"] == "RBF-SVM" and r["method"] == "baseline"}
    assert set(label_indices) == set(prepared)
    write(output / "archived_test_release.json", {"utc": now(), "threshold_lock_sha256": sha(output / "teacher_threshold_lock.json"),
          "frozen_score_archive_sha256": sha(supplied / "frozen_heldout_scores.npz"),
          "scope": "Previously examined archived labels and scores; no model fitting or hyperparameter selection"})
    teachers, diagnostics, distances, trivial = [], [], [], []
    with np.load(supplied / "frozen_heldout_scores.npz", allow_pickle=False) as saved:
        for selection in selections:
            dataset, seed = selection["dataset"], selection["seed"]
            prefix = f"{label_indices[dataset, seed]:04d}"
            y_test = saved[prefix + "_test_y"]
            with np.load(prepared[dataset, seed] / "inputs.npz", allow_pickle=False) as arrays:
                np.testing.assert_array_equal(arrays["y_tune"], saved[prefix + "_validation_y"])
                assert len(y_test) == len(arrays["gate"])
                for policy in ["primary", "rank_stable"]:
                    teachers.append({"dataset": dataset, "seed": seed, "policy": policy,
                                     **selection[policy], **classify(y_test, arrays["gbdt_gate"], selection[policy]["threshold"])})
                for teacher in ["gbdt", "raw_lr"]:
                    training = arrays[teacher + "_train"]
                    for part, labels in [("train", arrays["y_train"]), ("tune", arrays["y_tune"]), ("gate", y_test)]:
                        values = arrays[teacher + "_" + part]
                        diagnostics.append({"dataset": dataset, "seed": seed, "teacher": teacher,
                                            "partition": part, "fit_scope": "OOF" if part == "train" else "full_training_teacher",
                                            **probability(labels, values)})
                        if part != "train":
                            distances.append({"dataset": dataset, "seed": seed, "teacher": teacher, "comparison": part + "_versus_training_OOF",
                                              "ks_statistic_descriptive": float(stats.ks_2samp(training, values).statistic),
                                              "wasserstein_distance": float(stats.wasserstein_distance(training, values)),
                                              "mean_shift": float(values.mean() - training.mean())})
                for label, value in [("always_good", -np.inf), ("always_bad", np.inf)]:
                    trivial.append({"dataset": dataset, "seed": seed, "rule": label,
                                    **classify(y_test, np.full(len(y_test), value), 0.)})
    teachers = pd.DataFrame(teachers)
    assert len(teachers) == 80
    teachers.to_csv(output / "matched_teacher_seed_metrics.csv", index=False)
    summarize(teachers, ["dataset", "policy"], ["cost", "cost_per_customer", "fn", "fp", "recall", "f1", "balanced_accuracy"]).to_csv(output / "matched_teacher_summary.csv", index=False)
    pd.DataFrame(variance).to_csv(output / "pca_training_variance_seed.csv", index=False)
    summarize(pd.DataFrame(variance), ["dataset"], ["pca7_variance_fraction", "pca9_variance_fraction_from_training_spectrum"]).to_csv(output / "pca_training_variance_summary.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(output / "risk_score_partition_metrics.csv", index=False)
    pd.DataFrame(distances).to_csv(output / "risk_score_distribution_distances.csv", index=False)
    pd.DataFrame(trivial).to_csv(output / "trivial_rule_seed_metrics.csv", index=False)
    summarize(pd.DataFrame(trivial), ["dataset", "rule"], ["cost", "cost_per_customer", "fn", "fp", "recall", "f1", "balanced_accuracy"]).to_csv(output / "trivial_rule_summary.csv", index=False)

    existing = pd.read_csv(ROOT / "results/pca7/seed_metrics.csv")
    np.testing.assert_array_equal(existing.cost, 5 * existing.fn + existing.fp)
    existing["cost_per_customer_recomputed"] = existing.cost / (existing.fn + existing.fp + existing.tp + existing.tn)
    existing.to_csv(output / "existing_error_seed_metrics.csv", index=False)
    summarize(existing, ["dataset", "kernel", "method", "arm", "role"],
              ["cost", "cost_per_customer_recomputed", "fn", "fp", "recall", "f1", "balanced_accuracy"]).to_csv(output / "existing_error_summary.csv", index=False)
    pairing = []
    for dataset in config["datasets"]:
        teacher = teachers[teachers.dataset.eq(dataset) & teachers.policy.eq("primary")].set_index("seed")
        for kernel in ["RBF-SVM", "QSVC"]:
            for method in ["gbdt_soft_gate", "gbdt_rank_append"]:
                selected = existing[existing.dataset.eq(dataset) & existing.kernel.eq(kernel)
                                    & existing.method.eq(method) & existing.arm.eq("normal") & existing.role.eq("proposed")].set_index("seed")
                assert sorted(selected.index) == config["seeds"]
                values = teacher.loc[config["seeds"], "cost"].to_numpy() - selected.loc[config["seeds"], "cost"].to_numpy()
                pairing.append({"dataset": dataset, "kernel": kernel, "method": method,
                                "comparison": "matched160_teacher_minus_full_product", **corrected(values)})
    pairing = pd.DataFrame(pairing)
    pairing["adjusted_p_E03_matched_teacher_Holm16"] = holm(pairing.raw_p)
    pairing.to_csv(output / "matched_teacher_pairs_Holm16.csv", index=False)

    index = pd.read_csv(statistics / "comparison_index.csv")
    deltas = pd.read_csv(statistics / "paired_seed_differences.csv")
    summaries = []
    for record in index.to_dict("records"):
        group = deltas[deltas.comparison_id.eq(record["comparison_id"])].sort_values("seed")
        assert group.seed.tolist() == config["seeds"]
        result = corrected(group.delta)
        np.testing.assert_allclose(result["raw_p"], record["raw_p"], atol=1e-10, rtol=1e-7)
        np.testing.assert_allclose([result[k] for k in ["mean_difference", "ci_low", "ci_high"]],
                                   [record[k] for k in ["mean_difference", "ci_low", "ci_high"]], atol=1e-8, rtol=1e-7, equal_nan=True)
        summaries.append({**record, **result})
    summaries = pd.DataFrame(summaries)
    for family in config["cross_family_sensitivity"]:
        selected = summaries[summaries.adjustment_family.isin(family["source_families"])].copy()
        assert len(selected) == family["size"]
        selected["sensitivity_family"] = family["name"]
        selected["sensitivity_family_size"] = len(selected)
        selected["sensitivity_adjusted_p"] = holm(selected.raw_p)
        assert np.all(selected.sensitivity_adjusted_p + 1e-10 >= selected.adjusted_p)
        selected.to_csv(output / (family["name"] + ".csv"), index=False)
    for name, digest in inputs.items():
        assert sha(ROOT / name) == digest, name
    summary = {"utc": now(), "status": "passed", "tasks_completed": config["tasks"],
               "matched_teacher_pairs": 40, "teacher_policy_rows": 80, "teacher_comparisons": 16,
               "pca_training_diagnostics": len(variance), "risk_partition_rows": len(diagnostics),
               "risk_distance_rows": len(distances), "trivial_rows": len(trivial),
               "existing_comparisons_recomputed": len(summaries), "new_model_fits": 0,
               "parent_hashes_checked_before_and_after": len(inputs),
               "source_and_input_manifest_sha256": sha(output / "input_manifest.json"),
               "output_hashes": {p.name: sha(p) for p in output.iterdir() if p.is_file()}}
    write(output / "verification_receipt.json", summary)
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "code/results/cmc_revision_archive_20261202")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        try:
            execute(args.output)
        except Exception:
            if args.output.exists():
                path = args.output / "failure.txt"
                with path.open("x") as stream:
                    stream.write(traceback.format_exc())
            raise


if __name__ == "__main__":
    main()
