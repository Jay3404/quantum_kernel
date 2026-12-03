"""No-fit replay of every full-grid candidate, global lock and selected test artifact."""
from pathlib import Path
import time
import traceback

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

import revision_exact_core_20261202 as core
import run_revision_full_exact_20261202 as run


def forbidden_fit(*args, **kwargs):
    raise AssertionError("This validation must not fit any model")


def independent_cut(y, score, rho, default):
    values, inverse = np.unique(score, return_inverse=True)
    positives = np.bincount(inverse, weights=y, minlength=len(values))
    negatives = np.bincount(inverse, weights=1 - y, minlength=len(values))
    below_positive = np.r_[0., np.cumsum(positives)[:-1]]
    below_negative = np.r_[0., np.cumsum(negatives)[:-1]]
    cuts = np.r_[np.nextafter(values[-1], np.inf), values[::-1]]
    fn = np.r_[y.sum(), below_positive[::-1]].astype(int)
    fp = np.r_[0, (negatives.sum() - below_negative)[::-1]].astype(int)
    costs = rho * fn + fp
    index = min(range(len(cuts)), key=lambda i: (costs[i], abs(cuts[i] - default), i))
    return dict(threshold=float(cuts[index]), cost=int(costs[index]), fn=int(fn[index]), fp=int(fp[index]))


def independent_metrics(y, margin, cutoff, rho):
    pred = margin >= cutoff
    fn, fp = int(np.count_nonzero((y == 1) & ~pred)), int(np.count_nonzero((y == 0) & pred))
    tp, tn = int(np.count_nonzero((y == 1) & pred)), int(np.count_nonzero((y == 0) & ~pred))
    return dict(cost=rho * fn + fp, cost_per_customer=(rho * fn + fp) / len(y), fn=fn, fp=fp, tp=tp, tn=tn,
                recall=tp / (tp + fn), f1=2 * tp / (2 * tp + fp + fn) if tp else 0.,
                balanced_accuracy=(tp / (tp + fn) + tn / (tn + fp)) / 2, n_eval=len(y))


def validate_group(index, metadata, destination):
    config, job = metadata["protocol"], metadata["groups"][index]
    folder = core.OUTPUT / "jobs" / f"job_{index:04d}"
    done = core.read(folder / "complete.json")
    assert done["job"] == job and not done["test_data_read"]
    arrays, audit = core.arrays_for(job, config, raw=job["kind"] == "reference")
    if job["kind"] != "reference":
        expected = core.specs(job, config)
        assert len(done["rows"]) == len(expected) == done["new_fits"]
        assert {r["model_key"] for r in done["rows"]} == {core.trial_key(s) for s in expected}
    else:
        assert len(done["rows"]) == 20 and done["new_fits"] == 8
    cache, maximum_error, model_count = None, 0., 0
    for row in done["rows"]:
        key = row["model_key"]
        assert core.sha(folder / (key + ".npy")) == row["validation_margin_sha256"]
        saved = np.load(folder / (key + ".npy"), allow_pickle=False)
        if job["kind"] == "kernel":
            stamp = (row["geometry"], row["lambda"])
            if cache is None or cache[0] != stamp:
                states = None
                if job["kernel"] == "QSVC":
                    states, _ = core.cached_states(arrays, audit, job, row["geometry"], config, ("train", "tune"))
                cross, gamma, _, _, _ = run.matrices(job, row, config, arrays, audit, "tune", states)
                cache = (stamp, cross, gamma)
            assert row["gamma"] == cache[2]
            assert core.sha(folder / (key + ".joblib")) == row["model_sha256"]
            model = joblib.load(folder / (key + ".joblib"))
            assert model.kernel == "precomputed" and model.n_features_in_ == len(arrays["train"])
            assert model.C == row["C"] and model.fit_status_ == 0 and model.shape_fit_[0] == len(arrays["train"])
            replay = model.decision_function(cache[1])
            model_count += 1
        elif job["kind"] == "risk_only":
            assert core.sha(folder / (key + ".joblib")) == row["model_sha256"]
            model = joblib.load(folder / (key + ".joblib"))
            q = core.ranks(arrays, job, "tune", config)
            values = core.risk_features(q, row["lambda"], job["method"])
            assert model.shape_fit_[0] == len(arrays["train"]) and model.C == row["C"] and model.fit_status_ == 0
            assert model.kernel == ("rbf" if job["method"] == "rra" else "linear")
            if job["method"] == "rra":
                assert model._gamma == row["gamma"]
            replay = model.decision_function(values)
            model_count += 1
        else:
            replay, _ = run.predict_candidate(index, row, metadata, "tune")
            if row["source"] == "new_tree":
                assert core.sha(folder / (key + ".joblib")) == row["model_sha256"]
                model = joblib.load(folder / (key + ".joblib"))
                assert model.n_estimators == 200 and model.random_state == job["seed"]
                model_count += 1
            elif row["source"] == "validated_e01":
                assert core.sha(run.E01 / row["e01_model"]) == row["model_sha256"]
        error = float(abs(replay - saved).max())
        maximum_error = max(maximum_error, error)
        np.testing.assert_allclose(replay, saved, atol=2e-8, rtol=2e-8)
        assert row["train_rows"] == len(arrays["train"])
        for rho in config["cost_ratios"]:
            default = 1 / (rho + 1) if job["kind"] == "reference" and row["source"] != "validated_e01" else 0.
            expected_cut = independent_cut(arrays["y_tune"], saved, rho, default)
            assert expected_cut == row["thresholds"][str(rho)]
    record = dict(utc=core.now(), index=index, candidate_entries=len(done["rows"]), fresh_models_replayed=model_count,
                  maximum_margin_error=maximum_error, new_fits=0)
    core.write(destination / f"group_{index:04d}.json", record, True)
    return record


def main():
    started = time.perf_counter()
    metadata = run.manifest()
    assert metadata["status"] == "completed_pending_validation" and metadata["completed"] == 1060 and metadata["new_fits"] == 149000 and not metadata["failures"]
    destination = core.OUTPUT / "validation"
    destination.mkdir(exist_ok=False)
    core.write(destination / "started.json", dict(utc=core.now(), validator_sha256=core.sha(Path(__file__)), new_fits=0), True)
    SVC.fit = RandomForestClassifier.fit = XGBClassifier.fit = forbidden_fit
    try:
        lock = core.read(core.OUTPUT / "selection_lock.json")
        release = core.read(core.OUTPUT / "test_release.json")
        assert lock["utc"] <= release["utc"] and release["selection_lock_sha256"] == core.sha(core.OUTPUT / "selection_lock.json")
        assert lock["no_further_fitting"] and release["no_further_fitting"]
        total, maximum = 0, 0.
        for index in range(1060):
            folder = core.OUTPUT / "jobs" / f"job_{index:04d}"
            assert core.sha(folder / "complete.json") == lock["candidate_receipt_sha256"][folder.name]
            assert core.read(folder / "complete.json")["utc"] <= lock["utc"]
            record = validate_group(index, metadata, destination)
            total += record["fresh_models_replayed"]
            maximum = max(maximum, record["maximum_margin_error"])
            print("validated full exact group", index, "fresh models", total, flush=True)
        assert total == 149000
        assert run.selections(metadata) == lock["choices"]
        rows = []
        with np.load(core.PARENT / "revision_support/sealed_test_labels.npz", allow_pickle=False) as labels:
            for index, job in enumerate(metadata["groups"]):
                relevant = [r for r in lock["choices"] if r["job_index"] == index]
                candidates = {r["model_key"]: r for r in core.read(core.OUTPUT / "jobs" / f"job_{index:04d}/complete.json")["rows"]}
                y = labels[job["dataset"] + f'__{job["seed"]}']
                for key in dict.fromkeys(r["model_key"] for r in relevant):
                    path = core.OUTPUT / "evaluation" / f"job_{index:04d}_{key}.npz"
                    artifact = core.read(path.with_suffix(".json"))
                    assert core.sha(path) == artifact["artifact_sha256"]
                    with np.load(path, allow_pickle=False) as saved:
                        np.testing.assert_array_equal(saved["y"], y)
                        replay, _ = run.predict_candidate(index, candidates[key], metadata)
                        np.testing.assert_allclose(replay, saved["margin"], atol=2e-8, rtol=2e-8)
                        for choice in relevant:
                            if choice["model_key"] == key:
                                rows.append({**job, **choice, **independent_metrics(y, saved["margin"], choice["threshold"], choice["rho"]),
                                             "validation_cost": candidates[key]["thresholds"][str(choice["rho"])]["cost"]})
        keys = ["job_index", "model_key", "rho", "role", "context_job"]
        expected, observed = pd.DataFrame(rows), pd.read_csv(core.OUTPUT / "selected_seed_metrics.csv", keep_default_na=False)
        assert not expected.duplicated(keys).any() and len(expected) == len(observed)
        pd.testing.assert_frame_equal(expected.sort_values(keys).reset_index(drop=True), observed[expected.columns].sort_values(keys).reset_index(drop=True), check_dtype=False, atol=1e-9)
        run.manifest()
        core.write(core.OUTPUT / "validation_receipt.json", dict(status="passed", utc=core.now(), fresh_models_replayed=total,
                   selected_test_rows_replayed=len(rows), maximum_validation_margin_error=maximum, source_hashes_matched=len(metadata["source_hashes"]),
                   parent_hashes_matched=len(metadata["parent_hashes"]), e01_hashes_matched=len(metadata["e01_hashes"]),
                   validator_sha256=core.sha(Path(__file__)), new_fits=0, elapsed_seconds=time.perf_counter() - started), True)
        metadata.update(status="completed", validated_utc=core.now())
        core.write(core.OUTPUT / "metadata.json", metadata)
    except Exception:
        core.write(destination / "failure.json", dict(utc=core.now(), traceback=traceback.format_exc(), automatic_retry=False, new_fits=0), True)
        raise


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
