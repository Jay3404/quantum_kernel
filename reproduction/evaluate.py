"""Global selection lock, test evaluation and saved-model replay."""
import joblib
import numpy as np
import pandas as pd

from .common import arrays, core, manifest, now, read, sha, write
from .train import matrices, ranks, states


def choose(rows, rho, reference=False):
    return min(rows, key=lambda r: (r["thresholds"][str(rho)]["cost"], r["candidate_index"]) if reference else
               (r["thresholds"][str(rho)]["cost"], r["lambda"], r["C"], r["geometry"]))


def select_all(output, metadata):
    config, groups = metadata["protocol"], metadata["groups"]
    receipts = [read(output / "jobs" / f"job_{i:04d}/complete.json") for i in range(len(groups))]
    lookup = {core.case_key(job): i for i, job in enumerate(groups)}
    result = []
    def add(i, row, rho, role, context=None):
        result.append(dict(job_index=i, model_key=row["model_key"], rho=rho, role=role,
                           context_job=i if context is None else context, threshold=row["thresholds"][str(rho)]["threshold"]))
    for i, job in enumerate(groups):
        rows = receipts[i]["rows"]
        for rho in config["cost_ratios"]:
            if job["kind"] == "reference":
                for role, candidates in [("best10", rows[:10]), ("RF-original", rows[4:6]), ("XGB-original", rows[6:8]),
                    ("LR-original", rows[9:10]), ("XGB160", rows[10:11]), ("RBF-original", rows[11:])]:
                    add(i, choose(candidates, rho, True), rho, role)
                continue
            actual = choose(rows, rho)
            add(i, actual, rho, "selected")
            if job["kind"] == "kernel" and job["method"] == "baseline":
                add(i, actual, rho, "constant_identity_alias")
            if not (job["kind"] == "kernel" and job["method"] in ["sg", "ra"] and job["arm"] == "actual" and
                    job["teacher"] == "gbdt" and job["normalization"] == "reference7"):
                continue
            add(i, choose([r for r in rows if r["lambda"] == .5], rho), rho, "restricted9")
            base_i = lookup[core.case_key({**job, "method": "baseline", "teacher": "none"})]
            base = next(r for r in receipts[base_i]["rows"] if r["C"] == actual["C"] and r["geometry"] == actual["geometry"])
            add(base_i, base, rho, "matched_backbone", i)
            for arm, teacher, draws in [("shuffled", "gbdt", [1, 2, 3] if job["dataset"] in config["large_datasets"] else [1]),
                ("random", "random", config["random_draws"] if job["dataset"] in config["large_datasets"] and job["method"] == "ra" else [])]:
                for draw in draws:
                    other_i = lookup[core.case_key({**job, "arm": arm, "teacher": teacher, "draw": draw})]
                    matched = next(r for r in receipts[other_i]["rows"] if all(r[k] == actual[k] for k in ["C", "geometry", "lambda"]))
                    add(other_i, matched, rho, "matched_" + arm, i)
    assert len({tuple(r.values()) for r in result}) == len(result)
    return result


def lock(output):
    metadata = manifest(output)
    path = output / "selection_lock.json"
    if path.exists():
        raise RuntimeError("Selection is already locked; no re-selection is permitted")
    hashes = {}
    for i in range(len(metadata["groups"])):
        folder = output / "jobs" / f"job_{i:04d}"
        done = read(folder / "complete.json")
        for name, digest in done["artifact_sha256"].items():
            if sha(folder / name) != digest:
                raise RuntimeError("Candidate artifact changed before selection lock")
        hashes[f"job_{i:04d}"] = sha(folder / "complete.json")
    choices = select_all(output, metadata)
    write(path, dict(utc=now(), choices=choices, candidate_receipt_sha256=hashes, no_further_fitting=True), True)
    print(f"locked {len(choices)} model/threshold roles", flush=True)


def predict(output, metadata, index, row, part="gate"):
    core.WORK = output
    job, config = metadata["groups"][index], metadata["protocol"]
    values, audit = arrays(output, job)
    test = part == "gate"
    if test:
        held, _ = arrays(output, job, test=True)
        values.update(held)
    folder = output / "jobs" / f"job_{index:04d}"
    if job["kind"] == "reference" and row["source"] == "fresh_teacher":
        return values[row["score_prefix"] + "_" + part], values["y_" + part]
    path = folder / (row["model_key"] + ".joblib")
    if sha(path) != row["model_sha256"]:
        raise RuntimeError("Saved model changed")
    model = joblib.load(path)
    if job["kind"] == "kernel":
        state = None
        if job["kernel"] == "QSVC":
            state = states(output, job, values, row["geometry"], config)
            if test:
                state.update(states(output, job, values, row["geometry"], config, test=True))
        cross, gamma, _, _, _ = matrices(output, job, row, config, values, state, left=part)
        if gamma != row["gamma"]:
            raise RuntimeError("Gamma definition changed")
        score = model.decision_function(cross)
    elif job["kind"] == "risk_only":
        q = ranks(values, job, part, config)
        score = model.decision_function(core.risk_features(q, row["lambda"], job["method"]))
    else:
        x = values[("raw_" if row["raw"] else "") + part]
        score = model.decision_function(x) if row["source"] == "fresh_native_rbf" else model.predict_proba(x)[:, 1]
    return score, values["y_" + part]


def run(output):
    metadata = manifest(output)
    choices = read(output / "selection_lock.json")["choices"]
    release = output / "test_release.json"
    if release.exists():
        raise RuntimeError("Test release already exists; interrupted evaluation is preserved, not silently restarted")
    write(release, dict(utc=now(), selection_lock_sha256=sha(output / "selection_lock.json")), True)
    directory = output / "evaluation"
    directory.mkdir()
    rows, cache = [], {}
    for choice in choices:
        i, key = choice["job_index"], choice["model_key"]
        row = next(r for r in read(output / "jobs" / f"job_{i:04d}/complete.json")["rows"] if r["model_key"] == key)
        if (i, key) not in cache:
            score, y = predict(output, metadata, i, row)
            np.savez_compressed(directory / f"job_{i:04d}_{key}.npz", margin=score, y=y)
            cache[i, key] = (score, y)
        score, y = cache[i, key]
        rows.append(dict(**metadata["groups"][i], **choice, **core.metrics(y, score, choice["threshold"], choice["rho"]),
                         validation_cost=row["thresholds"][str(choice["rho"])]["cost"]))
    pd.DataFrame(rows).to_csv(output / "selected_seed_metrics.csv", index=False)
    metadata.update(status="evaluated", evaluation_roles=len(rows), test_data_read=True)
    write(output / "metadata.json", metadata)
    print(f"evaluated {len(rows)} locked roles", flush=True)


def validate(output, all_candidates=False):
    metadata = manifest(output)
    lock_data = read(output / "selection_lock.json")
    if read(output / "test_release.json")["selection_lock_sha256"] != sha(output / "selection_lock.json"):
        raise RuntimeError("Test release is not bound to the selection lock")
    if select_all(output, metadata) != lock_data["choices"]:
        raise RuntimeError("Validation-only selection does not reproduce the lock")
    frame = pd.read_csv(output / "selected_seed_metrics.csv", float_precision="round_trip")
    selected = {(c["job_index"], c["model_key"]) for c in lock_data["choices"]}
    teacher_count = validate_preparations(output, metadata)
    count, maximum = 0, 0.
    for i, job in enumerate(metadata["groups"]):
        folder = output / "jobs" / f"job_{i:04d}"
        done = read(folder / "complete.json")
        if sha(folder / "complete.json") != lock_data["candidate_receipt_sha256"][folder.name]:
            raise RuntimeError("Candidate receipt changed")
        for name, digest in done["artifact_sha256"].items():
            if sha(folder / name) != digest:
                raise RuntimeError("Candidate model/score changed")
        values, audit = arrays(output, job)
        for row in done["rows"]:
            key = row["model_key"]
            score = np.load(folder / (key + ".npy"), allow_pickle=False)
            probability = job["kind"] == "reference" and row["source"] != "fresh_native_rbf"
            for rho in metadata["protocol"]["cost_ratios"]:
                cut = core.threshold(values["y_tune"], score, rho, 1 / (rho + 1) if probability else 0.)
                if cut != row["thresholds"][str(rho)]:
                    raise RuntimeError("Validation threshold does not reproduce")
            if all_candidates or (i, key) in selected:
                replay, _ = predict(output, metadata, i, row, part="tune")
                np.testing.assert_allclose(replay, score, rtol=1e-9, atol=1e-9)
                maximum = max(maximum, float(np.max(abs(replay - score))))
                count += 1
            if (i, key) in selected:
                replay, y = predict(output, metadata, i, row)
                with np.load(output / "evaluation" / f"job_{i:04d}_{key}.npz", allow_pickle=False) as artifact:
                    np.testing.assert_array_equal(artifact["y"], y)
                    np.testing.assert_allclose(artifact["margin"], replay, rtol=1e-9, atol=1e-9)
                for _, saved in frame[(frame.job_index == i) & (frame.model_key == key)].iterrows():
                    for name, value in core.metrics(y, replay, saved.threshold, saved.rho).items():
                        np.testing.assert_allclose(value, saved[name], atol=1e-10, rtol=0.)
    receipt = dict(status="passed", utc=now(), scope="all_candidates" if all_candidates else "all_selected_candidates",
        candidate_predictions_replayed=count, locked_test_roles=len(frame), maximum_validation_margin_error=maximum,
        teacher_pipelines_replayed=teacher_count, source_hashes=metadata["source_hashes"], new_fits=0)
    path = output / ("validation_all_candidates.json" if all_candidates else "validation_selected.json")
    write(path, receipt, True)
    print(f"passed {receipt['scope']} validation", flush=True)


def validate_preparations(output, metadata):
    from _shared import controlled as base
    from _shared.single_811 import split_indices
    from .common import case_folder
    count = 0
    for dataset in metadata["datasets"]:
        X, y, _ = base.load_data(dataset, metadata["data_dir"])
        for seed in metadata["seeds"]:
            job = dict(dataset=dataset, seed=seed)
            folder = case_folder(output, dataset, seed)
            split = read(folder / "split.json")
            if split != split_indices(y, seed):
                raise RuntimeError("Outer split does not reproduce")
            train_ids, valid_ids, test_ids = [set(split[k]) for k in ["train", "validation", "test"]]
            assert not (train_ids & valid_ids or train_ids & test_ids or valid_ids & test_ids)
            values, _ = arrays(output, job)
            held, _ = arrays(output, job, test=True)
            values.update(held)
            features = joblib.load(folder / "features.joblib")
            for part, key in [("train", "train"), ("tune", "validation"), ("gate", "test")]:
                np.testing.assert_allclose(features.transform(X.iloc[split[key]]), values[part], atol=1e-10, rtol=1e-10)
                np.testing.assert_allclose(features[:-1].transform(X.iloc[split[key]]), values["raw_" + part], atol=1e-10, rtol=1e-10)
            folds = read(folder / "oof.json")
            for teacher, info in folds.items():
                rebuilt = np.zeros(len(split["train"]))
                locations = {row_id: i for i, row_id in enumerate(split["train"])}
                held_ids = []
                for i, fold in enumerate(info["folds"]):
                    fit, valid = set(fold["train_ids"]), set(fold["heldout_ids"])
                    assert not fit & valid and fit | valid == train_ids
                    for inner in fold.get("calibration_folds", []):
                        a, b = set(inner["train_ids"]), set(inner["heldout_ids"])
                        assert not a & b and a | b == fit
                    model = joblib.load(folder / f"{teacher}_oof_{i}.joblib")
                    scores = model.predict_proba(X.iloc[fold["heldout_ids"]])[:, 1]
                    rebuilt[[locations[row_id] for row_id in fold["heldout_ids"]]] = scores
                    held_ids.extend(fold["heldout_ids"])
                    count += 1
                assert len(held_ids) == len(train_ids) and set(held_ids) == train_ids
                np.testing.assert_allclose(rebuilt, values[teacher + "_train"], atol=1e-12, rtol=1e-12)
                for inner in info["final_calibration_folds"]:
                    a, b = set(inner["train_ids"]), set(inner["heldout_ids"])
                    assert not a & b and a | b == train_ids
                model = joblib.load(folder / f"{teacher}_full.joblib")
                count += 1
                for part, key in [("tune", "validation"), ("gate", "test")]:
                    np.testing.assert_allclose(model.predict_proba(X.iloc[split[key]])[:, 1], values[teacher + "_" + part], atol=1e-12, rtol=1e-12)
                for part in ["train", "tune", "gate"]:
                    np.testing.assert_array_equal(core.midrank(rebuilt, values[teacher + "_" + part]), values[teacher + "_rank_" + part])
    return count
