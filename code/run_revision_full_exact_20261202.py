"""Full-grid, all-row exact SVC selection with a global test-release barrier."""
import argparse
from collections import Counter
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tarfile
import time
import traceback
import warnings

import joblib
import numpy as np
import pandas as pd
import psutil
import scipy
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

import revision_exact_core_20261202 as core
from revision_exact_core_20261202 import WORK, PARENT, OUTPUT, PROTOCOL, now, read, write, sha

E01 = WORK / "results/cmc_revision_native_rbf_20261202"
SOURCES = ["code/revision_exact_core_20261202.py", "code/run_revision_full_exact_20261202.py",
           "code/validate_revision_full_exact_20261202.py", "code/preflight_revision_full_exact_20261202.py",
           "code/tests/test_revision_full_exact_20261202.py", "code/monitor_revision_selection_audit_20261202.py",
           "docs/cmc_revision_full_exact_protocol_20261202.json", "docs/cmc_revision_runtime_requirements_20261202.txt"]


def manifest(index=None):
    metadata = read(OUTPUT / "metadata.json")
    for name, expected in metadata["source_hashes"].items():
        assert sha(WORK / name) == expected, name
    if index is None:
        names = metadata["parent_hashes"]
    else:
        job = metadata["groups"][index]
        prefix = f'code/results/{metadata["protocol"]["parent_run"]}/full/prepared/{job["dataset"]}/seed_{job["seed"]:04d}/'
        names = {n: h for n, h in metadata["parent_hashes"].items() if n.startswith(prefix) or not n.startswith("code/results/")}
    for name, expected in names.items():
        assert sha(PARENT / name) == expected, name
    for name, expected in metadata["e01_hashes"].items():
        if index is None or not name.startswith("jobs/") or name.startswith(metadata["e01_folders"][metadata["groups"][index]["dataset"] + f'__{metadata["groups"][index]["seed"]}'] + "/"):
            assert sha(E01 / name) == expected, name
    return metadata


def check_prepared(job, config):
    folder = core.folder_for(job, config)
    split, oof = read(folder / "split.json"), read(folder / "oof.json")
    outer = split["outer"]
    sets = {p: set(outer[k]) for p, k in [("train", "train"), ("tune", "validation"), ("gate", "test")]}
    assert not (sets["train"] & sets["tune"] or sets["train"] & sets["gate"] or sets["tune"] & sets["gate"])
    for key, inner in [("folds", "calibration_folds"), ("raw_teacher_folds", "raw_lr_calibration_folds")]:
        held = []
        assert len(oof[key]) == 5
        for fold in oof[key]:
            fit, val = set(fold["train_ids"]), set(fold["heldout_ids"])
            assert not fit & val and fit | val == sets["train"]
            held.extend(fold["heldout_ids"])
            assert len(fold[inner]) == 3
            for calibration in fold[inner]:
                inner_fit, inner_val = set(calibration["train_ids"]), set(calibration["heldout_ids"])
                assert not inner_fit & inner_val and inner_fit | inner_val == fit
        assert len(held) == len(sets["train"]) and set(held) == sets["train"]
    arrays, audit = core.arrays_for(job, config)
    for teacher in ["gbdt", "raw_lr"]:
        reference = arrays[teacher + "_train"]
        for part in ["train", "tune"]:
            q = arrays[teacher + "_rank_" + part]
            assert np.isfinite(q).all() and np.all((q >= 0) & (q <= 1))
            np.testing.assert_array_equal(core.midrank(reference, arrays[teacher + "_" + part]), q)
    assert sha(folder / "inputs.npz") == audit["input_sha256"]
    return dict(dataset=job["dataset"], seed=job["seed"], outer_rows={p: len(sets[p]) for p in sets},
                folds=5, train_oof_partition_verified=True, rank_replayed=True, test_values_read=False)


def initialize():
    assert WORK == Path("/workspace/revision") and not OUTPUT.exists()
    config = read(PROTOCOL)
    technical = read(WORK / "operations/full_exact_preflight_receipt.json")
    assert technical["status"] == "passed"
    source_hashes = {s: sha(WORK / s) for s in SOURCES}
    assert source_hashes == technical["source_hashes"]
    prior = read(E01 / "metadata.json")
    assert prior["status"] == "completed" and read(E01 / "validation_receipt.json")["status"] == "passed"
    bindings = dict(prior["parent_hashes"])
    e01_bindings, e01_folders = {}, {}
    for name in ["metadata.json", "validation_receipt.json"]:
        e01_bindings[name] = sha(E01 / name)
    for index, job in enumerate(prior["groups"]):
        if job["representation"] != "original":
            continue
        path = f"jobs/job_{index:04d}"
        e01_folders[job["dataset"] + f'__{job["seed"]}'] = path
        done = read(E01 / path / "complete.json")
        for name, digest in done["model_sha256"].items():
            assert sha(E01 / path / name) == digest
            e01_bindings[path + "/" + name] = digest
        for name in ["complete.json", "validation_margins.npz"]:
            e01_bindings[path + "/" + name] = sha(E01 / path / name)
    assert len(e01_folders) == 40
    verified = [check_prepared(dict(dataset=d, seed=s), config) for d in config["datasets"] for s in config["seeds"]]
    OUTPUT.mkdir()
    (OUTPUT / "jobs").mkdir()
    runtime = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__)
    write(OUTPUT / "metadata.json", dict(run_id=config["run_id"], status="initialized", protocol=config,
          source_hashes=source_hashes, parent_hashes=bindings, e01_hashes=e01_bindings, e01_folders=e01_folders,
          runtime=runtime, groups=core.plan(config), completed=0, new_fits=0, failures=[], test_data_read=False,
          technical_receipt_sha256=sha(WORK / "operations/full_exact_preflight_receipt.json")), True)
    write(OUTPUT / "input_checks.json", verified, True)
    with tarfile.open(OUTPUT / "source_snapshot.tar.gz", "w:gz") as archive:
        for name in SOURCES:
            archive.add(WORK / name, arcname=name)
    manifest()


def contexts(job, config, arrays, audit, parts):
    qs = {p: np.full(len(arrays[p]), .5) if job["method"] == "baseline" else core.ranks(arrays, job, p, config) for p in parts}
    return qs


def matrices(job, spec, config, arrays, audit, left_part, states=None):
    parts = ("train", "tune") if left_part == "tune" else ("train", "gate")
    qs = contexts(job, config, arrays, audit, parts)
    geometry = config["geometries"][spec["geometry"]]
    gamma = core.gamma_for(arrays["angles_train"], qs["train"], spec["lambda"], geometry, job["normalization"])
    values = {p: core.kernel_values(arrays["angles_" + p], None if states is None else states[p], qs[p],
              job["method"], spec["lambda"], job["kernel"], job["normalization"]) for p in parts}
    cross, cross_timing = core.kernel_matrix(values[left_part], values["train"], job["kernel"], gamma,
                qs[left_part], qs["train"], job["method"], spec["lambda"])
    return cross, gamma, cross_timing, values, qs


def save_candidate(folder, spec, model, score, y, config, timing, extra=None):
    key = core.trial_key(spec)
    model_path = folder / (key + ".joblib")
    temporary = folder / (key + ".tmp.joblib")
    joblib.dump(model, temporary, compress=3)
    temporary.replace(model_path)
    margin_path = folder / (key + ".npy")
    with margin_path.open("xb") as stream:
        np.save(stream, score, allow_pickle=False)
    row = dict(**spec, model_key=key, fit_status=int(model.fit_status_), iterations=model.n_iter_.tolist(),
               model_sha256=sha(model_path), validation_margin_sha256=sha(margin_path),
               thresholds={str(r): core.threshold(y, score, r) for r in config["cost_ratios"]},
               peak_rss_gib=core.peak_gib(), **timing, **(extra or {}))
    write(folder / (key + ".json"), row, True)
    write(folder / "progress.json", dict(utc=now(), last_candidate=key, peak_rss_gib=core.peak_gib(),
          completed_candidates=len(list(folder.glob("g*_l*_c*.json"))), test_data_read=False))
    return row


def fit_kernel(job, config, arrays, audit, folder):
    rows, timings = [], []
    planned = core.specs(job, config)
    for geometry in range(3):
        states, state_timing = (None, {})
        if job["kernel"] == "QSVC":
            states, state_timing = core.cached_states(arrays, audit, job, geometry, config, ("train", "tune"))
        for strength in sorted({r["lambda"] for r in planned if r["geometry"] == geometry}):
            spec = dict(geometry=geometry, **{"lambda": strength}, C=0.)
            cross, gamma, cross_timing, values, qs = matrices(job, spec, config, arrays, audit, "tune", states)
            train, train_timing = core.kernel_matrix(values["train"], values["train"], job["kernel"], gamma,
                qs["train"], qs["train"], job["method"], strength)
            assert np.isfinite(train).all() and np.isfinite(cross).all()
            np.testing.assert_allclose(np.diag(train), 1., atol=2e-9)
            timings.append(dict(geometry=geometry, **{"lambda": strength}, gamma=gamma,
                                train_gram=train_timing, validation_gram=cross_timing, state_cache=state_timing))
            for c in config["C_grid"]:
                core.assert_can_fit()
                write(folder / (core.trial_key({**spec, "C": c}) + ".started.json"),
                      dict(utc=now(), spec={**spec, "C": c}, train_rows=len(train), pid=os.getpid()), True)
                tick = time.perf_counter()
                model = SVC(kernel="precomputed", C=c, class_weight="balanced", cache_size=256, tol=.001, max_iter=-1)
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    model.fit(train, arrays["y_train"])
                fit_seconds = time.perf_counter() - tick
                assert model.fit_status_ == 0
                tick = time.perf_counter()
                score = model.decision_function(cross)
                seconds = time.perf_counter() - tick
                row = save_candidate(folder, {**spec, "C": c}, model, score, arrays["y_tune"], config,
                      dict(fit_seconds=fit_seconds, validation_inference_seconds=seconds),
                      dict(gamma=gamma, train_rows=len(train), validation_rows=len(cross),
                           warnings=[str(w.message) for w in caught]))
                rows.append(row)
                del model
            del train, cross, values
    return rows, timings, len(rows)


def fit_risk(job, config, arrays, audit, folder):
    rows = []
    qs = contexts(job, config, arrays, audit, ("train", "tune"))
    for spec in core.specs(job, config):
        core.assert_can_fit()
        write(folder / (core.trial_key(spec) + ".started.json"), dict(utc=now(), spec=spec,
              train_rows=len(arrays["train"]), pid=os.getpid()), True)
        values = {p: core.risk_features(qs[p], spec["lambda"], job["method"]) for p in qs}
        gamma = core.gamma_for(arrays["angles_train"], qs["train"], spec["lambda"], config["geometries"][spec["geometry"]], "reference7")
        model = SVC(kernel="rbf" if job["method"] == "rra" else "linear", gamma=gamma,
                    C=spec["C"], class_weight="balanced", cache_size=256, tol=.001, max_iter=-1)
        tick = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model.fit(values["train"], arrays["y_train"])
        fit_seconds = time.perf_counter() - tick
        assert model.fit_status_ == 0
        tick = time.perf_counter()
        score = model.decision_function(values["tune"])
        row = save_candidate(folder, spec, model, score, arrays["y_tune"], config,
                   dict(fit_seconds=fit_seconds, validation_inference_seconds=time.perf_counter() - tick),
                   dict(gamma=gamma, train_rows=len(values["train"]), validation_rows=len(score),
                        warnings=[str(w.message) for w in caught]))
        rows.append(row)
    return rows, [], len(rows)


def fit_reference(job, config, arrays, audit, folder, metadata):
    rows = []
    for raw in [False, True]:
        for learner, depth in [("RF", 6), ("RF", None), ("XGBoost", 3), ("XGBoost", 6)]:
            core.assert_can_fit()
            write(folder / f"reference_{len(rows)}.started.json", dict(utc=now(), raw=raw,
                  learner=learner, depth=depth, train_rows=len(arrays["train"]), pid=os.getpid()), True)
            train, tune = [arrays[("raw_" if raw else "") + p] for p in ["train", "tune"]]
            model = RandomForestClassifier(n_estimators=200, max_depth=depth, class_weight="balanced", n_jobs=1, random_state=job["seed"]) if learner == "RF" else XGBClassifier(
                n_estimators=200, max_depth=depth, learning_rate=.05, tree_method="hist", n_jobs=1, random_state=job["seed"], eval_metric="logloss",
                scale_pos_weight=float(sum(arrays["y_train"] == 0) / sum(arrays["y_train"] == 1)))
            tick = time.perf_counter()
            model.fit(train, arrays["y_train"])
            fit_seconds = time.perf_counter() - tick
            tick = time.perf_counter()
            score = model.predict_proba(tune)[:, 1]
            seconds = time.perf_counter() - tick
            key = f"reference_{len(rows)}"
            joblib.dump(model, folder / (key + ".joblib"), compress=3)
            np.save(folder / (key + ".npy"), score, allow_pickle=False)
            rows.append(dict(model_key=key, candidate_index=len(rows), learner=learner, raw=raw, depth=depth,
                source="new_tree", model_sha256=sha(folder / (key + ".joblib")), validation_margin_sha256=sha(folder / (key + ".npy")),
                thresholds={str(r): core.threshold(arrays["y_tune"], score, r, 1 / (r + 1)) for r in config["cost_ratios"]},
                fit_seconds=fit_seconds, validation_inference_seconds=seconds, train_rows=len(train)))
            write(folder / "progress.json", dict(utc=now(), fresh_tree_fits=len(rows), peak_rss_gib=core.peak_gib()))
    for raw, prefix in [(False, "risk"), (True, "raw_lr"), (True, "gbdt")]:
        key = f"reference_{len(rows)}"
        score = arrays[prefix + "_tune"]
        np.save(folder / (key + ".npy"), score, allow_pickle=False)
        rows.append(dict(model_key=key, candidate_index=len(rows), learner="XGBoost160" if prefix == "gbdt" else "LR", raw=raw,
            source="fixed_teacher", score_prefix=prefix, fit_seconds=0., train_rows=len(arrays["train"]),
            validation_margin_sha256=sha(folder / (key + ".npy")),
            thresholds={str(r): core.threshold(arrays["y_tune"], score, r, 1 / (r + 1)) for r in config["cost_ratios"]}))
    original = E01 / metadata["e01_folders"][job["dataset"] + f'__{job["seed"]}']
    complete = read(original / "complete.json")
    with np.load(original / "validation_margins.npz", allow_pickle=False) as margins:
        for candidate in complete["rows"]:
            score = margins[candidate["model_key"]]
            key = f"reference_{len(rows)}"
            np.save(folder / (key + ".npy"), score, allow_pickle=False)
            rows.append(dict(model_key=key, candidate_index=len(rows), learner="RBF-original", raw=True, source="validated_e01",
                e01_model=str(original.relative_to(E01) / (candidate["model_key"] + ".joblib")),
                model_sha256=candidate_model_hash(complete, candidate), validation_margin_sha256=sha(folder / (key + ".npy")),
                C=candidate["C"], eta=candidate["eta"], train_rows=len(arrays["train"]), fit_seconds=0.,
                thresholds={str(r): core.threshold(arrays["y_tune"], score, r) for r in config["cost_ratios"]}))
    assert len(rows) == 20
    return rows, [], 8


def candidate_model_hash(done, candidate):
    return done["model_sha256"][candidate["model_key"] + ".joblib"]


def worker(index):
    metadata = manifest(index)
    core.assert_can_fit()
    config, job = metadata["protocol"], metadata["groups"][index]
    folder = OUTPUT / "jobs" / f"job_{index:04d}"
    folder.mkdir(exist_ok=False)
    write(folder / "started.json", dict(utc=now(), pid=os.getpid(), job=job), True)
    tick = time.perf_counter()
    try:
        arrays, audit = core.arrays_for(job, config, raw=job["kind"] == "reference")
        if job["kind"] == "kernel":
            rows, timing, fits = fit_kernel(job, config, arrays, audit, folder)
        elif job["kind"] == "risk_only":
            rows, timing, fits = fit_risk(job, config, arrays, audit, folder)
        else:
            rows, timing, fits = fit_reference(job, config, arrays, audit, folder, metadata)
        write(folder / "complete.json", dict(utc=now(), job=job, rows=rows, kernel_timings=timing, new_fits=fits,
              peak_rss_gib=core.peak_gib(), elapsed_seconds=time.perf_counter() - tick, test_data_read=False), True)
    except Exception:
        write(folder / "failure.json", dict(utc=now(), traceback=traceback.format_exc(), automatic_retry=False), True)
        raise


def chosen(rows, rho, reference=False):
    return min(rows, key=lambda r: (r["thresholds"][str(rho)]["cost"], r["candidate_index"]) if reference else
               (r["thresholds"][str(rho)]["cost"], r["lambda"], r["C"], r["geometry"]))


def selections(metadata):
    config, groups = metadata["protocol"], metadata["groups"]
    receipts = [read(OUTPUT / "jobs" / f"job_{i:04d}/complete.json") for i in range(len(groups))]
    lookup = {core.case_key(j): i for i, j in enumerate(groups)}
    result = []
    def add(i, row, ratio, role, context=None):
        result.append(dict(job_index=i, model_key=row["model_key"], rho=ratio, role=role,
                           context_job=i if context is None else context, threshold=row["thresholds"][str(ratio)]["threshold"]))
    for index, job in enumerate(groups):
        rows = receipts[index]["rows"]
        for ratio in config["cost_ratios"]:
            if job["kind"] != "reference":
                actual = chosen(rows, ratio)
                add(index, actual, ratio, "selected")
                if job["kind"] == "kernel" and job["method"] == "baseline":
                    add(index, actual, ratio, "constant_identity_alias")
                if job["kind"] == "kernel" and job["method"] in ["sg", "ra"] and job["arm"] == "actual" and job["teacher"] == "gbdt" and job["normalization"] == "reference7":
                    add(index, chosen([r for r in rows if r["lambda"] == .5], ratio), ratio, "restricted9")
                    base_job = {**job, "method": "baseline", "teacher": "none"}
                    base_index = lookup[core.case_key(base_job)]
                    matched = next(r for r in receipts[base_index]["rows"] if r["C"] == actual["C"] and r["geometry"] == actual["geometry"])
                    add(base_index, matched, ratio, "matched_backbone", index)
                    for arm, teacher, draws in [("shuffled", "gbdt", [1, 2, 3] if job["dataset"] in config["large_datasets"] else [1]),
                                                 ("random", "random", config["random_draws"] if job["dataset"] in config["large_datasets"] and job["method"] == "ra" else [])]:
                        for draw in draws:
                            other = {**job, "arm": arm, "teacher": teacher, "draw": draw}
                            other_index = lookup[core.case_key(other)]
                            match = next(r for r in receipts[other_index]["rows"] if all(r[k] == actual[k] for k in ["C", "geometry", "lambda"]))
                            add(other_index, match, ratio, "matched_" + arm, index)
            else:
                for role, candidates in [("best10", rows[:10]), ("RF-original", rows[4:6]), ("XGB-original", rows[6:8]),
                                         ("LR-original", rows[9:10]), ("XGB160", rows[10:11]), ("RBF-original", rows[11:])]:
                    add(index, chosen(candidates, ratio, True), ratio, role)
    ids = [(r["job_index"], r["model_key"], r["rho"], r["role"], r["context_job"]) for r in result]
    assert len(ids) == len(set(ids))
    return result


def predict_candidate(index, row, metadata, part="gate"):
    job, config = metadata["groups"][index], metadata["protocol"]
    arrays, audit = core.arrays_for(job, config, ("train", part), raw=job["kind"] == "reference")
    folder = OUTPUT / "jobs" / f"job_{index:04d}"
    tick = time.perf_counter()
    extra = {}
    if job["kind"] == "kernel":
        states = None
        if job["kernel"] == "QSVC":
            train_states, a = core.cached_states(arrays, audit, job, row["geometry"], config, ("train", "tune"))
            if part == "gate":
                other_states, b = core.cached_states(arrays, audit, job, row["geometry"], config, ("gate",))
            else:
                other_states, b = train_states, a
            states = {"train": train_states["train"], part: other_states[part]}
            extra["state_cache"] = dict(training=a, other=b)
        cross, gamma, timing, _, _ = matrices(job, row, config, arrays, audit, part, states)
        assert gamma == row["gamma"]
        model = joblib.load(folder / (row["model_key"] + ".joblib"))
        infer = time.perf_counter()
        score = model.decision_function(cross)
        extra.update(cross_gram=timing, svm_inference_seconds=time.perf_counter() - infer)
    elif job["kind"] == "risk_only":
        q = core.ranks(arrays, job, part, config)
        values = core.risk_features(q, row["lambda"], job["method"])
        model = joblib.load(folder / (row["model_key"] + ".joblib"))
        score = model.decision_function(values)
    elif row["source"] == "fixed_teacher":
        score = arrays[row["score_prefix"] + "_" + part]
    else:
        model_path = E01 / row["e01_model"] if row["source"] == "validated_e01" else folder / (row["model_key"] + ".joblib")
        model = joblib.load(model_path)
        values = arrays[("raw_" if row["raw"] else "") + part]
        score = model.decision_function(values) if row["source"] == "validated_e01" else model.predict_proba(values)[:, 1]
    extra["prediction_path_seconds"] = time.perf_counter() - tick
    return score, extra


def evaluate(metadata):
    choices = selections(metadata)
    complete_hashes = {f"job_{i:04d}": sha(OUTPUT / "jobs" / f"job_{i:04d}/complete.json") for i in range(len(metadata["groups"]))}
    write(OUTPUT / "selection_lock.json", dict(utc=now(), choices=choices, candidate_receipt_sha256=complete_hashes,
          no_further_fitting=True, test_data_read=False), True)
    write(OUTPUT / "test_release.json", dict(utc=now(), selection_lock_sha256=sha(OUTPUT / "selection_lock.json"), no_further_fitting=True), True)
    (OUTPUT / "evaluation").mkdir()
    rows = []
    with np.load(PARENT / "revision_support/sealed_test_labels.npz", allow_pickle=False) as labels:
        for index, job in enumerate(metadata["groups"]):
            relevant = [r for r in choices if r["job_index"] == index]
            candidates = {r["model_key"]: r for r in read(OUTPUT / "jobs" / f"job_{index:04d}/complete.json")["rows"]}
            y = labels[job["dataset"] + f'__{job["seed"]}']
            for key in dict.fromkeys(r["model_key"] for r in relevant):
                score, timing = predict_candidate(index, candidates[key], metadata)
                path = OUTPUT / "evaluation" / f"job_{index:04d}_{key}.npz"
                np.savez_compressed(path, margin=score, y=y)
                write(path.with_suffix(".json"), dict(utc=now(), job_index=index, model_key=key, timing=timing,
                      artifact_sha256=sha(path)), True)
                for choice in relevant:
                    if choice["model_key"] == key:
                        rows.append({**job, **choice, **core.metrics(y, score, choice["threshold"], choice["rho"]),
                                     "validation_cost": candidates[key]["thresholds"][str(choice["rho"])]["cost"]})
            write(OUTPUT / "evaluation_progress.json", dict(utc=now(), completed_jobs=index + 1, rows=len(rows)))
    assert len(rows) == len(choices)
    pd.DataFrame(rows).to_csv(OUTPUT / "selected_seed_metrics.csv", index=False)


def resource_state():
    memory = psutil.virtual_memory()
    cgroups = {}
    for name in ["memory.current", "memory.max", "memory.high"]:
        path = Path("/sys/fs/cgroup") / name
        if path.exists():
            value = path.read_text().strip()
            cgroups[name] = None if value == "max" else int(value) / 2**30
    return dict(total_gib=memory.total / 2**30, available_gib=memory.available / 2**30,
                cpu_percent=psutil.cpu_percent(), logical_cpus=psutil.cpu_count(),
                disk_free_gib=shutil.disk_usage(OUTPUT).free / 2**30, cgroup=cgroups)


def admission(state, active, budget, config):
    rules = config["resources"]
    if state["disk_free_gib"] < rules["minimum_free_disk_gib"] or state["cpu_percent"] >= 85:
        return False
    reserve = .2 * state["total_gib"] + rules["memory_safety_gib"]
    if state["available_gib"] - (active + 1) * budget < reserve:
        return False
    cg = state["cgroup"]
    limits = [cg.get(k) for k in ["memory.max", "memory.high"] if cg.get(k) is not None]
    if limits and cg.get("memory.current", 0.) + (active + 1) * budget + 8 > .8 * min(limits):
        return False
    return True


def run():
    metadata = manifest()
    assert metadata["status"] == "initialized"
    metadata.update(status="running", started_utc=now(), pipeline_pid=os.getpid())
    write(OUTPUT / "metadata.json", metadata)
    groups, config = metadata["groups"], metadata["protocol"]
    active, next_index, failed, budget = {}, 0, False, 20.
    while next_index < len(groups) or active:
        for index, process in list(active.items()):
            if process.poll() is None:
                continue
            if process.returncode:
                failed = True
                metadata["failures"].append(dict(index=index, exit_code=process.returncode))
            else:
                done = read(OUTPUT / "jobs" / f"job_{index:04d}/complete.json")
                metadata["completed"] += 1
                metadata["new_fits"] += done["new_fits"]
                if index == 0:
                    budget = max(12., done["peak_rss_gib"] * 1.8)
                    write(OUTPUT / "preflight_receipt.json", dict(utc=now(), job_index=0, job=groups[0],
                          all_planned_candidates_retained=True, measured_peak_rss_gib=done["peak_rss_gib"],
                          conservative_job_budget_gib=budget, elapsed_seconds=done["elapsed_seconds"],
                          candidate_receipt_sha256=sha(OUTPUT / "jobs/job_0000/complete.json")), True)
            del active[index]
            write(OUTPUT / "metadata.json", metadata)
        state = resource_state()
        other_path = WORK / "results/cmc_revision_append_bandwidth_20261202/metadata.json"
        other_active = other_path.exists() and read(other_path)["status"] == "running"
        cap = 4 if other_active else 8
        if metadata["completed"] == 0:
            cap = 1
        while not failed and next_index < len(groups) and len(active) < cap and admission(state, len(active), budget, config):
            folder = OUTPUT / "operations"
            folder.mkdir(exist_ok=True)
            with (folder / f"worker_{next_index:04d}.log").open("x") as log:
                process = subprocess.Popen([sys.executable, "-B", str(Path(__file__).resolve()), "--operation", "worker", "--index", str(next_index)],
                                           stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            active[next_index] = process
            next_index += 1
            if next_index == 1:
                break
        write(OUTPUT / "monitor.json", dict(utc=now(), status=metadata["status"], completed=metadata["completed"], new_fits=metadata["new_fits"],
              active={str(i): p.pid for i, p in active.items()}, resources=state, job_budget_gib=budget, worker_cap=cap, failures=metadata["failures"]))
        if failed and not active:
            metadata["status"] = "failed"
            write(OUTPUT / "metadata.json", metadata)
            return 1
        time.sleep(5)
    assert metadata["completed"] == 1060 and metadata["new_fits"] == 149000
    manifest()
    metadata["status"] = "evaluating_locked_models"
    write(OUTPUT / "metadata.json", metadata)
    evaluate(metadata)
    metadata.update(status="completed_pending_validation", completed_utc=now(), test_data_read=True)
    write(OUTPUT / "metadata.json", metadata)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--operation", choices=["initialize", "worker", "run"], required=True)
    parser.add_argument("--index", type=int)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if args.operation == "initialize":
            initialize()
        elif args.operation == "worker":
            worker(args.index)
        else:
            try:
                sys.exit(run())
            except Exception:
                write(OUTPUT / "pipeline_failure.json", dict(utc=now(), traceback=traceback.format_exc(), automatic_retry=False), True)
                raise


if __name__ == "__main__":
    main()
