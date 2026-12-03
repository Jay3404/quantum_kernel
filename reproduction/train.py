"""Full-row exact SVC candidate fitting; no hidden parent artifacts."""
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import fcntl
from pathlib import Path
import time
import traceback
import warnings

import joblib
import numpy as np
import psutil
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

from .common import arrays, can_fit, core, manifest, now, read, sha, write
from _shared.pca9_followup import DimensionStates


def specs(job, config):
    geometries = range(1) if job["kind"] == "risk_only" and job["method"] in ["sg", "qra"] else range(len(config["geometries"]))
    strengths = [0.] if job["method"] == "baseline" else config["lambdas"]
    return [dict(geometry=g, **{"lambda": v}, C=c) for g in geometries for v in strengths for c in config["C_grid"]]


def states(output, job, values, g, config, test=False, scale=1.):
    part = "test" if test else "train_validation"
    directory = output / "states" / job["dataset"] / str(job["seed"]) / f"g{g}_s{scale:g}_{part}"
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "cache.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        receipt = directory / "complete.json"
        path = directory / "states.npz"
        if receipt.exists():
            if sha(path) != read(receipt)["sha256"]:
                raise RuntimeError("State cache changed")
            with np.load(path, allow_pickle=False) as data:
                return {key: data[key] for key in data.files}
        if (directory / "started.json").exists():
            raise RuntimeError("Incomplete state cache preserved; use a new run, do not silently retry")
        write(directory / "started.json", dict(utc=now()), True)
        geometry = config["geometries"][g]
        engine = DimensionStates(7, geometry["alpha"], geometry["reps"])
        result = {p: engine(scale * values["angles_" + p]) for p in (["gate"] if test else ["train", "tune"])}
        for data in result.values():
            np.testing.assert_allclose(np.sum(abs(data)**2, axis=1), 1., atol=2e-10)
        np.savez_compressed(path, **result)
        write(receipt, dict(utc=now(), sha256=sha(path), qubits=7, dtype="complex128"), True)
        return result


def ranks(values, job, part, config):
    return np.full(len(values[part]), .5) if job["method"] == "baseline" else core.ranks(values, job, part, config)


def memory_guard(rows, validation_rows, limit_gib):
    required = (2 * rows * rows * 8 + rows * validation_rows * 8) / 2**30 + 2
    if required > limit_gib:
        raise MemoryError(f"Conservative exact-Gram working budget {required:.2f}GiB exceeds --memory-limit-gib {limit_gib}")
    available = psutil.virtual_memory().available / 2**30
    for root in [Path("/sys/fs/cgroup")]:
        if (root / "memory.max").exists() and (root / "memory.current").exists():
            cap = (root / "memory.max").read_text().strip()
            if cap != "max":
                available = min(available, (int(cap) - int((root / "memory.current").read_text())) / 2**30)
    if available < required + 2:
        raise MemoryError("Insufficient available host/cgroup memory plus 2GiB reserve; lower workers or use another machine")


def matrices(output, job, trial, config, values, state, left="tune", scale=1., gamma_override=None):
    geometry = config["geometries"][trial["geometry"]]
    q = {p: ranks(values, job, p, config) for p in ["train", left]}
    gamma = core.gamma_for(values["angles_train"], q["train"], trial["lambda"], geometry, job["normalization"]) if gamma_override is None else gamma_override
    x = {p: core.kernel_values(scale * values["angles_" + p], None if state is None else state[p], q[p], job["method"],
                              trial["lambda"], job["kernel"], job["normalization"]) for p in q}
    cross, timing = core.kernel_matrix(x[left], x["train"], job["kernel"], gamma, q[left], q["train"],
                                      job["method"], trial["lambda"], gpu=config["device"] == "cuda")
    return cross, gamma, timing, x, q


def save_candidate(folder, key, model, score, y, config, details, probability=False):
    path = folder / (key + ".joblib")
    joblib.dump(model, path, compress=3)
    np.save(folder / (key + ".npy"), score, allow_pickle=False)
    return dict(model_key=key, model_sha256=sha(path), validation_score_sha256=sha(folder / (key + ".npy")),
        thresholds={str(rho): core.threshold(y, score, rho, default=1 / (rho + 1) if probability else 0.) for rho in config["cost_ratios"]}, **details)


def fit_kernels(output, folder, job, config, values):
    memory_guard(len(values["train"]), len(values["tune"]), config["memory_limit_gib"])
    planned, rows, timings = specs(job, config), [], []
    for g in range(len(config["geometries"])):
        state = states(output, job, values, g, config) if job["kernel"] == "QSVC" else None
        for strength in sorted({v["lambda"] for v in planned if v["geometry"] == g}):
            trial = dict(geometry=g, **{"lambda": strength}, C=0.)
            cross, gamma, cross_time, x, q = matrices(output, job, trial, config, values, state)
            gram, gram_time = core.kernel_matrix(x["train"], x["train"], job["kernel"], gamma, q["train"], q["train"],
                                                 job["method"], strength, gpu=config["device"] == "cuda")
            np.testing.assert_allclose(np.diag(gram), 1., atol=2e-9)
            timings.append(dict(geometry=g, **{"lambda": strength}, train_gram=gram_time, validation_gram=cross_time))
            for c in config["C_grid"]:
                can_fit(output)
                trial["C"] = c
                model = SVC(kernel="precomputed", C=c, class_weight="balanced", cache_size=256, tol=.001, max_iter=-1)
                tick = time.perf_counter()
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    model.fit(gram, values["y_train"])
                if model.fit_status_:
                    raise RuntimeError("SVC did not converge")
                fitted = time.perf_counter() - tick
                score = model.decision_function(cross)
                rows.append(save_candidate(folder, core.trial_key(trial), model, score, values["y_tune"], config,
                    dict(**trial, gamma=gamma, fit_seconds=fitted, iterations=model.n_iter_.tolist(), warnings=[str(w.message) for w in caught])))
            del cross, gram, x
    return rows, timings, len(rows)


def fit_risk(output, folder, job, config, values):
    rows = []
    q = {p: core.ranks(values, job, p, config) for p in ["train", "tune"]}
    for trial in specs(job, config):
        can_fit(output)
        gamma = core.gamma_for(values["angles_train"], q["train"], trial["lambda"], config["geometries"][trial["geometry"]], "reference7")
        x = {p: core.risk_features(q[p], trial["lambda"], job["method"]) for p in q}
        model = SVC(kernel="rbf" if job["method"] == "rra" else "linear", gamma=gamma, C=trial["C"],
                    class_weight="balanced", cache_size=256, tol=.001, max_iter=-1)
        tick = time.perf_counter()
        model.fit(x["train"], values["y_train"])
        if model.fit_status_:
            raise RuntimeError("Risk-only SVC did not converge")
        fitted = time.perf_counter() - tick
        rows.append(save_candidate(folder, core.trial_key(trial), model, model.decision_function(x["tune"]), values["y_tune"], config,
                    dict(**trial, gamma=gamma, fit_seconds=fitted)))
    return rows, [], len(rows)


def fit_references(output, folder, job, config, values):
    rows, fits = [], 0
    y = values["y_train"]
    for raw in [False, True]:
        train, tune = [values[("raw_" if raw else "") + p] for p in ["train", "tune"]]
        for learner, depth in [("RF", 6), ("RF", None), ("XGBoost", 3), ("XGBoost", 6)]:
            can_fit(output)
            model = RandomForestClassifier(n_estimators=200, max_depth=depth, class_weight="balanced", n_jobs=1, random_state=job["seed"]) if learner == "RF" else \
                XGBClassifier(n_estimators=200, max_depth=depth, learning_rate=.05, tree_method="hist", n_jobs=1,
                    random_state=job["seed"], eval_metric="logloss", scale_pos_weight=float(sum(y == 0) / sum(y == 1)))
            tick = time.perf_counter()
            model.fit(train, y)
            fitted = time.perf_counter() - tick
            key = f"reference_{len(rows)}"
            rows.append(save_candidate(folder, key, model, model.predict_proba(tune)[:, 1], values["y_tune"], config,
                dict(candidate_index=len(rows), source="fresh_tree", learner=learner, raw=raw, depth=depth, fit_seconds=fitted), True))
            fits += 1
    for prefix, raw in [("risk", False), ("raw_lr", True), ("gbdt", True)]:
        key, score = f"reference_{len(rows)}", values[prefix + "_tune"]
        np.save(folder / (key + ".npy"), score, allow_pickle=False)
        rows.append(dict(model_key=key, candidate_index=len(rows), source="fresh_teacher", score_prefix=prefix, raw=raw,
            validation_score_sha256=sha(folder / (key + ".npy")), thresholds={str(r): core.threshold(values["y_tune"], score, r, 1 / (r + 1)) for r in config["cost_ratios"]}))
    train, tune = values["raw_train"], values["raw_tune"]
    denominator = max(train.shape[1] * train.var(), 1e-12)
    for c in config["C_grid"]:
        for eta in config["native_eta_grid"]:
            can_fit(output)
            model = SVC(kernel="rbf", C=c, gamma=eta / denominator, class_weight="balanced", cache_size=256)
            tick = time.perf_counter()
            model.fit(train, y)
            if model.fit_status_:
                raise RuntimeError("Original-feature RBF did not converge")
            fitted = time.perf_counter() - tick
            key = f"reference_{len(rows)}"
            rows.append(save_candidate(folder, key, model, model.decision_function(tune), values["y_tune"], config,
                dict(candidate_index=len(rows), source="fresh_native_rbf", raw=True, C=c, eta=eta, gamma=eta / denominator, fit_seconds=fitted)))
            fits += 1
    return rows, [], fits


def train_job(output, index):
    output = Path(output)
    metadata = manifest(output)
    config, job = metadata["protocol"], metadata["groups"][index]
    can_fit(output)
    core.WORK = output
    folder = output / "jobs" / f"job_{index:04d}"
    if (folder / "complete.json").exists():
        complete = read(folder / "complete.json")
        for name, digest in complete["artifact_sha256"].items():
            if sha(folder / name) != digest:
                raise RuntimeError("Completed job changed")
        return index
    folder.mkdir(parents=True, exist_ok=False)
    write(folder / "started.json", dict(utc=now(), job=job), True)
    started = time.perf_counter()
    try:
        with threadpool_limits(limits=1):
            values, audit = arrays(output, job)
            if job["kind"] == "kernel":
                rows, timing, fits = fit_kernels(output, folder, job, config, values)
            elif job["kind"] == "risk_only":
                rows, timing, fits = fit_risk(output, folder, job, config, values)
            else:
                rows, timing, fits = fit_references(output, folder, job, config, values)
        write(folder / "complete.json", dict(utc=now(), job=job, rows=rows, new_fits=fits, kernel_timings=timing,
            elapsed_seconds=time.perf_counter() - started, peak_rss_gib=core.peak_gib(),
            artifact_sha256={p.name: sha(p) for p in folder.iterdir() if p.is_file()}), True)
        return index
    except Exception:
        write(folder / "failure.json", dict(utc=now(), traceback=traceback.format_exc(), automatic_retry=False), True)
        raise


def run(output, workers=1):
    metadata = manifest(output)
    can_fit(output)
    if workers < 1 or workers > 8:
        raise ValueError("Use 1 through 8 single-thread workers; one is the portable default")
    if workers == 1:
        for i in range(len(metadata["groups"])):
            train_job(output, i)
            print(f"completed job{i + 1}/{len(metadata['groups'])}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            pending, next_job = {}, 0
            while next_job < len(metadata["groups"]) or pending:
                while next_job < len(metadata["groups"]) and len(pending) < workers:
                    pending[pool.submit(train_job, output, next_job)] = next_job
                    next_job += 1
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                # An exception stops admission; the executor drains healthy active fits.
                for future in done:
                    print(f"completed job{future.result()}", flush=True)
                    del pending[future]
