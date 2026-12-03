"""Fresh train-only preprocessing and nested, cross-fitted risk estimators."""
import time

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from .common import arrays, can_fit, case_folder, core, manifest, now, sha, write
from _shared import controlled as base
from _shared import repeated_holdout as repeated
from _shared.angle_encoding import AngleEncoding
from _shared.pca9_followup import calibration_indices
from _shared.single_811 import split_indices


def teacher(X, y, seed, name):
    if name == "risk":
        return repeated.risk_estimator(X, seed, 7)
    model = XGBClassifier(n_estimators=160, max_depth=3, learning_rate=.05, n_jobs=1, tree_method="hist",
        eval_metric="logloss", random_state=seed, scale_pos_weight=float(sum(y == 0) / sum(y == 1))) if name == "gbdt" else \
        LogisticRegression(C=1., class_weight="balanced", max_iter=3000, random_state=seed)
    pipeline = Pipeline([("features", base.make_features(X)[:-1]), ("model", model)])
    return pipeline if name == "gbdt" else CalibratedClassifierCV(pipeline, method="sigmoid", ensemble=False,
        cv=StratifiedKFold(3, shuffle=True, random_state=seed), n_jobs=1)


def prepare_case(output, dataset, seed, data_dir):
    can_fit(output)
    folder = case_folder(output, dataset, seed)
    if (folder / "complete.json").exists():
        arrays(output, dict(dataset=dataset, seed=seed))
        return
    folder.mkdir(parents=True, exist_ok=False)
    write(folder / "started.json", dict(utc=now(), dataset=dataset, seed=seed), True)
    start = time.perf_counter()
    X, y, source = base.load_data(dataset, str(data_dir))
    split = split_indices(y, seed)
    fit = np.asarray(split["train"])
    transform = repeated.features(X, 7)
    train = transform.fit_transform(X.iloc[fit])
    encoder = AngleEncoding.fit(train, "linear_no_clip").parameters()
    values = dict(train=train, y_train=y[fit], y_tune=y[split["validation"]])
    held = dict(gate=transform.transform(X.iloc[split["test"]]), y_gate=y[split["test"]])
    values["tune"] = transform.transform(X.iloc[split["validation"]])
    for part, key in [("train", "train"), ("tune", "validation"), ("gate", "test")]:
        target = held if part == "gate" else values
        target["raw_" + part] = transform[:-1].transform(X.iloc[split[key]])
        target["angles_" + part] = np.pi * (target[part] - encoder["center"]) / encoder["scale"]
    joblib.dump(transform, folder / "features.joblib", compress=3)
    folds, all_teacher_folds = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(fit, y[fit])), {}
    teacher_times = []
    for name in ["risk", "raw_lr", "gbdt"]:
        scores = np.zeros(len(fit))
        records = []
        tick = time.perf_counter()
        for i, (a, b) in enumerate(folds):
            offset = seed + i + (1 if name == "risk" else 31)
            model = teacher(X, y[fit[a]], offset, name)
            model.fit(X.iloc[fit[a]], y[fit[a]])
            scores[b] = model.predict_proba(X.iloc[fit[b]])[:, 1]
            joblib.dump(model, folder / f"{name}_oof_{i}.joblib", compress=3)
            record = dict(train_ids=fit[a].tolist(), heldout_ids=fit[b].tolist(), estimator_seed=offset)
            if name != "gbdt":
                record["calibration_folds"] = calibration_indices(fit[a], y[fit[a]], offset)
            records.append(record)
        full_seed = seed if name == "risk" else seed + 37
        model = teacher(X, y[fit], full_seed, name)
        model.fit(X.iloc[fit], y[fit])
        joblib.dump(model, folder / f"{name}_full.joblib", compress=3)
        values[name + "_train"] = scores
        values[name + "_tune"] = model.predict_proba(X.iloc[split["validation"]])[:, 1]
        held[name + "_gate"] = model.predict_proba(X.iloc[split["test"]])[:, 1]
        for part in ["train", "tune", "gate"]:
            target = held if part == "gate" else values
            target[name + "_rank_" + part] = core.midrank(scores, target[name + "_" + part])
        all_teacher_folds[name] = dict(folds=records, final_seed=full_seed,
            final_calibration_folds=calibration_indices(fit, y[fit], full_seed) if name != "gbdt" else [])
        teacher_times.append(dict(teacher=name, pipeline_fit_calls=6, seconds=time.perf_counter() - tick))
    np.savez_compressed(folder / "train_validation.npz", **values)
    np.savez_compressed(folder / "test.npz", **held)
    write(folder / "split.json", split, True)
    write(folder / "oof.json", all_teacher_folds, True)
    write(folder / "audit.json", dict(dataset=dataset, seed=seed, source=source, encoder=encoder,
        pca_components=7, pca_variance=float(transform[-1].explained_variance_ratio_.sum()),
        train_rows=len(fit), validation_rows=len(values["tune"]), test_rows=len(held["gate"]),
        teacher_times=teacher_times, total_seconds=time.perf_counter() - start,
        label_scope="Source loading creates split labels; fitting uses training labels only, selection validation labels only. Test artifacts are sealed for downstream model fitting/selection."), True)
    write(folder / "complete.json", dict(utc=now(), sha256={p.name: sha(p) for p in folder.iterdir() if p.is_file()}), True)


def run(output):
    metadata = manifest(output)
    for dataset in metadata["datasets"]:
        for seed in metadata["seeds"]:
            prepare_case(output, dataset, seed, metadata["data_dir"])
            print(f"prepared {dataset} seed{seed}", flush=True)
