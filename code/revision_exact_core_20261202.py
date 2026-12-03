"""Exact-kernel revision primitives; no surrogate model or landmark approximation."""
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import resource
import time

import numpy as np

WORK = Path(__file__).resolve().parents[1]
PARENT = Path("/workspace/quantum_kernel")
PROTOCOL = WORK / "docs/cmc_revision_full_exact_protocol_20261202.json"
OUTPUT = WORK / "results/cmc_revision_full_exact_20261202"
PARTS = ("train", "tune", "gate")


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value, exclusive=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    def plain(x):
        if isinstance(x, dict):
            return {str(k): plain(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [plain(v) for v in x]
        if isinstance(x, np.generic):
            x = x.item()
        return None if isinstance(x, float) and not np.isfinite(x) else x
    payload = json.dumps(plain(value), indent=2, allow_nan=False) + "\n"
    if exclusive:
        with path.open("x") as stream:
            stream.write(payload)
    else:
        temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
        temporary.write_text(payload)
        temporary.replace(path)


def peak_gib():
    scale = 2**30 if __import__("sys").platform == "darwin" else 2**20
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / scale


def assert_can_fit(output=OUTPUT):
    assert not (output / "selection_lock.json").exists() and not (output / "test_release.json").exists()


def threshold(y, score, rho, default=0.):
    y, score = np.asarray(y), np.asarray(score, dtype=float)
    assert y.ndim == 1 and score.shape == y.shape and len(y) and np.isfinite(score).all() and np.isin(y, [0, 1]).all()
    order = np.argsort(-score, kind="stable")
    values = score[order]
    ends = np.r_[np.flatnonzero(values[1:] != values[:-1]), len(y) - 1]
    cuts = np.r_[np.nextafter(values[0], np.inf), values[ends]]
    fn = np.r_[y.sum(), y.sum() - np.cumsum(y[order])[ends]]
    fp = np.r_[0, np.cumsum(1 - y[order])[ends]]
    costs = rho * fn + fp
    eligible = np.flatnonzero(costs == costs.min())
    index = eligible[np.argmin(abs(cuts[eligible] - default))]
    return dict(threshold=float(cuts[index]), cost=int(costs[index]), fn=int(fn[index]), fp=int(fp[index]))


def metrics(y, score, cut, rho):
    y, score = np.asarray(y), np.asarray(score)
    prediction = score >= cut
    fn, fp = int(sum((y == 1) & ~prediction)), int(sum((y == 0) & prediction))
    tp, tn = int(sum((y == 1) & prediction)), int(sum((y == 0) & ~prediction))
    return dict(cost=rho * fn + fp, cost_per_customer=(rho * fn + fp) / len(y), fn=fn, fp=fp, tp=tp, tn=tn,
                recall=tp / (tp + fn), f1=2 * tp / (2 * tp + fn + fp) if tp else 0.,
                balanced_accuracy=.5 * (tp / (tp + fn) + tn / (tn + fp)), n_eval=len(y))


def midrank(reference, values):
    reference = np.sort(np.asarray(reference))
    return (np.searchsorted(reference, values, "left") + np.searchsorted(reference, values, "right")) / (2 * len(reference))


def case_key(job):
    return "__".join(str(job.get(k, "none")) for k in ["kind", "dataset", "seed", "kernel", "method", "teacher", "arm", "draw", "normalization"])


def plan(config):
    jobs = []
    def add(kind, d, s, k="none", method="none", teacher="none", arm="actual", draw=0, normalization="reference7"):
        jobs.append(dict(kind=kind, dataset=d, seed=s, kernel=k, method=method, teacher=teacher, arm=arm, draw=draw, normalization=normalization))
    for d in config["datasets"]:
        for s in config["seeds"]:
            for k in config["kernels"]:
                add("kernel", d, s, k, "baseline")
                for method in config["methods"]:
                    add("kernel", d, s, k, method, "gbdt")
                    for draw in ([1, 2, 3] if d in config["large_datasets"] else [1]):
                        add("kernel", d, s, k, method, "gbdt", "shuffled", draw)
                    if d in config["large_datasets"]:
                        add("kernel", d, s, k, method, "raw_lr")
                if d in config["large_datasets"]:
                    for draw in config["random_draws"]:
                        add("kernel", d, s, k, "ra", "random", "random", draw)
            add("kernel", d, s, "RBF-SVM", "baseline", normalization="augmented8")
            add("kernel", d, s, "RBF-SVM", "ra", "gbdt", normalization="augmented8")
            for teacher in (["gbdt", "raw_lr"] if d in config["large_datasets"] else ["gbdt"]):
                for form in ["sg", "qra", "rra"]:
                    add("risk_only", d, s, form, form, teacher)
            add("reference", d, s)
    first = next(j for j in jobs if j["kind"] == "kernel" and j["dataset"] == "taiwan" and j["seed"] == 10 and j["kernel"] == "QSVC" and j["method"] == "baseline")
    jobs.remove(first)
    jobs.insert(0, first)
    assert len(jobs) == 1060 and len({case_key(j) for j in jobs}) == 1060
    return jobs


def specs(job, config):
    if job["kind"] == "reference":
        return []
    geometries = range(1) if job["kind"] == "risk_only" and job["method"] in ["sg", "qra"] else range(3)
    strengths = [0.] if job["method"] == "baseline" else config["lambdas"]
    return [dict(geometry=g, **{"lambda": strength}, C=c) for g in geometries for strength in strengths for c in config["C_grid"]]


def trial_key(spec):
    return f'g{spec["geometry"]}_l{spec["lambda"]:g}_c{spec["C"]:g}'


def folder_for(job, config):
    return PARENT / "code/results" / config["parent_run"] / "full/prepared" / job["dataset"] / f'seed_{job["seed"]:04d}'


def arrays_for(job, config, parts=("train", "tune"), raw=False):
    if "gate" in parts:
        assert (OUTPUT / "selection_lock.json").exists() and (OUTPUT / "test_release.json").exists()
    folder = folder_for(job, config)
    audit = read(folder / "audit.json")
    keys = [p for p in parts]
    for p in parts:
        keys += [f"raw_lr_{p}", f"gbdt_{p}", f"risk_{p}", f"raw_lr_rank_{p}", f"gbdt_rank_{p}"]
        if p != "gate":
            keys.append("y_" + p)
        if raw:
            keys.append("raw_" + p)
    with np.load(folder / "inputs.npz", allow_pickle=False) as archive:
        arrays = {k: archive[k] for k in keys}
    assert audit["encoder"]["mode"] == "linear_no_clip"
    for p in parts:
        arrays["angles_" + p] = np.pi * (arrays[p] - audit["encoder"]["center"]) / audit["encoder"]["scale"]
    return arrays, audit


def ranks(arrays, job, part, config):
    if job["arm"] == "random":
        stamp = [20261022, config["datasets"].index(job["dataset"]), job["seed"], job["draw"], PARTS.index(part)]
        return np.random.default_rng(np.random.SeedSequence(stamp)).uniform(size=len(arrays[part]))
    q = arrays[job["teacher"] + "_rank_" + part].copy()
    if job["arm"] == "shuffled":
        offset = config["shuffle_offsets"][job["draw"] - 1]
        q = q[np.random.default_rng(job["seed"] + offset + PARTS.index(part)).permutation(len(q))]
    return q


def risk_features(q, strength, form):
    q = np.asarray(q)
    if form == "sg":
        gate = np.column_stack([1 - q, q])
        gate /= np.linalg.norm(gate, axis=1, keepdims=True)
        return np.column_stack([np.full(len(q), np.sqrt(1 - strength)), np.sqrt(strength) * gate])
    theta = np.pi * strength * (q - .5)
    if form == "qra":
        return np.column_stack([np.ones(len(q)), np.cos(theta), np.sin(theta)]) / np.sqrt(2)
    assert form == "rra"
    return theta[:, None]


def gamma_for(angles, q, strength, geometry, normalization):
    values = angles if normalization == "reference7" else np.column_stack([angles, np.pi * strength * (q - .5)])
    dimension = 7 if normalization == "reference7" else 8
    return geometry["gamma_factor"] / max(dimension * values.var(), 1e-12)


def cached_states(arrays, audit, job, geometry_index, config, parts, output=OUTPUT):
    from _shared.pca9_followup import DimensionStates
    geometry = config["geometries"][geometry_index]
    group = "gate" if parts == ("gate",) else "train_tune"
    assert parts in [("gate",), ("train", "tune")]
    if group == "gate":
        assert (output / "test_release.json").exists()
    directory = output / "state_cache" / job["dataset"] / f'seed_{job["seed"]:04d}' / f"g{geometry_index}_{group}"
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "cache.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        receipt_path = directory / "complete.json"
        if receipt_path.exists():
            receipt = read(receipt_path)
            assert receipt["input_sha256"] == audit["input_sha256"] and receipt["geometry"] == geometry
            assert sha(directory / "states.npz") == receipt["states_sha256"]
            with np.load(directory / "states.npz", allow_pickle=False) as archive:
                states = {p: archive[p] for p in parts}
            return states, dict(reused=True, creator_seconds=receipt["seconds"], input_rows={p: len(states[p]) for p in parts})
        assert not (directory / "started.json").exists() and not (directory / "failure.json").exists(), "Preserve interrupted/failed state preparation"
        write(directory / "started.json", {"utc": now(), "pid": os.getpid(), "parts": parts}, True)
        tick = time.perf_counter()
        try:
            engine = DimensionStates(7, geometry["alpha"], geometry["reps"])
            states = {p: engine(arrays["angles_" + p]) for p in parts}
            for values in states.values():
                np.testing.assert_allclose(np.sum(abs(values) ** 2, axis=1), 1., atol=2e-10)
            seconds = time.perf_counter() - tick
            temporary = directory / "states.tmp.npz"
            np.savez_compressed(temporary, **states)
            temporary.replace(directory / "states.npz")
            write(receipt_path, {"utc": now(), "input_sha256": audit["input_sha256"], "geometry": geometry,
                  "parts": parts, "seconds": seconds, "states_sha256": sha(directory / "states.npz"),
                  "dtype": "complex128", "base_qubits": 7}, True)
            return states, dict(reused=False, creator_seconds=seconds, input_rows={p: len(states[p]) for p in parts})
        except Exception:
            write(directory / "failure.json", {"utc": now(), "automatic_retry": False}, True)
            raise


def kernel_values(angles, states, q, method, strength, kernel, normalization):
    if kernel == "QSVC":
        if method == "ra":
            theta = np.pi * strength * (q - .5)
            auxiliary = np.column_stack([np.cos(theta / 2), np.sin(theta / 2)])
            return np.einsum("ni,nj->nij", states, auxiliary).reshape(len(states), -1)
        return states
    if method == "ra" or normalization == "augmented8":
        return np.column_stack([angles, np.pi * strength * (q - .5)])
    return angles


def kernel_matrix(left, right, kind, gamma, q_left, q_right, method, strength, gpu=True):
    started = time.perf_counter()
    result = np.empty((len(left), len(right)), dtype=np.float64)
    def gate(q):
        x = np.column_stack([1 - q, q])
        return x / np.linalg.norm(x, axis=1, keepdims=True)
    pool_peak, used_peak, wait = 0, 0, 0.
    if gpu:
        import cupy as cp
        path = WORK / "operations/revision_gpu0.lock"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as handle, cp.cuda.Device(0):
            begin = time.perf_counter()
            fcntl.flock(handle, fcntl.LOCK_EX)
            wait = time.perf_counter() - begin
            try:
                b = cp.asarray(right)
                right_gate = cp.asarray(gate(q_right)) if method == "sg" else None
                for start in range(0, len(left), 512):
                    a = cp.asarray(left[start:start + 512])
                    if kind == "QSVC":
                        value = cp.clip(cp.abs(a @ b.conj().T) ** 2, 0, 1)
                    else:
                        distance = cp.maximum(cp.sum(a * a, 1)[:, None] + cp.sum(b * b, 1)[None, :] - 2 * a @ b.T, 0.)
                        value = cp.exp(-gamma * distance)
                        del distance
                    if method == "sg":
                        left_gate = cp.asarray(gate(q_left[start:start + len(a)]))
                        multiplier = (1 - strength) + strength * (left_gate @ right_gate.T)
                        value *= multiplier
                        del left_gate, multiplier
                    result[start:start + len(a)] = cp.asnumpy(value)
                    pool_peak = max(pool_peak, cp.get_default_memory_pool().total_bytes())
                    free, total = cp.cuda.runtime.memGetInfo()
                    used_peak = max(used_peak, total - free)
                    del a, value
                del b, right_gate
                cp.get_default_memory_pool().free_all_blocks()
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)
    else:
        for start in range(0, len(left), 512):
            a = left[start:start + 512]
            if kind == "QSVC":
                value = np.clip(abs(a @ right.conj().T) ** 2, 0, 1)
            else:
                distance = np.maximum(np.sum(a * a, 1)[:, None] + np.sum(right * right, 1)[None, :] - 2 * a @ right.T, 0.)
                value = np.exp(-gamma * distance)
            if method == "sg":
                value *= (1 - strength) + strength * (gate(q_left[start:start + len(a)]) @ gate(q_right).T)
            result[start:start + len(a)] = value
    return result, dict(seconds=time.perf_counter() - started, lock_wait_seconds=wait, dtype="float64", rows=len(left),
                        columns=len(right), bytes=result.nbytes, batch_rows=512, gpu=gpu,
                        process_allocator_reserved_high_water_bytes=pool_peak, sampled_device_used_max_bytes=used_peak,
                        memory_scope="CuPy process allocation-reserved high water; sampled whole MIG-device usage, not isolated process VRAM")
