"""Statistics and matched-kernel geometry from a newly fitted public run."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import train_test_split

from .common import arrays, core, manifest, now, read, sha, write
from .train import ranks, states
from analyze_pca7_professor_comments import kernel_metrics, risk_factor


def require_validation(output):
    paths = [output / name for name in ["validation_selected.json", "validation_all_candidates.json"]]
    if not any(p.exists() and read(p)["status"] == "passed" for p in paths):
        raise RuntimeError("Validate saved models before producing result summaries")


def summarize(output):
    require_validation(output)
    metadata = manifest(output)
    target = output / "summary"
    target.mkdir(exist_ok=False)
    frame = pd.read_csv(output / "selected_seed_metrics.csv", keep_default_na=False, float_precision="round_trip")
    for col in ["kind", "kernel", "method", "teacher", "arm", "normalization"]:
        frame["context_" + col] = [metadata["groups"][int(i)][col] for i in frame.context_job]
    keys = ["dataset", "context_kind", "context_kernel", "context_method", "context_teacher", "context_arm", "context_normalization", "role", "rho"]
    rows = []
    for key, group in frame.groupby(keys, sort=False, dropna=False):
        entry = dict(zip(keys, key))
        seeds = group.groupby("seed").mean(numeric_only=True)
        entry["n_seeds"] = len(seeds)
        for metric in ["cost", "validation_cost", "cost_per_customer", "fn", "fp", "recall", "f1", "balanced_accuracy"]:
            entry[metric + "_mean"] = seeds[metric].mean()
            entry[metric + "_sd"] = seeds[metric].std(ddof=1)
        rows.append(entry)
    pd.DataFrame(rows).to_csv(target / "metric_summary.csv", index=False)
    if metadata["full_study"]:
        from analyze_revision_full_exact_20261202 import collect
        statistics, pairs = collect(metadata, frame)
        statistics.to_csv(target / "paired_statistics.csv", index=False)
        pairs.to_csv(target / "paired_seed_differences.csv", index=False)
        scope = "Complete276contrasts: primaryHolm176, sensitivityHolm100, jointHolm276"
    else:
        scope = "Partial or smoke run: descriptive summaries only; no partial-family p-values"
    write(target / "receipt.json", dict(status="passed", utc=now(), inference_scope=scope, source_metrics_sha256=sha(output / "selected_seed_metrics.csv")), True)
    print(scope, flush=True)


def diagnostics(base, q, selected, job, gamma, y):
    factor = risk_factor(q, selected["lambda"], job["kernel"], "gbdt_soft_gate" if job["method"] == "sg" else "gbdt_rank_append", gamma)
    result = kernel_metrics(base * factor, y)
    return dict(alignment=result["centered_label_alignment"], effective_rank=result["entropy_effective_rank"])


def geometry(output):
    require_validation(output)
    metadata = manifest(output)
    config = metadata["protocol"]
    target = output / "geometry"
    target.mkdir(exist_ok=False)
    lock = read(output / "selection_lock.json")
    costs = pd.read_csv(output / "selected_seed_metrics.csv", keep_default_na=False)
    primary, sensitivity = [], []
    for choice in lock["choices"]:
        job = metadata["groups"][choice["job_index"]]
        if not (choice["role"] == "selected" and choice["rho"] == 5 and job["kind"] == "kernel" and
                job["teacher"] == "gbdt" and job["arm"] == "actual" and job["normalization"] == "reference7"):
            continue
        values, audit = arrays(output, job)
        held, _ = arrays(output, job, test=True)
        values.update(held)
        trial = next(r for r in read(output / "jobs" / f"job_{choice['job_index']:04d}/complete.json")["rows"] if r["model_key"] == choice["model_key"])
        g, q, y = trial["geometry"], values["gbdt_rank_gate"], values["y_gate"]
        gamma = trial["gamma"]
        if job["kernel"] == "QSVC":
            state = states(output, job, values, g, config, test=True)["gate"]
            base = np.clip(abs(state @ state.conj().T)**2, 0, 1)
        else:
            from scipy.spatial.distance import cdist
            base = np.exp(-gamma * cdist(values["angles_gate"], values["angles_gate"], "sqeuclidean"))
        matched = costs[(costs.context_job == choice["job_index"]) & (costs.rho == 5)]
        actual_cost = matched[matched.role == "selected"].cost.item()
        backbone_cost = matched[matched.role == "matched_backbone"].cost.item()
        controls = matched[matched.role == "matched_shuffled"].set_index("draw").cost.to_dict()
        common = dict(dataset=job["dataset"], seed=job["seed"], kernel=job["kernel"], method=job["method"],
                      actual_cost=actual_cost, matched_backbone_cost=backbone_cost, matched_backbone_cost_reduction=backbone_cost - actual_cost)
        def record(positions, draw, offset):
            shuffled = q[np.random.default_rng(job["seed"] + offset + 2).permutation(len(q))]
            gram, labels = base[np.ix_(positions, positions)], y[positions]
            b = kernel_metrics(gram, labels)
            a = diagnostics(gram, q[positions], trial, job, gamma, labels)
            s = diagnostics(gram, shuffled[positions], trial, job, gamma, labels)
            result = dict(**common, n_subset=len(positions), draw=draw,
                alignment_base=b["centered_label_alignment"], alignment_actual=a["alignment"], alignment_shuffled=s["alignment"],
                alignment_actual_delta=a["alignment"] - b["centered_label_alignment"],
                alignment_actual_minus_shuffled=a["alignment"] - s["alignment"],
                effective_rank_base=b["entropy_effective_rank"], effective_rank_actual=a["effective_rank"], effective_rank_shuffled=s["effective_rank"],
                effective_rank_actual_delta=a["effective_rank"] - b["entropy_effective_rank"],
                effective_rank_actual_minus_shuffled=a["effective_rank"] - s["effective_rank"],
                trained_matched_shuffled_cost=controls.get(draw),
                matched_shuffled_cost_reduction=None if draw not in controls else controls[draw] - actual_cost)
            return result
        positions = np.linspace(0, len(y) - 1, min(len(y), 256), dtype=int)
        primary_draws = sorted(controls)
        cases = [record(positions, draw, config["shuffle_offsets"][draw - 1]) for draw in primary_draws]
        row = dict(common, n_subset=len(positions))
        for key in cases[0]:
            if key not in [*common, "n_subset", "draw"]:
                row[key] = np.mean([c[key] for c in cases])
        primary.append(row)
        sizes = [128, 256, 512] if job["dataset"] in config["large_datasets"] else [50, 80, 100]
        for size in sizes:
            for subset_seed in [17011, 27011, 37011]:
                positions = np.arange(len(y)) if size == len(y) else train_test_split(np.arange(len(y)), train_size=size,
                    stratify=y, random_state=job["seed"] + subset_seed)[0]
                for draw, offset in enumerate(config["shuffle_offsets"], 1):
                    sensitivity.append(dict(**record(np.sort(positions), draw, offset), subset_seed=subset_seed))
    pd.DataFrame(primary).to_csv(target / "matched_geometry_primary.csv", index=False)
    cases = pd.DataFrame(sensitivity)
    cases.to_csv(target / "subset_permutation_cases.csv", index=False)
    fields = [c for c in cases if c.startswith(("alignment_", "effective_rank_"))]
    keys = ["dataset", "kernel", "method", "n_subset"]
    means = cases.groupby(keys + ["seed"], as_index=False)[fields].mean()
    means.to_csv(target / "subset_permutation_seed_means.csv", index=False)
    summary = means.groupby(keys)[fields].agg(["mean", "std"]).reset_index()
    summary.columns = ["_".join(filter(None, column)) for column in summary.columns]
    summary.to_csv(target / "subset_permutation_summary.csv", index=False)
    correlations = []
    for key, g in pd.DataFrame(primary).groupby(["dataset", "kernel", "method"]):
        for diagnostic, endpoint in [("alignment_actual_delta", "matched_backbone_cost_reduction"),
                                     ("effective_rank_actual_delta", "matched_backbone_cost_reduction"),
                                     ("alignment_actual_minus_shuffled", "matched_shuffled_cost_reduction"),
                                     ("effective_rank_actual_minus_shuffled", "matched_shuffled_cost_reduction")]:
            correlations.append(dict(zip(["dataset", "kernel", "method"], key), diagnostic=diagnostic, target=endpoint,
                spearman_rho=float(spearmanr(g[diagnostic], g[endpoint]).statistic) if len(g) > 1 else np.nan,
                n_outer_splits=len(g), descriptive_only=True))
    pd.DataFrame(correlations).to_csv(target / "descriptive_correlations.csv", index=False)
    write(target / "receipt.json", dict(status="passed", utc=now(), primary_contexts=len(primary), sensitivity_cases=len(sensitivity),
                                        centered_alignment=True, uncentered_effective_rank=True, new_fits=0), True)
