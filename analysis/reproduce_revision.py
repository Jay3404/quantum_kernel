"""Replay all published exact-revision seed differences and complete Holm families."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from .reproduce_aggregates import corrected_summary, holm, verify_manifest
except ImportError:
    from reproduce_aggregates import corrected_summary, holm, verify_manifest

ROOT = Path(__file__).resolve().parents[1]


def replay(root, output, check_manifest=True):
    root, output = Path(root).resolve(), Path(output).resolve()
    if output.is_relative_to(root / "results"):
        raise ValueError("Do not overwrite published results")
    if check_manifest:
        verify_manifest(root)
    source = root / "results/revision_exact"
    expected = pd.read_csv(source / "paired_statistics.csv", float_precision="round_trip")
    pairs = pd.read_csv(source / "paired_seed_differences.csv", float_precision="round_trip")
    metrics = pd.read_csv(source / "selected_seed_metrics.csv", float_precision="round_trip")
    assert len(expected) == 276 and len(pairs) == 2760 and len(metrics) == 4280
    assert expected.comparison_id.is_unique
    np.testing.assert_allclose(metrics.cost, metrics.rho * metrics.fn + metrics.fp, atol=1e-10, rtol=0.)
    rows = []
    for saved in expected.itertuples():
        data = pairs[pairs.comparison_id == saved.comparison_id].sort_values("seed")
        assert data.seed.tolist() == list(range(10, 101, 10))
        np.testing.assert_allclose(data.difference, data.left_cost - data.right_cost, atol=1e-10, rtol=0.)
        stats = corrected_summary(data.difference)
        for name, value in stats.items():
            np.testing.assert_allclose(value, getattr(saved, name), atol=1e-9, rtol=1e-9, equal_nan=True)
        np.testing.assert_allclose([data.left_cost.mean(), data.right_cost.mean()], [saved.left_mean, saved.right_mean], atol=1e-9, rtol=0.)
        rows.append(dict(comparison_id=saved.comparison_id, family=saved.family, **stats))
    computed = pd.DataFrame(rows)
    for family, group in computed.groupby("family", sort=False):
        assert len(group) == int(family.rsplit("Holm", 1)[1])
        p = holm(group.raw_p)
        np.testing.assert_allclose(p, expected.loc[group.index, "adjusted_p"], atol=1e-9, rtol=1e-9)
        computed.loc[group.index, "adjusted_p"] = p
    computed["adjusted_p_joint_Holm276"] = holm(computed.raw_p)
    np.testing.assert_allclose(computed.adjusted_p_joint_Holm276, expected.adjusted_p_joint_Holm276, atol=1e-9, rtol=1e-9)
    historical = pd.read_csv(source / "all_cost_sensitivity_Holm936.csv", float_precision="round_trip")
    assert len(historical) == 936 and historical.comparison_id.is_unique
    new_p = computed.set_index("comparison_id").raw_p
    historical.loc[historical.comparison_id.isin(new_p.index), "raw_p"] = historical.loc[historical.comparison_id.isin(new_p.index), "comparison_id"].map(new_p)
    p936 = holm(historical.raw_p)
    np.testing.assert_allclose(p936, historical.adjusted_p_sensitivity_Holm936, atol=1e-9, rtol=1e-9)
    geometry = pd.read_csv(source / "matched_geometry_primary.csv")
    assert len(geometry) == 160
    np.testing.assert_allclose(geometry.matched_backbone_cost_reduction, geometry.matched_backbone_cost - geometry.actual_cost, atol=1e-10)
    np.testing.assert_allclose(geometry.matched_shuffled_cost_reduction, geometry.trained_matched_shuffled_cost - geometry.actual_cost, atol=1e-10)
    assert int(((geometry.alignment_actual_delta > 0) & (geometry.matched_backbone_cost_reduction < 0)).sum()) == 28
    output.mkdir(parents=True, exist_ok=True)
    computed.to_csv(output / "paired_statistics.csv", index=False)
    historical.assign(adjusted_p_sensitivity_Holm936=p936).to_csv(output / "all_cost_sensitivity_Holm936.csv", index=False)
    receipt = dict(status="passed", paired_comparisons=276, seed_pairs=2760, locked_metric_rows=4280,
        complete_families=[176, 100, 276, 936], matched_geometry_contexts=160, new_fits=0,
        scope="Replays supplied seed differences and costs, not customer-level predictions or training. Historical660raw p-values are supplied legacy results; the276new ones are recalculated.")
    (output / "replay_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    print(json.dumps(replay(ROOT, parser.parse_args().output_dir), indent=2))
