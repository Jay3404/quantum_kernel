"""Contracts for the public raw-data path, independent of private experiment files."""
import json
import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np

from analysis.reproduce_revision import replay
from reproduction.common import ROOT, core


class PortableContracts(unittest.TestCase):
    def test_public_scope_is_only_cmc(self):
        import pandas as pd
        from reproduction.common import DATASETS
        self.assertEqual(DATASETS, ["german_numeric", "south_german", "hmeq", "taiwan"])
        public = json.loads((ROOT / "PUBLIC_MANIFEST.json").read_text())["files"]
        allowed = {".github", ".gitignore", "LICENSE", "README.md", "analysis", "code", "data", "docs",
                   "environments", "reproduction", "requirements.txt", "results", "tests"}
        self.assertTrue({Path(p).parts[0] for p in public}.issubset(allowed))
        for name in public:
            if name.endswith(".csv"):
                frame = pd.read_csv(ROOT / name)
                if "dataset" in frame:
                    self.assertTrue(set(frame.dataset.dropna()).issubset(set(DATASETS)), name)

    def test_recorded_full_grid(self):
        config = json.loads((ROOT / "docs/cmc_revision_full_exact_protocol_20261202.json").read_text())
        self.assertEqual(len(core.plan(config)), 1060)
        self.assertEqual(len(config["lambdas"]), 20)
        self.assertEqual(len(config["C_grid"]) * len(config["geometries"]) * len(config["lambdas"]), 180)

    def test_all_positive_risk_factors_and_constant_identity(self):
        q = np.linspace(0, 1, 11)
        for method in ["sg", "qra"]:
            x = core.risk_features(q, .5, method)
            np.testing.assert_allclose(np.diag(x @ x.T), 1.)
            self.assertGreaterEqual(np.linalg.eigvalsh(x @ x.T).min(), -1e-12)
        angles = np.arange(77, dtype=float).reshape(11, 7) / 100
        q = np.full(11, .5)
        baseline, _ = core.kernel_matrix(angles, angles, "RBF-SVM", .1, q, q, "baseline", 0., gpu=False)
        gate, _ = core.kernel_matrix(angles, angles, "RBF-SVM", .1, q, q, "sg", .7, gpu=False)
        np.testing.assert_allclose(baseline, gate, atol=1e-12)

    def test_append_rbf_matches_product(self):
        rng = np.random.default_rng(193)
        a, q, v, gamma = rng.normal(size=(9, 7)), rng.uniform(size=9), .35, .4
        appended = core.kernel_values(a, None, q, "ra", v, "RBF-SVM", "reference7")
        observed, _ = core.kernel_matrix(appended, appended, "RBF-SVM", gamma, q, q, "ra", v, gpu=False)
        base, _ = core.kernel_matrix(a, a, "RBF-SVM", gamma, q, q, "baseline", 0., gpu=False)
        expected = base * np.exp(-gamma * (np.pi * v * (q[:, None] - q[None, :]))**2)
        np.testing.assert_allclose(observed, expected, atol=2e-14)

    def test_threshold_includes_all_negative_and_ties(self):
        y = np.array([0, 1, 0, 1])
        score = np.array([.3, .3, -.1, -.1])
        for rho in [2, 5]:
            chosen = core.threshold(y, score, rho)
            cuts = [np.nextafter(score.max(), np.inf), *np.unique(score)]
            self.assertEqual(chosen["cost"], min(core.metrics(y, score, c, rho)["cost"] for c in cuts))

    def test_exact_revision_aggregate_replay(self):
        with tempfile.TemporaryDirectory() as directory:
            receipt = replay(ROOT, Path(directory), check_manifest=False)
            self.assertEqual(receipt["paired_comparisons"], 276)

    def test_training_is_blocked_after_lock(self):
        from reproduction.common import can_fit
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            can_fit(root)
            (root / "selection_lock.json").write_text("{}")
            with self.assertRaises(RuntimeError):
                can_fit(root)

    @unittest.skipUnless(importlib.util.find_spec("sklearn"), "Full fitting environment supplies sklearn")
    def test_full_statistic_catalog_maps_to_seed_metrics(self):
        import pandas as pd
        from analyze_revision_full_exact_20261202 import collect
        folder = ROOT / "results/revision_exact"
        design = json.loads((folder / "design.json").read_text())
        frame = pd.read_csv(folder / "selected_seed_metrics.csv", keep_default_na=False)
        statistics, pairs = collect(design, frame)
        expected = pd.read_csv(folder / "paired_statistics.csv")
        self.assertEqual(len(statistics), 276)
        self.assertEqual(len(pairs), 2760)
        self.assertEqual(statistics.comparison_id.tolist(), expected.comparison_id.tolist())
        np.testing.assert_allclose(statistics.mean_difference, expected.mean_difference, atol=1e-10)
        np.testing.assert_allclose(statistics.adjusted_p, expected.adjusted_p, atol=1e-10)


if __name__ == "__main__":
    unittest.main()
