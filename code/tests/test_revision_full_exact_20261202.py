"""Synthetic contracts for the full exact revision; no study-data fitting."""
from collections import Counter
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import revision_exact_core_20261202 as core


class ExactContracts(unittest.TestCase):
    def setUp(self):
        self.config = core.read(core.PROTOCOL)
        self.rng = np.random.default_rng(151)

    def test_plan_and_fit_counts(self):
        jobs = core.plan(self.config)
        self.assertEqual(Counter(j["kind"] for j in jobs), dict(kernel=840, risk_only=180, reference=40))
        self.assertEqual(sum(len(core.specs(j, self.config)) for j in jobs) + 320, 149000)
        self.assertEqual((jobs[0]["dataset"], jobs[0]["seed"], jobs[0]["kernel"], jobs[0]["method"]), ("taiwan", 10, "QSVC", "baseline"))
        for j in jobs:
            n = len(core.specs(j, self.config))
            self.assertIn(n, [0, 9, 60, 180])
            self.assertEqual(n, len({core.trial_key(s) for s in core.specs(j, self.config)}))

    def test_cost_cut_bruteforce(self):
        for rho in [2, 5]:
            y = self.rng.integers(0, 2, 100)
            score = np.round(self.rng.normal(size=100), 1)
            cuts = np.r_[np.nextafter(score.max(), np.inf), np.unique(score)[::-1]]
            costs = [rho * sum((y == 1) & (score < t)) + sum((y == 0) & (score >= t)) for t in cuts]
            for default in [0., 1 / (rho + 1)]:
                i = min(range(len(cuts)), key=lambda i: (costs[i], abs(cuts[i] - default), i))
                answer = core.threshold(y, score, rho, default)
                self.assertEqual(answer["threshold"], cuts[i])
                self.assertEqual(answer["cost"], costs[i])

    def test_risk_feature_factorizations(self):
        q = self.rng.uniform(size=17)
        for strength in [.05, .5, 1.]:
            sg = core.risk_features(q, strength, "sg")
            g = np.column_stack([1 - q, q])
            g /= np.linalg.norm(g, axis=1, keepdims=True)
            np.testing.assert_allclose(sg @ sg.T, (1 - strength) + strength * g @ g.T, atol=2e-15)
            qra = core.risk_features(q, strength, "qra")
            np.testing.assert_allclose(qra @ qra.T, np.cos(np.pi * strength * (q[:, None] - q) / 2) ** 2, atol=2e-15)

    def test_product_kernels_and_append(self):
        angles = self.rng.normal(size=(17, 7))
        states = self.rng.normal(size=(17, 128)) + 1j * self.rng.normal(size=(17, 128))
        states /= np.linalg.norm(states, axis=1, keepdims=True)
        q = self.rng.uniform(size=17)
        for kind in ["RBF-SVM", "QSVC"]:
            base = core.kernel_values(angles, states, q, "baseline", 0, kind, "reference7")
            kb, _ = core.kernel_matrix(base, base, kind, .3, q, q, "baseline", 0, False)
            sg, _ = core.kernel_matrix(base, base, kind, .3, q, q, "sg", .5, False)
            f = core.risk_features(q, .5, "sg")
            np.testing.assert_allclose(sg, kb * (f @ f.T), atol=2e-15)
            appended = core.kernel_values(angles, states, q, "ra", .5, kind, "reference7")
            ka, _ = core.kernel_matrix(appended, appended, kind, .3, q, q, "ra", .5, False)
            factor = np.cos(np.pi * .5 * (q[:, None] - q) / 2) ** 2 if kind == "QSVC" else np.exp(-.3 * (np.pi * .5 * (q[:, None] - q)) ** 2)
            np.testing.assert_allclose(ka, kb * factor, atol=2e-15)
            np.testing.assert_allclose(np.diag(ka), 1., atol=2e-15)

    def test_native_and_precomputed_svc(self):
        x = self.rng.normal(size=(32, 8))
        y = np.arange(32) % 2
        k, _ = core.kernel_matrix(x, x, "RBF-SVM", .3, None, None, "ra", .5, False)
        a = SVC(C=1, gamma=.3, class_weight="balanced").fit(x, y)
        b = SVC(C=1, kernel="precomputed", class_weight="balanced").fit(k, y)
        np.testing.assert_allclose(a.decision_function(x), b.decision_function(k), atol=2e-3)

    def test_rank_and_control_contracts(self):
        p = np.array([.1, .2, .2, .9])
        q = core.midrank(p, p)
        self.assertEqual(q.mean(), .5)
        arrays = {p: np.zeros((19, 7)) for p in core.PARTS}
        arrays.update({"gbdt_rank_" + p: np.linspace(0, 1, 19) for p in core.PARTS})
        job = dict(dataset="hmeq", seed=10, teacher="gbdt", arm="shuffled", draw=1)
        for p in core.PARTS:
            a = core.ranks(arrays, job, p, self.config)
            np.testing.assert_array_equal(np.sort(a), arrays["gbdt_rank_" + p])
            b = arrays["gbdt_rank_" + p][np.random.default_rng(10 + 7919 + core.PARTS.index(p)).permutation(19)]
            np.testing.assert_array_equal(a, b)

    def test_gamma_definitions(self):
        a, q = self.rng.normal(size=(11, 7)), self.rng.random(11)
        geo = self.config["geometries"][0]
        self.assertEqual(core.gamma_for(a, q, .5, geo, "reference7"), .1 / (7 * a.var()))
        x = np.column_stack([a, np.pi * .5 * (q - .5)])
        self.assertEqual(core.gamma_for(a, q, .5, geo, "augmented8"), .1 / (8 * x.var()))

    def test_postlock_fit_barrier(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            core.assert_can_fit(out)
            (out / "selection_lock.json").touch()
            with self.assertRaises(AssertionError):
                core.assert_can_fit(out)

    def test_locked_role_construction(self):
        try:
            import run_revision_full_exact_20261202 as runner
        except ModuleNotFoundError as error:
            self.skipTest(str(error))
        jobs = core.plan(self.config)
        with tempfile.TemporaryDirectory() as temp:
            previous = runner.OUTPUT
            runner.OUTPUT = Path(temp)
            try:
                for index, job in enumerate(jobs):
                    rows = []
                    if job["kind"] == "reference":
                        rows = [dict(model_key=f"reference_{i}", candidate_index=i,
                                     thresholds={str(r): dict(cost=i, threshold=.2) for r in [5, 2]}) for i in range(20)]
                    else:
                        for spec in core.specs(job, self.config):
                            rows.append(dict(**spec, model_key=core.trial_key(spec),
                                        thresholds={str(r): dict(cost=1, threshold=0.) for r in [5, 2]}))
                    core.write(Path(temp) / "jobs" / f"job_{index:04d}/complete.json", dict(rows=rows), True)
                locked = runner.selections(dict(protocol=self.config, groups=jobs))
                counts = Counter(r["role"] for r in locked)
                self.assertEqual(counts["restricted9"], 320)
                self.assertEqual(counts["matched_backbone"], 320)
                self.assertEqual(counts["matched_shuffled"], 640)
                self.assertEqual(counts["matched_random"], 240)
                self.assertEqual(counts["constant_identity_alias"], 240)
                self.assertEqual(len(locked), 4280)
            finally:
                runner.OUTPUT = previous


if __name__ == "__main__":
    unittest.main()
