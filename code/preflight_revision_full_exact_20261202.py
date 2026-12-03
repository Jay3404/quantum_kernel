"""Synthetic deployment and kernel-identity checks before full-grid fitting."""
from pathlib import Path
import platform
import subprocess
import sys
import traceback

import cupy as cp
import numpy as np
import scipy
import sklearn
import qiskit
import qiskit_aer
from threadpoolctl import threadpool_limits

import revision_exact_core_20261202 as core
from run_revision_full_exact_20261202 import SOURCES


def main():
    destination = core.WORK / "operations/full_exact_preflight_receipt.json"
    assert not destination.exists()
    record = dict(utc=core.now(), study_data_read=False, study_fit_calls=0)
    try:
        versions = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__,
                        qiskit=qiskit.__version__, qiskit_aer=qiskit_aer.__version__, cupy=cp.__version__)
        expected = dict(python="3.10.12", numpy="2.2.6", scipy="1.15.3", sklearn="1.7.2", qiskit="2.5.2", qiskit_aer="0.17.2", cupy="13.6.0")
        assert versions == expected
        result = subprocess.run([sys.executable, "-B", str(core.WORK / "code/tests/test_revision_full_exact_20261202.py")], capture_output=True, text=True)
        record["synthetic_tests"] = dict(exit_code=result.returncode, output=result.stdout + result.stderr)
        assert result.returncode == 0
        from _shared.pca9_followup import DimensionStates
        from _shared.overnight_risk import BackboneStates
        config = core.read(core.PROTOCOL)
        rng = np.random.default_rng(202612021)
        angles, q = rng.uniform(0, np.pi, (19, 7)), rng.random(19)
        checks = []
        for geometry in config["geometries"]:
            states = DimensionStates(7, geometry["alpha"], geometry["reps"])(angles)
            original = BackboneStates(geometry["alpha"], geometry["reps"])(angles)
            np.testing.assert_allclose(states, original, atol=1e-12, rtol=1e-12)
            for kernel in config["kernels"]:
                for method in ["baseline", "sg", "ra"]:
                    strength = 0. if method == "baseline" else .5
                    values = core.kernel_values(angles, states, q, method, strength, kernel, "reference7")
                    a, timing = core.kernel_matrix(values, values, kernel, .3, q, q, method, strength)
                    b, _ = core.kernel_matrix(values, values, kernel, .3, q, q, method, strength, False)
                    np.testing.assert_allclose(a, b, atol=2e-10, rtol=2e-10)
                    checks.append(dict(geometry=geometry, kernel=kernel, method=method, max_error=float(abs(a - b).max())))
        properties = cp.cuda.runtime.getDeviceProperties(0)
        record.update(status="passed", versions=versions, cpu_gpu_checks=checks, original_quantum_state_checks=3,
                      gpu=dict(device=0, name=properties["name"].decode(), total_bytes=int(properties["totalGlobalMem"])),
                      source_hashes={s: core.sha(core.WORK / s) for s in SOURCES})
    except Exception:
        record.update(status="failed", traceback=traceback.format_exc())
        raise
    finally:
        core.write(destination, record, True)
    print("passed: 9 synthetic tests, 18 CPU/GPU kernel checks, 3 original-state identities", flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
