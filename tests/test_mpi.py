"""Run tests/mpi_consistency.py under mpiexec for several process counts."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("mpi4py")

SCRIPT = Path(__file__).with_name("mpi_consistency.py")
MPIEXEC = shutil.which("mpiexec") or shutil.which("mpirun")

pytestmark = pytest.mark.skipif(MPIEXEC is None, reason="mpiexec not found")


def _mpiexec_cmd(nprocs):
    cmd = [MPIEXEC, "-n", str(nprocs)]
    version = subprocess.run([MPIEXEC, "--version"], capture_output=True, text=True).stdout
    if "Open MPI" in version or "OpenRTE" in version:
        cmd.append("--oversubscribe")  # allow more ranks than cores on small CI runners
    return cmd


def _run(nprocs, *extra):
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    return subprocess.run(
        _mpiexec_cmd(nprocs) + [sys.executable, str(SCRIPT), *extra],
        capture_output=True, text=True, timeout=300, env=env,
    )


@pytest.mark.parametrize("nprocs", [1, 4, 9])
def test_distributed_matches_serial(nprocs):
    result = _run(nprocs)
    assert result.returncode == 0, result.stdout + result.stderr


def test_missing_row_reduction_is_detected():
    """Negative control: without the row Allreduce the check must fail."""
    result = _run(4, "--skip-row-reduce")
    assert result.returncode != 0, "consistency check did not detect a missing row reduction"
