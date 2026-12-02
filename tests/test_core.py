"""Single-process unit tests for the kernel, sketch, loader and error helpers."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.kernel import (
    rbf_kernel_block_naive,
    rbf_kernel_block_cache_blocked,
    rbf_kernel_block_chunked,
    kernel_omega_product_chunked,
)
from data.libsvm_loader import parse_libsvm_line, read_dataset
from data.sketch import generate_omega_block

mpi4py = pytest.importorskip("mpi4py")
from main import compute_block_range  # noqa: E402  (imports mpi4py)
from nystrom import compute_B_pseudoinverse, compute_relative_error  # noqa: E402


@pytest.fixture
def X():
    rng = np.random.default_rng(0)
    return rng.standard_normal((300, 7)), rng.standard_normal((257, 7))


def test_kernel_variants_agree(X):
    Xr, Xc = X
    K = rbf_kernel_block_naive(Xr, Xc, 2.0)
    np.testing.assert_allclose(rbf_kernel_block_cache_blocked(Xr, Xc, 2.0), K, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(rbf_kernel_block_chunked(Xr, Xc, 2.0, chunk_size=64), K, rtol=1e-12, atol=1e-14)
    assert K.min() >= 0 and K.max() <= 1


@pytest.mark.parametrize("cache_blocking", [False, True])
def test_matrix_free_product_equals_dense(X, cache_blocking):
    Xr, Xc = X
    Omega = np.random.default_rng(1).standard_normal((Xc.shape[0], 11))
    expected = rbf_kernel_block_naive(Xr, Xc, 2.0) @ Omega
    Y = kernel_omega_product_chunked(Xr, Xc, Omega, 2.0, chunk_size=37, use_cache_blocking=cache_blocking)
    np.testing.assert_allclose(Y, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("method", ["gaussian", "sparse"])
def test_omega_rows_depend_only_on_global_index(method):
    full = generate_omega_block(range(0, 100), 8, seed=7, method=method)
    part = generate_omega_block(range(40, 73), 8, seed=7, method=method)
    np.testing.assert_array_equal(part, full[40:73])


@pytest.mark.parametrize("n,p", [(10, 3), (1000, 4), (7, 7), (20000, 3)])
def test_block_ranges_partition(n, p):
    ranges = [compute_block_range(i, p, n) for i in range(p)]
    assert ranges[0][0] == 0 and ranges[-1][1] == n
    assert all(a[1] == b[0] for a, b in zip(ranges, ranges[1:]))
    sizes = [e - s for s, e in ranges]
    assert max(sizes) - min(sizes) <= 1


def test_libsvm_parsing(tmp_path):
    assert np.array_equal(parse_libsvm_line("5 1:0.5 3:2", 4), [0.5, 0, 2, 0])
    f = tmp_path / "toy_4"
    f.write_text("1 1:1\n2 2:2\n3 3:3\n4 4:4\n")
    np.testing.assert_array_equal(read_dataset(str(f), 1, 2, 4), [[0, 2, 0, 0], [0, 0, 3, 0]])
    with pytest.raises(ValueError):
        read_dataset(str(f), 3, 5, 4)


def test_pseudoinverse_drops_negative_eigenvalues():
    V, _ = np.linalg.qr(np.random.default_rng(2).standard_normal((5, 5)))
    B = (V * np.array([4.0, 2.0, 1.0, 1e-3, -1e-3])) @ V.T
    B_pinv, _, _ = compute_B_pseudoinverse(B, regularization=1e-6)
    expected = (V[:, :4] / np.array([4.0, 2.0, 1.0, 1e-3])) @ V[:, :4].T
    np.testing.assert_allclose(B_pinv, expected, atol=1e-9)
    assert np.linalg.eigvalsh(B_pinv).min() > -1e-9


def test_relative_error():
    assert compute_relative_error(100.0, np.array([60.0, 30.0])) == pytest.approx(0.1)
    assert compute_relative_error(100.0, np.array([100.0 + 1e-9])) == 0.0  # rounding
    with pytest.raises(RuntimeError):
        compute_relative_error(100.0, np.array([80.0, 40.0]))  # sum > trace(A): impossible
