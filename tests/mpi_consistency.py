"""
MPI consistency check: the distributed pipeline must reproduce a serial
NumPy reference for any perfect-square number of processes, in both the
explicit and the matrix-free mode.

Run directly (tests/test_mpi.py does this for P = 1, 4, 9):

    mpiexec -n 4 python tests/mpi_consistency.py

Exit code 0 on success, 1 on failure (on every rank).

With --skip-row-reduce the row Allreduce of Y is disabled, which reproduces
a bug in an earlier version of the matrix-free benchmark; the check must
then fail for P > 1 (negative control, also run by tests/test_mpi.py).
"""

import sys
from pathlib import Path

import numpy as np
from mpi4py import MPI

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.kernel import generate_features, rbf_kernel_block_naive, kernel_omega_product_chunked
from data.sketch import generate_omega_block
from main import compute_block_range, rank_to_grid_coords
from nystrom import (
    create_row_communicator,
    create_col_communicator,
    compute_nystrom_full_pipeline,
    compute_relative_error,
)

N, L, K, SIGMA, D, SEED = 600, 40, 10, 3.0, 10, 42
RTOL = 1e-8


def serial_reference():
    """Top-K eigenvalues of A_Nyst = Y B^{-1} Y^T computed densely, independently of nystrom.py."""
    X = generate_features(np.arange(N), D, seed=SEED)
    A = rbf_kernel_block_naive(X, X, SIGMA)
    Omega = generate_omega_block(range(N), L, seed=SEED)
    Y = A @ Omega
    B = Omega.T @ Y
    A_nyst = Y @ np.linalg.solve(0.5 * (B + B.T), Y.T)
    lam = np.linalg.eigvalsh(0.5 * (A_nyst + A_nyst.T))[::-1][:K]
    return lam, np.trace(A)


def distributed(matrix_free):
    comm = MPI.COMM_WORLD
    p = int(round(np.sqrt(comm.Get_size())))
    i, j = rank_to_grid_coords(comm.Get_rank(), p)
    r0, r1 = compute_block_range(i, p, N)
    c0, c1 = compute_block_range(j, p, N)
    X_rows = generate_features(np.arange(r0, r1), D, seed=SEED)
    X_cols = generate_features(np.arange(c0, c1), D, seed=SEED)
    Om_rows = generate_omega_block(range(r0, r1), L, seed=SEED)
    Om_cols = generate_omega_block(range(c0, c1), L, seed=SEED)
    row_comm = create_row_communicator(comm, i, j, p)
    col_comm = create_col_communicator(comm, i, j, p)
    if matrix_free:
        Y_partial = kernel_omega_product_chunked(X_rows, X_cols, Om_cols, SIGMA, chunk_size=97)
        A_local = None
    else:
        Y_partial = None
        A_local = rbf_kernel_block_naive(X_rows, X_cols, SIGMA)
    _, lam, _ = compute_nystrom_full_pipeline(
        A_local=A_local, Omega_row_local=Om_rows, Omega_col_block=Om_cols, k=K,
        comm=comm, row_comm=row_comm, col_comm=col_comm, Y_partial=Y_partial)
    row_comm.Free()
    col_comm.Free()
    return lam


def main():
    comm = MPI.COMM_WORLD
    p = int(round(np.sqrt(comm.Get_size())))
    if p * p != comm.Get_size():
        raise SystemExit("number of processes must be a perfect square")

    if '--skip-row-reduce' in sys.argv:
        import nystrom
        nystrom.reduce_Y_partial = lambda Y_partial, row_comm: Y_partial

    lam_ref, trace_A = serial_reference()
    failures = []
    for matrix_free in (False, True):
        mode = 'matrix-free' if matrix_free else 'explicit'
        try:
            lam = distributed(matrix_free)
            err = np.max(np.abs(lam - lam_ref) / lam_ref)
            if err > RTOL:
                failures.append(f"{mode}: eigenvalues differ from serial reference (max rel diff {err:.2e})")
            compute_relative_error(trace_A, lam)  # raises if sum(lambda_k) > trace(A)
        except Exception as exc:  # noqa: BLE001 - report any failure, on every rank
            failures.append(f"{mode}: {exc}")

    ok = comm.allreduce(int(not failures), op=MPI.MIN)
    if comm.Get_rank() == 0 or failures:
        status = 'OK' if ok else 'FAILED'
        print(f"[rank {comm.Get_rank()}] P={comm.Get_size()}: {status}" + ''.join(f"\n  {f}" for f in failures),
              flush=True)
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
