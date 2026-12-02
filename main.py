"""
Randomized Nyström low-rank approximation: MPI entry point.

Runs on a sqrt(P) x sqrt(P) process grid (P must be a perfect square):

    mpiexec -n 4 python main.py --dataset synthetic --n 2000
    mpiexec -n 4 python main.py --dataset mnist --n 20000 --l 500 --k 100 --matrix-free

Rank (i, j) owns the kernel block A_ij (rows I_i, columns J_j). In explicit
mode the block is stored; with --matrix-free it is never stored and
A_ij @ Omega_J is streamed in row chunks instead. Rank 0 prints runtime,
relative nuclear-norm error and measured peak memory, and with --output
appends one JSON record per run.
"""

import argparse
import json
import math
import os
import platform
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from mpi4py import MPI

from data.kernel import generate_features, rbf_kernel_block, kernel_omega_product_chunked
from data.libsvm_loader import read_dataset
from data.sketch import generate_omega_block
from nystrom import (
    create_row_communicator,
    create_col_communicator,
    compute_nystrom_full_pipeline,
    compute_relative_error,
)

REPO_DIR = Path(__file__).resolve().parent

# LIBSVM files from https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/
DATASETS = {
    'mnist': {'file': REPO_DIR / 'data' / 'datasets' / 'mnist.scale', 'features': 780, 'sigma': 100.0},
    'year': {'file': REPO_DIR / 'data' / 'datasets' / 'YearPredictionMSD', 'features': 90, 'sigma': 1e4},
    'synthetic': {'file': None, 'features': 10, 'sigma': 1.0},
}


def validate_process_count(size):
    """Return p = sqrt(size); abort if the number of processes is not a perfect square."""
    p = math.isqrt(size)
    if p * p != size:
        if MPI.COMM_WORLD.Get_rank() == 0:
            print(f"Error: the number of MPI processes must be a perfect square "
                  f"(1, 4, 9, 16, ...), got {size}.", file=sys.stderr)
        MPI.COMM_WORLD.Abort(1)
    return p


def rank_to_grid_coords(rank, p):
    """Map an MPI rank to (row, column) grid coordinates, row-major."""
    return rank // p, rank % p


def compute_block_range(index, p, n):
    """Half-open global index range [start, end) of block `index` out of p (sizes differ by at most 1)."""
    base_size, remainder = divmod(n, p)
    if index < remainder:
        start = index * (base_size + 1)
        return start, start + base_size + 1
    start = remainder * (base_size + 1) + (index - remainder) * base_size
    return start, start + base_size


def load_features(dataset, start, end, data_path=None):
    """Feature vectors of samples start..end-1 (rows of the LIBSVM file, or synthetic)."""
    spec = DATASETS[dataset]
    if dataset == 'synthetic':
        return generate_features(np.arange(start, end), spec['features'], seed=42)
    path = Path(data_path) if data_path else spec['file']
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download the LIBSVM version of the dataset into data/datasets/ "
            f"(see README) or pass --data-path."
        )
    return read_dataset(str(path), skip_lines=start, line_count=end - start,
                        feature_count=spec['features'])


def peak_memory_mb():
    """Peak resident memory of this process in MiB (NaN if it cannot be measured)."""
    try:
        import resource  # Linux / macOS
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return peak / 2**20 if sys.platform == 'darwin' else peak / 1024
    except ImportError:
        pass
    try:
        import psutil  # Windows: peak working set
        info = psutil.Process().memory_info()
        return getattr(info, 'peak_wset', info.rss) / 2**20
    except ImportError:
        return float('nan')


def blas_threads_from_env():
    for var in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
        if os.environ.get(var):
            return int(os.environ[var])
    return None


def parse_args():
    parser = argparse.ArgumentParser(description='Distributed randomized Nyström approximation (MPI)')
    parser.add_argument('--dataset', choices=sorted(DATASETS), default='synthetic')
    parser.add_argument('--data-path', default=None, help='Override the dataset file location')
    parser.add_argument('--n', type=int, default=1000, help='Number of samples (matrix dimension)')
    parser.add_argument('--l', type=int, default=50, help='Sketch size')
    parser.add_argument('--k', type=int, default=20, help='Target rank (k <= l)')
    parser.add_argument('--sigma', type=float, default=None,
                        help='RBF bandwidth c (default: 100 for mnist, 1e4 for year, 1 for synthetic)')
    parser.add_argument('--sketch', choices=['gaussian', 'srht', 'sparse'], default='gaussian',
                        help="Sketching matrix ('srht' and 'sparse' are experimental)")
    parser.add_argument('--seed', type=int, default=42, help='Seed of the sketching matrix')
    parser.add_argument('--matrix-free', action='store_true',
                        help='Stream A_ij @ Omega in row chunks instead of storing A_ij')
    parser.add_argument('--chunk-size', type=int, default=1000, help='Rows per chunk in matrix-free mode')
    parser.add_argument('--use-cache-blocking', action='store_true',
                        help='Build kernel blocks with 256x256 tiles')
    parser.add_argument('--output', default=None, help='Append a JSON record of the run to this file')
    parser.add_argument('--repetition', type=int, default=0, help='Repetition index stored in the record')
    parser.add_argument('--verbose', action='store_true', help='Print the block distribution of every rank')
    args = parser.parse_args()
    if args.sigma is None:
        args.sigma = DATASETS[args.dataset]['sigma']
    if not 1 <= args.k <= args.l <= args.n:
        parser.error('need 1 <= k <= l <= n')
    return args


def main():
    args = parse_args()
    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    p = validate_process_count(size)
    i, j = rank_to_grid_coords(rank, p)
    n = args.n

    row_start, row_end = compute_block_range(i, p, n)
    col_start, col_end = compute_block_range(j, p, n)

    if args.verbose:
        for r in range(size):
            if rank == r:
                print(f"rank {rank:2d} grid ({i},{j}) rows [{row_start}, {row_end}) "
                      f"cols [{col_start}, {col_end})", flush=True)
            comm.Barrier()

    # Data: each rank reads only the samples of its row and column blocks.
    X_rows = load_features(args.dataset, row_start, row_end, args.data_path)
    X_cols = X_rows if (row_start, row_end) == (col_start, col_end) else \
        load_features(args.dataset, col_start, col_end, args.data_path)

    Omega_row_local = generate_omega_block(range(row_start, row_end), args.l, seed=args.seed, method=args.sketch)
    Omega_col_block = generate_omega_block(range(col_start, col_end), args.l, seed=args.seed, method=args.sketch)

    row_comm = create_row_communicator(comm, i, j, p)
    col_comm = create_col_communicator(comm, i, j, p)

    # Timed region: kernel evaluation + full pipeline.
    comm.Barrier()
    t0 = MPI.Wtime()
    if args.matrix_free:
        A_local = None
        Y_partial = kernel_omega_product_chunked(
            X_rows, X_cols, Omega_col_block, args.sigma,
            chunk_size=args.chunk_size, use_cache_blocking=args.use_cache_blocking)
    else:
        A_local = rbf_kernel_block(X_rows, X_cols, args.sigma, use_cache_blocking=args.use_cache_blocking)
        Y_partial = None
    t1 = MPI.Wtime()
    U_k_local, Lambda_k, info = compute_nystrom_full_pipeline(
        A_local=A_local,
        Omega_row_local=Omega_row_local,
        Omega_col_block=Omega_col_block,
        k=args.k,
        comm=comm,
        row_comm=row_comm,
        col_comm=col_comm,
        Y_partial=Y_partial,
    )
    t2 = MPI.Wtime()

    runtime = comm.allreduce(t2 - t0, op=MPI.MAX)
    t_kernel = comm.allreduce(t1 - t0, op=MPI.MAX)
    t_reduce = comm.allreduce(info['t_Y_reduce'], op=MPI.MAX)
    peak_mb = comm.allreduce(peak_memory_mb(), op=MPI.MAX)

    # The RBF kernel has a unit diagonal, so trace(A) = ||A||_* = n.
    trace_A = float(n)
    rel_error = compute_relative_error(trace_A, Lambda_k)

    row_comm.Free()
    col_comm.Free()

    if rank != 0:
        return

    dense_block_mb = (row_end - row_start) * (col_end - col_start) * 8 / 2**20
    record = {
        'timestamp': datetime.now().isoformat(timespec='seconds'),
        'dataset': args.dataset,
        'n': n, 'l': args.l, 'k': len(Lambda_k), 'sigma': args.sigma,
        'sketch': args.sketch, 'seed': args.seed,
        'mpi_ranks': size, 'grid': f'{p}x{p}',
        'blas_threads': blas_threads_from_env(),
        'matrix_free': args.matrix_free, 'chunk_size': args.chunk_size if args.matrix_free else None,
        'cache_blocking': args.use_cache_blocking,
        'repetition': args.repetition,
        'runtime_sec': runtime,
        # matrix-free: kernel evaluation fused with A_ij @ Omega_J; explicit: building A_ij only
        'kernel_phase_sec': t_kernel,
        'row_allreduce_sec': t_reduce,
        'peak_rss_mb_max_rank': peak_mb,
        'dense_block_mb': dense_block_mb,
        'trace_A': trace_A,
        'sum_lambda_k': float(np.sum(Lambda_k)),
        'relative_error': rel_error,
        'lambda_top5': [float(x) for x in Lambda_k[:5]],
        'cpu': platform.processor() or platform.machine(),
        'python': platform.python_version(),
        'numpy': np.__version__,
    }

    print(f"Nystrom: dataset={args.dataset} n={n} l={args.l} k={len(Lambda_k)} sigma={args.sigma:g} "
          f"P={size} ({p}x{p}) mode={'matrix-free' if args.matrix_free else 'explicit'} "
          f"blas_threads={record['blas_threads']}")
    phase = "kernel + local product" if args.matrix_free else "kernel build"
    print(f"  runtime            {runtime:10.3f} s   ({phase} {t_kernel:.3f} s, "
          f"row Allreduce {t_reduce:.3f} s)")
    print(f"  relative error     {rel_error:10.3e}   (trace(A) = {trace_A:g}, sum(lambda_k) = {record['sum_lambda_k']:.6g})")
    print(f"  peak memory / rank {peak_mb:10.1f} MiB (a stored dense block would be {dense_block_mb:.1f} MiB)")

    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        data = json.loads(out.read_text()) if out.exists() else {'experiments': []}
        data['experiments'].append(record)
        out.write_text(json.dumps(data, indent=2))
        print(f"  appended to {out}")


if __name__ == '__main__':
    main()
