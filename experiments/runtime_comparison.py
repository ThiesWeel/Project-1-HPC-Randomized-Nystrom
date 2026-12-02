"""
Single-process runtime of three ways to compute the Nyström approximation (figure 8):

  explicit_no_cache     build the dense kernel A, then Y = A @ Omega
  streaming_no_cache    Y = A @ Omega in row chunks, A never stored
  streaming_with_cache  same, each chunk built with 256 x 256 tiles

followed in every case by the same library steps (B, pseudo-inverse, rank-k
truncation). YearPredictionMSD, l = 1000, k = 100, c = 1e4.

    python experiments/runtime_comparison.py                  # n = 5k ... 100k (~20 min)
    python experiments/runtime_comparison.py --n 5000 10000   # quick run
    python experiments/runtime_comparison.py --n 100000 --modes streaming_with_cache

Results are merged into plots/runtime_comparison.json (read by
plots/plot_figure8_runtime_vs_n.py), so the runs can be split over several calls.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from mpi4py import MPI

REPO_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_DIR))

from data.kernel import rbf_kernel_block_naive, kernel_omega_product_chunked  # noqa: E402
from data.sketch import generate_omega_block  # noqa: E402
from main import load_features  # noqa: E402
from nystrom import compute_nystrom_full_pipeline  # noqa: E402

ALL_MODES = ['explicit_no_cache', 'streaming_no_cache', 'streaming_with_cache']


def finish(Y, Omega, k):
    """B, pseudo-inverse, factor and rank-k truncation from a precomputed Y (single process)."""
    comm = MPI.COMM_SELF
    _, lam, _ = compute_nystrom_full_pipeline(
        A_local=None, Omega_row_local=Omega, Omega_col_block=Omega, k=k,
        comm=comm, row_comm=comm, col_comm=comm, Y_partial=Y)
    return lam


def run_mode(mode, X, Omega, sigma, k, chunk_size):
    t = {}
    t0 = time.perf_counter()
    if mode == 'explicit_no_cache':
        A = rbf_kernel_block_naive(X, X, sigma)
        t['t_kernel'] = time.perf_counter() - t0
        t1 = time.perf_counter()
        Y = A @ Omega
        del A
        t['t_Y'] = time.perf_counter() - t1
    else:
        Y = kernel_omega_product_chunked(X, X, Omega, sigma, chunk_size=chunk_size,
                                         use_cache_blocking=(mode == 'streaming_with_cache'))
        t['t_Y'] = time.perf_counter() - t0
    t1 = time.perf_counter()
    lam = finish(Y, Omega, k)
    t['t_rest'] = time.perf_counter() - t1
    t['total'] = time.perf_counter() - t0
    return t, lam


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--n', type=int, nargs='+', default=[5000, 10000, 20000, 50000, 100000])
    parser.add_argument('--l', type=int, default=1000)
    parser.add_argument('--k', type=int, default=100)
    parser.add_argument('--sigma', type=float, default=1e4)
    parser.add_argument('--chunk-size', type=int, default=1000)
    parser.add_argument('--explicit-max-gb', type=float, default=2.0,
                        help='skip explicit mode when the dense kernel would exceed this size')
    parser.add_argument('--modes', nargs='+', choices=ALL_MODES, default=ALL_MODES,
                        help='run only these modes (results are merged into --output)')
    parser.add_argument('--data-path', default=None)
    parser.add_argument('--output', default=str(REPO_DIR / 'plots' / 'runtime_comparison.json'))
    args = parser.parse_args()

    # Merge into the existing file: a new (n, mode) result replaces an older one.
    out = Path(args.output)
    results = json.loads(out.read_text()) if out.exists() else []

    for n in args.n:
        X = load_features('year', 0, n, args.data_path)
        Omega = generate_omega_block(range(n), args.l, seed=42)
        modes = [m for m in args.modes
                 if m != 'explicit_no_cache' or n * n * 8 / 1e9 <= args.explicit_max_gb]
        lams = []
        for mode in modes:
            t, lam = run_mode(mode, X, Omega, args.sigma, args.k, args.chunk_size)
            lams.append(lam)
            results = [r for r in results if (r['n'], r['mode']) != (n, mode)]
            results.append({'n': n, 'l': args.l, 'k': args.k, 'sigma': args.sigma, 'mode': mode, **t})
            print(f"n={n:>6} {mode:<21} total {t['total']:8.2f} s (Y {t['t_Y']:.2f} s)", flush=True)
            results.sort(key=lambda r: (r['n'], ALL_MODES.index(r['mode'])))
            out.write_text(json.dumps(results, indent=2))
        if len(lams) > 1:
            # All modes compute the same approximation; report the largest difference.
            diff = max(np.max(np.abs(lam - lams[0]) / lams[0][0]) for lam in lams[1:])
            print(f"         max eigenvalue difference between modes (relative to lambda_1): {diff:.1e}")
    print(f"-> {args.output}")


if __name__ == '__main__':
    main()
