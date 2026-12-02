"""
Accuracy experiments behind figures 2, 4, 5 and 6 (n = 5000, explicit kernel).

Runs the library pipeline (nystrom.compute_nystrom_full_pipeline) on a single
process (MPI.COMM_SELF). Accuracy does not depend on the process count: the
distributed result equals the serial one, see tests/mpi_consistency.py.

    python experiments/accuracy_sweep.py all          # everything (~10-15 min)
    python experiments/accuracy_sweep.py ell --dataset mnist
    cd plots && python generate_all_figures.py

Writes, into plots/ by default:
    error_vs_ell_repeated.json, error_vs_ell_year.json   (sweep 'ell')
    error_vs_k_repeated.json,   error_vs_k_year.json     (sweep 'k')
    error_vs_c_mnist.json,      error_vs_c_year.json     (sweep 'c')
    eigenvalues_mnist_c100.json, eigenvalues_year_c10000.json,
    eigenvalues_year_c100000.json                        (sweep 'spectrum')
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

from data.kernel import rbf_kernel_block  # noqa: E402
from data.sketch import generate_omega_block  # noqa: E402
from main import DATASETS, load_features  # noqa: E402
from nystrom import compute_nystrom_full_pipeline, compute_relative_error  # noqa: E402

N = 5000
BASE_SEED = 42

SWEEPS = {
    # sweep: dataset -> (values, fixed parameters, repetitions, output file)
    'ell': {
        'mnist': ([100, 150, 200, 250, 300, 400, 500, 600, 800, 1000, 1200, 1500],
                  {'k': 100, 'sigma': 100.0}, 20, 'error_vs_ell_repeated.json'),
        'year': ([100, 150, 200, 300, 400, 500, 600, 700, 800, 1000],
                 {'k': 100, 'sigma': 1e4}, 10, 'error_vs_ell_year.json'),
    },
    'k': {
        'mnist': ([1, 2, 5, 10, 25, 50, 100, 200, 400, 600, 800, 1000],
                  {'l': 1000, 'sigma': 100.0}, 5, 'error_vs_k_repeated.json'),
        'year': ([1, 2, 5, 10, 20, 50, 100, 200, 300, 500, 700, 900],
                 {'l': 1000, 'sigma': 1e4}, 5, 'error_vs_k_year.json'),
    },
    'c': {
        'mnist': ([10.0, 20.0, 40.0, 60.0, 80.0, 100.0, 150.0, 200.0, 300.0, 500.0],
                  {'l': 1000, 'k': 300}, 5, 'error_vs_c_mnist.json'),
        'year': ([1e3, 3e3, 5e3, 1e4, 2e4, 3e4, 5e4, 7e4, 1e5, 2e5],
                 {'l': 1000, 'k': 300}, 5, 'error_vs_c_year.json'),
    },
}
SPECTRA = [('mnist', 100.0, 'eigenvalues_mnist_c100.json'),
           ('year', 1e4, 'eigenvalues_year_c10000.json'),
           ('year', 1e5, 'eigenvalues_year_c100000.json')]


def nystrom_error(A, l, k, seed):
    """Relative nuclear-norm error of the rank-k Nyström approximation of A (single process)."""
    comm = MPI.COMM_SELF
    Omega = generate_omega_block(range(A.shape[0]), l, seed=seed)
    t0 = time.perf_counter()
    _, lam, _ = compute_nystrom_full_pipeline(
        A_local=A, Omega_row_local=Omega, Omega_col_block=Omega, k=k,
        comm=comm, row_comm=comm, col_comm=comm)
    elapsed = time.perf_counter() - t0
    return compute_relative_error(float(np.trace(A)), lam), elapsed


def run_sweep(sweep, dataset, X, out_dir):
    values, fixed, reps, filename = SWEEPS[sweep][dataset]
    kernels = {}
    results = []
    for v in values:
        params = dict(fixed, **{'l' if sweep == 'ell' else sweep: v})
        sigma = params.pop('c', None) or params.get('sigma')
        if sigma not in kernels:
            kernels.clear()
            kernels[sigma] = rbf_kernel_block(X, X, sigma)
        A = kernels[sigma]
        for rep in range(reps):
            # Seeds as in the original experiments: unique per (swept value, repetition).
            seed = BASE_SEED + int(v * 1000) + rep
            err, elapsed = nystrom_error(A, params['l'], params['k'], seed)
            rec = {'l': params['l'], 'k': params['k'], 'repetition': rep, 'seed': seed,
                   'error': err, 'time': elapsed, 'n': X.shape[0], 'dataset': dataset}
            if sweep == 'c':
                rec['c'] = sigma
            else:
                rec['sigma'] = sigma
            results.append(rec)
        errs = [r['error'] for r in results[-reps:]]
        print(f"  {sweep}={v:<8g} error mean {np.mean(errs):.4e}  std {np.std(errs):.1e}", flush=True)
    path = out_dir / filename
    path.write_text(json.dumps(results, indent=2))
    print(f"  -> {path}")


def run_spectrum(dataset, sigma, filename, X, out_dir):
    A = rbf_kernel_block(X, X, sigma)
    lam = np.linalg.eigvalsh(A)[::-1]
    total = float(np.sum(lam))
    cum = np.cumsum(lam) / total
    rec = {
        'dataset': dataset, 'n': X.shape[0], 'sigma': sigma,
        'eigenvalues': [float(x) for x in lam],
        'trace': float(np.trace(A)), 'nuclear_norm': float(np.sum(np.abs(lam))),
        'top_10_fraction': float(cum[9]), 'top_100_fraction': float(cum[99]),
        'effective_rank_99': int(np.searchsorted(cum, 0.99) + 1),
        'effective_rank_95': int(np.searchsorted(cum, 0.95) + 1),
    }
    path = out_dir / filename
    path.write_text(json.dumps(rec, indent=2))
    print(f"  spectrum {dataset} c={sigma:g}: top-10 {rec['top_10_fraction']:.4f}, "
          f"99% rank {rec['effective_rank_99']} -> {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('sweep', choices=['ell', 'k', 'c', 'spectrum', 'all'])
    parser.add_argument('--dataset', choices=['mnist', 'year', 'both'], default='both')
    parser.add_argument('--mnist-path', default=None)
    parser.add_argument('--year-path', default=None)
    parser.add_argument('--out-dir', default=str(REPO_DIR / 'plots'))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    datasets = ['mnist', 'year'] if args.dataset == 'both' else [args.dataset]
    paths = {'mnist': args.mnist_path, 'year': args.year_path}
    X = {d: load_features(d, 0, N, paths[d]) for d in datasets}

    sweeps = ['spectrum', 'ell', 'k', 'c'] if args.sweep == 'all' else [args.sweep]
    for sweep in sweeps:
        print(f"\n=== {sweep} ===", flush=True)
        if sweep == 'spectrum':
            for dataset, sigma, filename in SPECTRA:
                if dataset in X:
                    run_spectrum(dataset, sigma, filename, X[dataset], out_dir)
        else:
            for dataset in datasets:
                print(f" {dataset} ({DATASETS[dataset]['features']} features)")
                run_sweep(sweep, dataset, X[dataset], out_dir)


if __name__ == '__main__':
    main()
