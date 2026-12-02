"""
Hybrid MPI x BLAS benchmark: run main.py for a grid of (MPI ranks, BLAS threads).

Each configuration is launched as

    OPENBLAS_NUM_THREADS=T OMP_NUM_THREADS=T MKL_NUM_THREADS=T 
        mpiexec -n P python main.py --dataset D ... --matrix-free --output OUT

and appends one record per run to OUT (see main.py for the fields).

Example (the configuration used for results/mpi_blas_grid.json):

    python experiments/run_mpi_blas_grid.py --dataset mnist --n 20000 --l 500 --k 100 --reps 3
    python experiments/run_mpi_blas_grid.py --dataset year  --n 20000 --l 500 --k 100 --reps 3
    python scaling_analysis.py results/mpi_blas_grid.json
"""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CONFIGS = "1x1,1x2,1x4,1x8,4x1,4x2,4x4,9x1,9x2,16x1"


def mpiexec_cmd(mpiexec, nprocs, extra):
    cmd = [mpiexec, "-n", str(nprocs)] + extra
    version = subprocess.run([mpiexec, "--version"], capture_output=True, text=True).stdout
    if ("Open MPI" in version or "OpenRTE" in version) and "--oversubscribe" not in extra:
        cmd.append("--oversubscribe")
    return cmd


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=["mnist", "year", "synthetic"], required=True)
    parser.add_argument("--data-path", default=None)
    parser.add_argument("--n", type=int, default=20000)
    parser.add_argument("--l", type=int, default=500)
    parser.add_argument("--k", type=int, default=100)
    parser.add_argument("--sigma", type=float, default=None, help="default: main.py's per-dataset value")
    parser.add_argument("--configs", default=DEFAULT_CONFIGS,
                        help=f"comma-separated PxT list (default {DEFAULT_CONFIGS})")
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--chunk-size", type=int, default=1000)
    parser.add_argument("--explicit", action="store_true", help="store kernel blocks instead of matrix-free")
    parser.add_argument("--output", default=str(REPO_DIR / "results" / "mpi_blas_grid.json"))
    parser.add_argument("--mpiexec", default=shutil.which("mpiexec") or shutil.which("mpirun"))
    parser.add_argument("--mpiexec-args", default="", help="extra arguments for mpiexec, e.g. '--bind-to core'")
    args = parser.parse_args()

    if not args.mpiexec:
        sys.exit("mpiexec not found; pass --mpiexec")

    configs = [tuple(int(v) for v in c.split("x")) for c in args.configs.split(",")]
    for rep in range(args.reps):
        for nprocs, threads in configs:
            env = dict(os.environ, OPENBLAS_NUM_THREADS=str(threads), OMP_NUM_THREADS=str(threads),
                       MKL_NUM_THREADS=str(threads))
            cmd = mpiexec_cmd(args.mpiexec, nprocs, args.mpiexec_args.split()) + [
                sys.executable, str(REPO_DIR / "main.py"),
                "--dataset", args.dataset, "--n", str(args.n), "--l", str(args.l), "--k", str(args.k),
                "--chunk-size", str(args.chunk_size), "--repetition", str(rep), "--output", args.output,
            ]
            if not args.explicit:
                cmd.append("--matrix-free")
            if args.sigma is not None:
                cmd += ["--sigma", str(args.sigma)]
            if args.data_path:
                cmd += ["--data-path", args.data_path]
            print(f"\n=== {args.dataset}: P={nprocs}, BLAS threads={threads}, rep {rep} ===", flush=True)
            subprocess.run(cmd, env=env, check=True)


if __name__ == "__main__":
    main()
