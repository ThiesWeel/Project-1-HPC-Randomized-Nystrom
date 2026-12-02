# Randomized Nyström Low-Rank Approximation with MPI

![tests](https://github.com/ThiesWeel/Project-1-HPC-Randomized-Nystrom/actions/workflows/tests.yml/badge.svg)

A distributed implementation of the randomized Nyström method for approximating large dense kernel matrices, written in Python with `mpi4py` and NumPy. It runs on a 2D grid of MPI processes, never forms the global kernel matrix, can stream each local block instead of storing it, and was benchmarked on MNIST and YearPredictionMSD.

Authors: Thies Weel and Emanuele Lovino. HPC course project, Sorbonne Université, January 2026. The written report received the maximum grade (see the correction note below).

## Problem

Given a symmetric positive semidefinite matrix $A \in \mathbb{R}^{n \times n}$ (here a Gaussian RBF kernel $A_{ij} = \exp(-\|x_i - x_j\|^2 / c^2)$) and a random sketch $\Omega \in \mathbb{R}^{n \times \ell}$, the Nyström approximation is

$$A_{\text{Nyst}} = (A\Omega)\,(\Omega^\top A \Omega)^{+}\,(A\Omega)^\top,$$

followed by a rank-$k$ truncation $[\![A_{\text{Nyst}}]\!]_k$. Accuracy is measured with the relative nuclear-norm error $\|A - [\![A_{\text{Nyst}}]\!]_k\|_* / \|A\|_*$. Because $0 \preceq [\![A_{\text{Nyst}}]\!]_k \preceq A$, this error equals $(\operatorname{tr} A - \sum_i \lambda_i)/\operatorname{tr} A$ exactly, so it is cheap to compute in parallel.

## What is implemented

- **2D block distribution** over a $\sqrt{P} \times \sqrt{P}$ process grid. Rank $(i, j)$ owns kernel block $A_{ij}$ and uses row and column sub-communicators (`nystrom.py`).
- **Pipeline:** $Y_{I_i} = \sum_j A_{ij}\Omega_{J_j}$ (row Allreduce), $B = \Omega^\top Y$ (column Allreduce), $B^{+}$ via an eigendecomposition, $Z = Y B^{+1/2}$, then the rank-$k$ truncation from the $\ell \times \ell$ matrix $Z^\top Z$ (column Allreduce).
- **Two modes for $A\Omega$:** explicit (store $A_{ij}$) or **matrix-free**, where $A_{ij}\Omega_{J_j}$ is streamed in row chunks and $A_{ij}$ is never stored (`data/kernel.py`).
- **Cache-blocked kernel construction** (256 × 256 tiles) as an option.
- **Each rank reads only its own rows** of the LIBSVM dataset (`data/libsvm_loader.py`).
- **Tests:** the distributed result is compared with a serial NumPy reference for P = 1, 4 and 9, in both modes, in CI.

## Results

All timings were measured on a laptop: Intel Core i7-11800H (8 cores, 16 hardware threads), 16 GB RAM, Windows 11, MS-MPI 10.1, Python 3.14, NumPy 2.5 (OpenBLAS), mpi4py 4.1. Raw records are in `results/mpi_blas_grid.json` and `plots/*.json`.

### Hybrid MPI × BLAS scaling

n = 20,000, ℓ = 500, k = 100, matrix-free. Each time is the best of 3 runs.

![Runtime heatmap](plots/heatmap_runtime.png)

| MPI ranks × BLAS threads | MNIST (s) | YearPredictionMSD (s) |
|---|---:|---:|
| 1 × 1 | 48.8 | 29.3 |
| 1 × 2 | 34.2 | 25.6 |
| 1 × 4 | 26.4 | 20.6 |
| 1 × 8 | 26.9 | 17.0 |
| 4 × 1 | 18.0 | 11.3 |
| 4 × 2 | 13.5 | 9.3 |
| 4 × 4 | 10.9 | 8.0 |
| 9 × 1 | 10.5 | 7.4 |
| 9 × 2 | **9.6** | **7.1** |
| 16 × 1 | 10.6 | 7.8 |

- **Accuracy does not depend on the configuration.** The relative error is 9.766 × 10⁻⁴ for MNIST (c = 100) and 7.815 × 10⁻³ for YearPredictionMSD (c = 10⁴) in every run, the same as the single-process result.
- **MPI ranks scale better than BLAS threads.** Almost all of the runtime is in the kernel phase: evaluating each kernel chunk and multiplying it by Ω (47.6 of 48.8 s for MNIST at 1 × 1). BLAS threads speed up the matrix products in that phase but not the element-wise `exp`, so with one rank the gain stops at 4 threads (1.8× for MNIST). MPI ranks split the whole phase: 4 ranks give 2.7× and the best configuration 5.1× (MNIST) and 4.1× (YearPredictionMSD).
- **Beyond the core count it stops helping.** Configurations with more than 8 ranks × threads in total exceed the 8 physical cores, and the times level off.
- **Communication is small.** The row Allreduce of Y costs 0.3 to 1.2 s.

### Memory

Measured peak resident memory per rank (matrix-free), compared with the size of the dense block $A_{ij}$ that the explicit mode would store:

| P | MNIST | YearPredictionMSD | dense $A_{ij}$ block |
|---|---:|---:|---:|
| 1 | 844 MiB | 739 MiB | 3052 MiB |
| 4 | 500 MiB | 395 MiB | 763 MiB |
| 9 | 343 MiB | 274 MiB | 339 MiB |
| 16 | 269 MiB | 217 MiB | 191 MiB |

Streaming pays off when the local block is large (3.6× less memory at P = 1). At P ≥ 9 with n = 20,000 the fixed costs dominate (interpreter, MPI, data, Ω, Y and one 1000-row chunk), so the saving disappears. Figure 7 (`plots/figures/figure7_memory_scaling.png`) is a model of the same trade-off for larger n, not a measurement.

### Runtime vs n

Single process, YearPredictionMSD, ℓ = 1000, k = 100, one run each (`experiments/runtime_comparison.py`):

| n | explicit A | streaming | streaming + cache blocking |
|---:|---:|---:|---:|
| 5,000 | 2.0 s | 2.4 s | 3.0 s |
| 10,000 | 6.4 s | 5.6 s | 6.2 s |
| 20,000 | — | 19.9 s | 19.5 s |
| 50,000 | — | 125.8 s | 143.8 s |
| 100,000 | — | 502.5 s | 494.6 s |

The explicit mode stops at n = 10,000 because the dense matrix already needs 3.2 GB at n = 20,000 and 80 GB at n = 100,000. Streaming handles n = 100,000 on a 16 GB laptop, and its runtime grows as n² (4.0× from 50k to 100k). All three modes give identical eigenvalues. The 256 × 256 cache-blocked kernel gives no consistent speedup here: it ranges from 27% slower (n = 5,000) to 2% faster.

### Accuracy

n = 5,000, single process, explicit kernel, mean over 5 to 20 sketches (`experiments/accuracy_sweep.py`, figures in `plots/figures/`):

- **Error vs ℓ (k = 100):** the error falls as the sketch grows and levels off at the rank-100 truncation error: from 2.1 × 10⁻³ to 9.1 × 10⁻⁴ for MNIST (ℓ = 100 to 1500), and from 1.3 × 10⁻² to 5.7 × 10⁻³ for YearPredictionMSD (ℓ = 100 to 1000).
- **Error vs k (ℓ = 1000):** from 1.0 × 10⁻² (k = 1) to 4.2 × 10⁻⁵ (k = 1000) for MNIST, and from 0.13 (k = 1) to 3.4 × 10⁻⁴ (k = 900) for YearPredictionMSD.
- **Kernel width c:** this controls how compressible the matrix is. 99% of the trace lies in the top 2 eigenvalues for MNIST at c = 100, and in the top 61 (c = 10⁴) or 1 (c = 10⁵) for YearPredictionMSD.

![Error vs l](plots/figures/figure4_cross_dataset_ell.png)

## Correction (2026)

The hybrid MPI × BLAS table in the submitted report and in earlier versions of this README came from a benchmark script whose matrix-free path skipped the row Allreduce of $Y$. For P > 1 each rank therefore used only its own block's contribution $A_{ij}\Omega_{J_j}$. The reported accuracy for P > 1 was wrong ($\sum_i\lambda_i$ exceeded $\operatorname{tr} A$, and the error was clipped to 0), and the timings left out the main communication step. The YearPredictionMSD runs in that table also used $c = 1$ instead of $c = 10^4$.

The fix routes every way of computing $Y$ through one reduction (`nystrom.reduce_Y_partial`) and raises an error when $\sum_i\lambda_i > \operatorname{tr} A$. `tests/test_mpi.py` checks P = 1, 4 and 9 against a serial reference, and also checks that removing the reduction makes the test fail. The numbers above were produced with the fixed code. The accuracy experiments (error vs $\ell$, $k$, $c$, spectra) used the explicit path, which was not affected; rerunning them with the scripts in `experiments/` reproduces the earlier data to within 0.3% relative. The exception is YearPredictionMSD at $c \geq 5 \times 10^4$: there the error is below $2 \times 10^{-6}$ and is set by the eigenvalue cutoff of the pseudo-inverse, which differs slightly from the earlier code, so it varies by up to a factor of 2.

## Running

Requirements: Python 3.9+, NumPy, mpi4py, matplotlib (psutil on Windows), and an MPI implementation (Open MPI, MPICH or MS-MPI). The number of processes must be a perfect square.

```bash
pip install -r requirements.txt
pytest -v                                    # unit tests + MPI consistency checks

mpiexec -n 4 python main.py --dataset synthetic --n 2000
mpiexec -n 4 python main.py --dataset mnist --n 20000 --l 500 --k 100 --matrix-free
```

`main.py` prints the runtime, the relative error and the measured peak memory per rank. With `--output file.json` it appends one record per run. See `python main.py --help` for all options (`--sigma`, `--chunk-size`, `--use-cache-blocking`, `--sketch`, ...).

**Datasets** are not included. Download the LIBSVM versions from the [LIBSVM datasets page](https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/) into `data/datasets/`:

| Dataset | File | Features | Default $c$ |
|---|---|---|---|
| MNIST | `data/datasets/mnist.scale` | 780 | 100 |
| YearPredictionMSD | `data/datasets/YearPredictionMSD` (decompressed `.bz2`) | 90 | $10^4$ |

**Reproducing the results:**

```bash
# MPI x BLAS grid (results/mpi_blas_grid.json) and heatmap
python experiments/run_mpi_blas_grid.py --dataset mnist --n 20000 --l 500 --k 100 --reps 3
python experiments/run_mpi_blas_grid.py --dataset year  --n 20000 --l 500 --k 100 --reps 3
python scaling_analysis.py

# Accuracy experiments (n = 5000) and runtime vs n
python experiments/accuracy_sweep.py all
python experiments/runtime_comparison.py

# Figures
cd plots && python generate_all_figures.py
```

## Repository layout

```
main.py                       MPI entry point: data loading, grid setup, timing, JSON output
nystrom.py                    distributed Nyström pipeline, error, diagnostics
data/kernel.py                RBF kernel blocks (naive, cache-blocked, chunked/streaming)
data/sketch.py                Gaussian sketch (SRHT-style and sparse sketches are experimental)
data/libsvm_loader.py         reader for LIBSVM files, row ranges only
experiments/                  scripts that produce every result file
scaling_analysis.py           MPI x BLAS heatmap
plots/                        plotting scripts, the JSON data they read, and plots/figures/
results/                      MPI x BLAS benchmark records
tests/                        unit tests and MPI consistency checks
```

## Reference

J. A. Tropp, A. Yurtsever, M. Udell, V. Cevher. *Fixed-Rank Approximation of a Positive-Semidefinite Matrix from Streaming Data.* NeurIPS 2017.
