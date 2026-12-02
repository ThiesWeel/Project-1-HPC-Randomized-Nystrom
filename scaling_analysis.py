"""
Scaling analysis: heatmap of runtime vs (MPI ranks, BLAS threads).

Reads the records written by main.py / experiments/run_mpi_blas_grid.py and
plots, per dataset, the best runtime over repetitions for every configuration.

    python scaling_analysis.py [results/mpi_blas_grid.json]

Writes plots/heatmap_runtime.png and plots/heatmap_runtime.pdf.
"""

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

REPO_DIR = Path(__file__).resolve().parent
TITLES = {'mnist': 'MNIST (d=780)', 'year': 'YearPredictionMSD (d=90)', 'synthetic': 'Synthetic (d=10)'}


def load_experiment_data(filepath) -> list:
    """Load experiment records from a JSON file written by main.py."""
    with open(filepath, 'r') as f:
        return json.load(f)['experiments']


def extract_results(experiments: list) -> dict:
    """Best (minimum) runtime per dataset and (MPI ranks, BLAS threads)."""
    results = {}
    for exp in experiments:
        key = (exp['mpi_ranks'], exp['blas_threads'])
        runs = results.setdefault(exp['dataset'], {})
        runs[key] = min(runs.get(key, np.inf), exp['runtime_sec'])
    return results


def describe(experiments: list, dataset: str) -> str:
    e = next(x for x in experiments if x['dataset'] == dataset)
    mode = 'matrix-free' if e.get('matrix_free') else 'explicit'
    return f"n={e['n']:,}, l={e['l']}, k={e['k']}, c={e['sigma']:g}, {mode}"


def plot_heatmap(results: dict, experiments: list, save_path_png, save_path_pdf):
    datasets = [d for d in ('mnist', 'year', 'synthetic') if d in results]
    fig, axes = plt.subplots(1, len(datasets), figsize=(6 * len(datasets), 5), squeeze=False)

    for ax, dataset in zip(axes[0], datasets):
        data = results[dataset]
        p_values = sorted({key[0] for key in data})
        blas_values = sorted({key[1] for key in data})

        matrix = np.full((len(p_values), len(blas_values)), np.nan)
        for i, p in enumerate(p_values):
            for j, blas in enumerate(blas_values):
                if (p, blas) in data:
                    matrix[i, j] = data[(p, blas)]

        im = ax.imshow(matrix, cmap='RdYlGn_r', aspect='auto')
        fig.colorbar(im, ax=ax).set_label('Runtime (seconds)')

        ax.set_xticks(range(len(blas_values)))
        ax.set_xticklabels(blas_values)
        ax.set_yticks(range(len(p_values)))
        ax.set_yticklabels(p_values)
        ax.set_xlabel('BLAS threads per rank')
        ax.set_ylabel('MPI ranks')
        ax.set_title(f"{TITLES.get(dataset, dataset)}\n{describe(experiments, dataset)}", fontsize=10)

        for i, p in enumerate(p_values):
            for j, blas in enumerate(blas_values):
                if (p, blas) in data:
                    # White text on dark cells, black on light ones.
                    r, g, b, _ = im.cmap(im.norm(data[(p, blas)]))
                    dark = 0.299 * r + 0.587 * g + 0.114 * b < 0.5
                    total = p * blas
                    ax.text(j, i, f"{data[(p, blas)]:.1f} s\n{total} thread{'s' if total > 1 else ''}",
                            ha='center', va='center', fontsize=9,
                            color='white' if dark else 'black')

    fig.tight_layout()
    fig.savefig(save_path_png, dpi=150, bbox_inches='tight')
    fig.savefig(save_path_pdf, bbox_inches='tight')
    print(f"Saved: {save_path_png}\nSaved: {save_path_pdf}")
    return fig


def main():
    data_file = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO_DIR / 'results' / 'mpi_blas_grid.json'
    plots_dir = REPO_DIR / 'plots'
    plots_dir.mkdir(exist_ok=True)

    experiments = load_experiment_data(data_file)
    plot_heatmap(extract_results(experiments), experiments,
                 save_path_png=plots_dir / 'heatmap_runtime.png',
                 save_path_pdf=plots_dir / 'heatmap_runtime.pdf')


if __name__ == '__main__':
    main()
