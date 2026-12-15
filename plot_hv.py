#!/usr/bin/env python3
"""Figura de hipervolumen: una caja por algoritmo y dataset con las 31 corridas, las corridas
pareadas por semilla unidas por líneas finas, y la significancia del Wilcoxon pareado.

Uso:
    python plot_hv.py                                  # results_tesis/normal_results
    python plot_hv.py --results-dir results_tesis/bootstrap_results --suffix _bs --out comparison_tesis/hv/hv_bootstrap.png
    python plot_hv.py --algo-a tssparseea --algo-b snsgaii
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wilcoxon

import comparison_lib as lib

NAMES = {"moeackf": "MOEA-CKF", "snsgaii": "S-NSGA-II", "tssparseea": "TS-SparseEA", "pmmoea": "PM-MOEA",
         "dkca": "DKCA", "secso": "S-ECSO", "slmea": "SLMEA", "sparseea2": "SparseEA2"}
COLORS = ["#4C72B0", "#DD8452"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", type=Path, default=Path("results_tesis/normal_results"))
    ap.add_argument("--suffix", default="", help='"" (normal_results) o "_bs" (bootstrap_results)')
    ap.add_argument("--out", type=Path, default=Path("comparison_tesis/hv/hv_boxplot.png"))
    ap.add_argument("--alpha", type=float, default=0.05)
    lib.add_pair_args(ap)
    args = ap.parse_args()
    lib.apply_pair_args(args)
    a, b = lib.ALGOS
    datasets = lib.discover_datasets(args.results_dir, args.suffix)
    plt.rcParams.update({"font.size": 12})
    fig, axes = plt.subplots(1, len(datasets), figsize=(3.4 * len(datasets), 4.6), squeeze=False)
    for ax, ds in zip(axes[0], datasets):
        dfa = lib.load_results_csv(args.results_dir, ds, a, args.suffix, columns=("seed", "hv"))
        dfb = lib.load_results_csv(args.results_dir, ds, b, args.suffix, columns=("seed", "hv"))
        x, y, common = lib.align_by_seed(dfa, dfb, "hv", label_x=a, label_y=b)
        bp = ax.boxplot([x, y], widths=0.5, patch_artist=True, showfliers=False,
                        medianprops={"color": "black", "linewidth": 1.6})
        for patch, c in zip(bp["boxes"], COLORS):
            patch.set_facecolor(c); patch.set_alpha(0.55)
        for xi, yi in zip(x, y):
            ax.plot([1, 2], [xi, yi], color="gray", alpha=0.25, linewidth=0.6, zorder=1)
        rng = np.random.default_rng(0)
        for pos, v, c in ((1, x, COLORS[0]), (2, y, COLORS[1])):
            ax.scatter(pos + rng.uniform(-0.09, 0.09, len(v)), v, s=14, color=c, edgecolor="black",
                       linewidth=0.3, zorder=3)
        p = wilcoxon(x, y).pvalue
        top = max(x.max(), y.max()); low = min(x.min(), y.min()); span = top - low
        mark = ("*" if p < args.alpha else "n.s.") + f"  (p={p:.2g})"
        ax.plot([1, 1, 2, 2], [top + 0.03 * span, top + 0.06 * span, top + 0.06 * span, top + 0.03 * span], color="black", lw=1)
        ax.text(1.5, top + 0.08 * span, mark, ha="center", va="bottom", fontsize=10)
        ax.set_xticks([1, 2]); ax.set_xticklabels([NAMES[a], NAMES[b]], fontsize=11)
        ax.set_title(f"ds{ds}"); ax.grid(axis="y", alpha=0.3)
        ax.set_ylim(low - 0.05 * span, top + 0.22 * span)
    axes[0][0].set_ylabel("Hipervolumen (HV)")
    fig.suptitle(f"HV de {NAMES[a]} y {NAMES[b]} ({len(x)} corridas pareadas por semilla)", y=1.0)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=200, bbox_inches="tight")
    print(f"guardado: {args.out}")


if __name__ == "__main__":
    main()
