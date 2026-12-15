#!/usr/bin/env python3
"""Compara N algoritmos por dataset con los mismos indicadores de la tesis (generaliza los
scripts compare_*.py, que solo comparan pares).

Por dataset (nunca se mezclan datasets en una misma prueba), con las corridas pareadas por semilla:
  - Indicadores: HV, complejidad / error / tamaño del frente de la solución de mejor exactitud de
    cada corrida, FE hasta el 95 % del HV final, y tiempo de reloj.
  - Prueba global de Friedman (si hay >= 3 algoritmos) y, por pares, Wilcoxon pareado con
    corrección de Holm dentro de cada indicador y dataset, con el tamaño de efecto Â12.
  - Figuras: cajas de HV, frente combinado, error por banda de complejidad, convergencia y tiempo.

Uso:
    python compare_multi.py --algos tssparseea pmmoea dkca secso --out comparison_nuevos
    python compare_multi.py --results-dir results_tesis/normal_results --algos snsgaii moeackf tssparseea

Un dataset donde un algoritmo no corrió simplemente no lo incluye; con un solo algoritmo se
reporta solo la descripción. El tiempo solo es comparable si todas las corridas se lanzaron con la
misma configuración (procesos en paralelo, hebras) y sin otra carga en el equipo.
"""
import argparse
import itertools
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon

import comparison_lib as lib

NAMES = {"moeackf": "MOEA-CKF", "snsgaii": "S-NSGA-II", "tssparseea": "TS-SparseEA", "pmmoea": "PM-MOEA",
         "dkca": "DKCA", "secso": "S-ECSO", "slmea": "SLMEA", "sparseea2": "SparseEA2"}
COLORS = {"tssparseea": "#4C72B0", "pmmoea": "#DD8452", "dkca": "#55A868", "secso": "#C44E52",
          "slmea": "#8172B3", "snsgaii": "#937860", "moeackf": "#DA8BC3", "sparseea2": "#64B5CD"}
DS_NAMES = {**lib.DS_NAMES, 7: "Ecoli", 8: "Movement Libras", 9: "Colon", 10: "Madelon", 11: "BASEHOCK",
            12: "Hill Valley", 13: "LSVT"}
METRICS = [  # clave, etiqueta, mayor_es_mejor
    ("hv", "Hipervolumen (HV)", True),
    ("complexity", "Complejidad de la mejor red (frac. de pesos activos)", False),
    ("error", "Error de entrenamiento de la mejor red", False),
    ("front_size", "Tamaño del frente (# soluciones no dominadas)", None),
    ("fe95", "FE hasta alcanzar el 95 % del HV final", False),
    ("time_s", "Tiempo de ejecución (s)", False),
]


def combo(results_dir: Path, ds: int, algo: str) -> Path:
    return lib.combo_dir(results_dir, ds, algo)


def load_dataset(results_dir: Path, ds: int, algos: list[str]) -> dict:
    """Devuelve {algo: DataFrame indexado por semilla con todos los indicadores por corrida}."""
    out = {}
    for algo in algos:
        d = combo(results_dir, ds, algo)
        if not (d / "results.csv").exists():
            continue
        res = pd.read_csv(d / "results.csv").set_index("seed")
        nh = int(res["nhidden"].iloc[0])
        best = lib.load_all_runs_best_accuracy(d / "fronts", algo, ds, nh, set(res.index)).set_index("seed")
        conv = pd.read_csv(d / "convergence.csv")
        if "fe" not in conv:  # corridas antiguas: el CSV no trae FE por fila
            conv = lib.approximate_fe(conv).rename(columns={"fe_approx": "fe"})
        fe95 = {}
        for seed, g in conv.groupby("seed"):
            g = g.sort_values("fe")
            cm = np.maximum.accumulate(g["hv"].to_numpy())
            fe95[seed] = float(g["fe"].to_numpy()[np.argmax(cm >= 0.95 * cm[-1])])
        df = pd.DataFrame({"hv": res["hv"], "time_s": res["time_s"], "complexity": best["f1_complexity"],
                           "error": best["f2_train_error"], "front_size": best["front_size"],
                           "fe95": pd.Series(fe95)})
        out[algo] = df
    return out


def wide(data: dict, metric: str) -> pd.DataFrame:
    w = pd.DataFrame({a: d[metric] for a, d in data.items()}).dropna()
    return w.sort_index()


def iqr_text(v: np.ndarray, fmt: str = ".4f") -> str:
    q1, q3 = np.percentile(v, [25, 75])
    return f"{np.median(v):{fmt}} [{q1:{fmt}}, {q3:{fmt}}]"


def pairwise(w: pd.DataFrame, alpha: float) -> list[dict]:
    pairs = list(itertools.combinations(w.columns, 2))
    raw = []
    for a, b in pairs:
        x, y = w[a].to_numpy(), w[b].to_numpy()
        raw.append(1.0 if np.all(x == y) else float(wilcoxon(x, y).pvalue))
    holm = lib.holm_bonferroni(raw)
    return [{"algo_a": a, "algo_b": b, "p_raw": p, "p_holm": h, "a12_a_gt_b": lib.vargha_delaney_a12_paired(w[a].to_numpy(), w[b].to_numpy()),
             "significant": h < alpha} for (a, b), p, h in zip(pairs, raw, holm)]


def analyze(data: dict, ds: int, alpha: float):
    """Estadística por indicador. Devuelve (markdown, filas descriptivas, filas Friedman, filas por pares)."""
    algos = list(data)
    md = [f"## Dataset {ds} ({DS_NAMES.get(ds, ds)}) — {len(wide(data, 'hv'))} corridas pareadas por semilla\n"]
    desc, fried, pairs = [], [], []
    for key, label, _ in METRICS:
        w = wide(data, key)
        md.append(f"### {label}\n")
        md.append("| Algoritmo | Mediana [IQR] | Media ± DE | Rango medio |\n|---|---|---|---|")
        ranks = w.rank(axis=1, method="average").mean() if len(algos) > 1 else pd.Series(np.nan, index=w.columns)
        fmt = ".1f" if key in ("fe95", "time_s", "front_size") else ".4f"
        for a in w.columns:
            v = w[a].to_numpy()
            md.append(f"| {NAMES[a]} | {iqr_text(v, fmt)} | {v.mean():{fmt}} ± {v.std(ddof=1):{fmt}} | {ranks[a]:.2f} |")
            desc.append({"dataset": ds, "metric": key, "algo": a, "n": len(v), "median": np.median(v),
                         "q1": np.percentile(v, 25), "q3": np.percentile(v, 75), "mean": v.mean(), "std": v.std(ddof=1),
                         "mean_rank": ranks[a]})
        md.append("\n(Rango medio: 1 = valor más bajo del indicador; en HV, un rango mayor es mejor.)")
        if len(w.columns) >= 3:
            try:
                chi, p = friedmanchisquare(*[w[a].to_numpy() for a in w.columns])
            except ValueError:  # columnas idénticas
                chi, p = 0.0, 1.0
            md.append(f"\nFriedman: χ² = {chi:.2f}, p = {p:.3g}")
            fried.append({"dataset": ds, "metric": key, "chi2": chi, "p": p, "n_algos": len(w.columns)})
        if len(w.columns) >= 2:
            pr = pairwise(w, alpha)
            sig = [r for r in pr if r["significant"]]
            md.append("\nPares con diferencia significativa (Wilcoxon pareado, Holm, α = %.2f):" % alpha)
            md.append("" if sig else "ninguno")
            for r in sig:
                md.append(f"- {NAMES[r['algo_a']]} vs {NAMES[r['algo_b']]}: p_Holm = {r['p_holm']:.2g}, "
                          f"Â12(A>B) = {r['a12_a_gt_b']:.3f}")
            pairs.extend({"dataset": ds, "metric": key, **r} for r in pr)
        md.append("")
    return "\n".join(md), desc, fried, pairs


# ----------------------------------------------------------------------------- figuras

def fig_hv(all_data: dict, out: Path, fried: pd.DataFrame, key: str = "hv", ylabel: str = "Hipervolumen (HV)",
           name: str = "hv_boxplot.png"):
    dss = sorted(all_data)
    ncols = min(3, len(dss)); nrows = -(-len(dss) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.6 * ncols, 4.6 * nrows), squeeze=False)
    for ax in axes.ravel()[len(dss):]:
        ax.axis("off")
    for ax, ds in zip(axes.ravel(), dss):
        w = wide(all_data[ds], key)
        bp = ax.boxplot([w[a] for a in w.columns], widths=0.6, patch_artist=True, showfliers=False,
                        medianprops={"color": "black", "linewidth": 1.5})
        rng = np.random.default_rng(0)
        for i, a in enumerate(w.columns, start=1):
            bp["boxes"][i - 1].set_facecolor(COLORS[a]); bp["boxes"][i - 1].set_alpha(0.55)
            ax.scatter(i + rng.uniform(-0.12, 0.12, len(w)), w[a], s=12, color=COLORS[a], edgecolor="black", linewidth=0.3, zorder=3)
        ax.set_xticks(range(1, len(w.columns) + 1))
        ax.set_xticklabels([NAMES[a] for a in w.columns], rotation=25, ha="right")
        row = fried[(fried.dataset == ds) & (fried.metric == key)] if len(fried) else fried
        title = f"ds{ds} {DS_NAMES.get(ds, '')}"
        if len(row):
            title += f"\nFriedman p = {row.p.iloc[0]:.2g}"
        ax.set_title(title, fontsize=11); ax.grid(axis="y", alpha=0.3)
    for r in range(nrows):
        axes[r][0].set_ylabel(ylabel)
    fig.tight_layout(); fig.savefig(out / name, dpi=200, bbox_inches="tight"); plt.close(fig)


def raw_points(d: Path, algo: str, ds: int, nh: int) -> np.ndarray:
    files = sorted((d / "fronts").glob(f"{lib.ALGO_LABELS[algo]}_ds{ds}_nh{nh}_run*_front.csv"))
    return np.vstack([lib.load_front_csv(f).to_numpy() for f in files])


def fig_fronts(results_dir: Path, ds: int, algos: list[str], out: Path) -> list[str]:
    fronts, nh = {}, None
    for a in algos:
        d = combo(results_dir, ds, a)
        nh = int(pd.read_csv(d / "results.csv")["nhidden"].iloc[0])
        fronts[a] = (lib.combined_front(raw_points(d, a, ds, nh)), raw_points(d, a, ds, nh))
    fig, ax = plt.subplots(figsize=(6.4, 5))
    for a in algos:
        f = fronts[a][0]
        ax.scatter(f[:, 0], f[:, 1], s=36, color=COLORS[a], label=NAMES[a], zorder=3)
        ax.step(f[:, 0], f[:, 1], where="post", color=COLORS[a], alpha=0.6, linewidth=1.2, zorder=2)
    ax.set_xlabel("f1: complejidad (fracción de pesos activos)"); ax.set_ylabel("f2: error de entrenamiento")
    allp = np.vstack([fronts[a][0] for a in algos])
    ax.set_xlim(-0.01, allp[:, 0].max() * 1.12 + 0.005)
    ax.set_ylim(max(0.0, allp[:, 1].min() - 0.05), min(1.02, allp[:, 1].max() * 1.08 + 0.03))
    ax.grid(True, linestyle="--", alpha=0.4); ax.legend()
    ax.set_title(f"Frente combinado (unión no dominada) — {DS_NAMES.get(ds, ds)}\n(ejes ajustados a los datos)", fontsize=11)
    fig.tight_layout(); fig.savefig(out / f"ds{ds}_combined_front.png", dpi=170, bbox_inches="tight"); plt.close(fig)
    lines = [f"## Dataset {ds} ({DS_NAMES.get(ds, ds)}) — frente combinado\n", "| Algoritmo | Puntos del frente combinado |", "|---|---|"]
    lines += [f"| {NAMES[a]} | {len(fronts[a][0])} |" for a in algos]
    if len(algos) >= 2:
        lines += ["", "C(A, B): fracción del frente de B cubierta (dominada o igualada) por el frente de A.\n",
                  "| A \\ B | " + " | ".join(NAMES[b] for b in algos) + " |", "|---" * (len(algos) + 1) + "|"]
        for a in algos:
            lines.append(f"| {NAMES[a]} | " + " | ".join("—" if a == b else f"{lib.c_metric(fronts[a][0], fronts[b][0])[0]:.3f}" for b in algos) + " |")
    # bandas de complejidad (deciles del pool de puntos crudos de todos los algoritmos)
    pool = pd.concat([pd.DataFrame(fronts[a][1], columns=["f1", "f2"]).assign(algo=a) for a in algos], ignore_index=True)
    pool["band"] = pd.qcut(pool["f1"], q=10, duplicates="drop")
    med = pool.groupby(["band", "algo"], observed=True)["f2"].median().unstack("algo")
    bands = sorted(med.index, key=lambda iv: iv.left)
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for a in algos:
        ax.plot([b.mid for b in bands], [med.loc[b].get(a, np.nan) for b in bands], marker="o", color=COLORS[a], label=NAMES[a])
    ax.set_xlabel("Complejidad (centro de la banda)"); ax.set_ylabel("Error de entrenamiento mediano")
    ax.set_title(f"Error por banda de complejidad — {DS_NAMES.get(ds, ds)}"); ax.grid(True, linestyle="--", alpha=0.4); ax.legend()
    fig.tight_layout(); fig.savefig(out / f"ds{ds}_complexity_bands.png", dpi=170, bbox_inches="tight"); plt.close(fig)
    return lines + [f"\n![frente](ds{ds}_combined_front.png) ![bandas](ds{ds}_complexity_bands.png)\n"]


def fig_convergence(results_dir: Path, ds: int, algos: list[str], out: Path):
    fig, ax = plt.subplots(figsize=(7, 5))
    all_curves = []
    for a in algos:
        conv = pd.read_csv(combo(results_dir, ds, a) / "convergence.csv")
        if "fe" not in conv:
            conv = lib.approximate_fe(conv).rename(columns={"fe_approx": "fe"})
        maxfe = float(conv["maxfe"].iloc[0]); grid = np.linspace(0, maxfe, 120)
        curves = np.array([np.interp(grid, g.sort_values("fe")["fe"], g.sort_values("fe")["hv"]) for _, g in conv.groupby("seed")])
        all_curves.append(curves)
        ax.plot(grid, np.median(curves, axis=0), color=COLORS[a], label=NAMES[a], linewidth=1.6)
        ax.fill_between(grid, np.percentile(curves, 10, axis=0), np.percentile(curves, 90, axis=0), color=COLORS[a], alpha=0.15)
    ax.set_xlabel("Evaluaciones de función (FE)"); ax.set_ylabel("HV (mediana y banda P10–P90)")
    ax.set_title(f"Convergencia — {DS_NAMES.get(ds, ds)}"); ax.legend(loc="lower right"); ax.grid(True, linestyle="--", alpha=0.4)
    late = np.concatenate([np.median(c, axis=0)[grid > 0.05 * maxfe] for c in all_curves])
    top = max(c.max() for c in all_curves)
    ax.set_ylim(late.min() - 0.04, top + 0.02)  # el arranque (HV casi 0 en algunos) queda fuera del recuadro
    ax.text(0.01, 0.01, "eje y acotado: el HV inicial de algunos algoritmos queda bajo el recuadro", transform=ax.transAxes, fontsize=7, color="gray")
    fig.tight_layout(); fig.savefig(out / f"ds{ds}_convergence.png", dpi=170, bbox_inches="tight"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", type=Path, default=Path("results_tesis/normal_results"))
    ap.add_argument("--algos", nargs="+", required=True, help="claves en minúsculas: " + ", ".join(NAMES))
    ap.add_argument("--out", type=Path, default=Path("comparison_nuevos"))
    ap.add_argument("--alpha", type=float, default=0.05)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    all_data, report, desc, fried, pairs = {}, [], [], [], []
    for ds in sorted({int(p.name[2:].split("_")[0]) for p in args.results_dir.glob("ds*_*")}):
        present = [a for a in args.algos if (combo(args.results_dir, ds, a) / "results.csv").exists()]
        if not present:
            continue
        data = load_dataset(args.results_dir, ds, present)
        common = sorted(set.intersection(*[set(d.index) for d in data.values()]))
        data = {a: d.loc[common] for a, d in data.items()}
        all_data[ds] = data
        md, dd, ff, pp = analyze(data, ds, args.alpha)
        report.append(md); desc += dd; fried += ff; pairs += pp
        fig_convergence(args.results_dir, ds, present, args.out)
        report.append("\n".join(fig_fronts(args.results_dir, ds, present, args.out)))
        print(f"ds{ds}: {', '.join(NAMES[a] for a in present)} ({len(common)} corridas pareadas)")
    fried_df = pd.DataFrame(fried)
    fig_hv(all_data, args.out, fried_df)
    fig_hv(all_data, args.out, fried_df, key="time_s", ylabel="Tiempo de ejecución (s)", name="time_boxplot.png")
    pd.DataFrame(desc).to_csv(args.out / "descriptivo.csv", index=False)
    fried_df.to_csv(args.out / "friedman.csv", index=False)
    pd.DataFrame(pairs).to_csv(args.out / "pares_wilcoxon_holm.csv", index=False)
    (args.out / "informe.md").write_text("# Comparación de " + ", ".join(NAMES[a] for a in args.algos) + "\n\n" + "\n\n".join(report), encoding="utf-8")
    print(f"Listo: {args.out}/informe.md, hv_boxplot.png, time_boxplot.png y las figuras por dataset")


if __name__ == "__main__":
    main()
