#!/usr/bin/env python3
"""ANN (PlatEMO original en MATLAB) vs. SNN (port C++): comparación por algoritmo y dataset con
las MISMAS métricas y pruebas del ángulo "plataforma" de la tesis (docs/metodologia_comparacion.md
§3.4, §6.2, §6.3, §6.5), extendida a los 8 algoritmos:

  * Indicadores (por dataset x algoritmo): HV del frente final, complejidad y accuracy (de ENTRENAMIENTO,
    1 - f2_train_error) de la red de mejor accuracy del frente (desempate por menor complejidad).
  * Prueba: Mann-Whitney U bilateral (muestras independientes: RNG e implementación distintos, no hay
    semilla que emparejar). Tamaño del efecto: Â12 de Vargha-Delaney NO pareado, con la SNN como primer
    grupo (Â12 = P(SNN > ANN)).
  * Corrección: Holm-Bonferroni dentro de cada familia dataset x algoritmo (m = 3: HV, complejidad,
    accuracy), como la familia `plataforma` de apply_corrections.py. Nunca entre familias.
  * Descriptivos: mediana [IQR] y media ± DE, Shapiro-Wilk informativo (lo trae comparison_lib).

Entradas: --snn-dir (results.csv + fronts/ por combinación, p. ej. results_tesis/principal) y --ann-dir
(ds<N>_<algo>_matlab/ con ds<N>_<algo>_matlab.csv, salida de matlab/ann_final.m). Una combinación sin
resultados en alguno de los dos lados se omite y se lista al final.

Uso:
    python compare_ann_snn.py
    python compare_ann_snn.py --snn-dir results_tesis/principal --ann-dir results_matlab --out comparison_ann_snn
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import comparison_lib as lib

LABEL_SNN = "SNN"
LABEL_ANN = "ANN-MATLAB"
# (clave, etiqueta, columna SNN, columna ANN, mejor = "alto" | "bajo")
METRICS = [("hv", "HV", "hv", "hv", "alto"),
           ("complexity", "Complejidad de la mejor red", "f1_complexity", "complexity", "bajo"),
           ("accuracy", "Accuracy de la mejor red", "accuracy", "accuracy", "alto")]


def efecto(a12: float) -> str:
    """Interpretación estándar de |Â12 - 0.5| (docs/metodologia_comparacion.md §6.3)."""
    d = abs(a12 - 0.5)
    return "insignificante" if d < 0.06 else "pequeño" if d < 0.14 else "mediano" if d < 0.21 else "grande"


def comparar_combo(snn_dir: Path, ann_dir: Path, ds: int, algo: str, alpha: float):
    snn = lib.load_results_csv(snn_dir, ds, algo, columns=("seed", "hv"))
    seeds = set(snn["seed"])
    nh = lib.nhidden_of(snn_dir, ds, algo)
    best = lib.load_all_runs_best_accuracy(lib.combo_dir(snn_dir, ds, algo) / "fronts", algo, ds, nh, seeds)
    snn_cols = {"hv": snn["hv"].to_numpy(), **{c: best[c].to_numpy() for c in ("f1_complexity", "accuracy")}}
    ann = lib.load_matlab_run_csv(ann_dir, ds, algo)
    ann_nh = int(pd.read_csv(lib.combo_dir(ann_dir, ds, algo, "_matlab") / f"ds{ds}_{algo}_matlab.csv")["nhidden"].iloc[0])
    assert ann_nh == nh, f"ds{ds} {algo}: ocultas SNN={nh} vs ANN={ann_nh}"

    results, rows, ps = [], [], []
    for key, label, c_snn, c_ann, _ in METRICS:
        res = lib.unpaired_comparison(snn_cols[c_snn], ann[c_ann].to_numpy(), LABEL_SNN, LABEL_ANN, alpha)
        results.append((key, label, res))
        ps.append(res["p_value"])
    p_holm = lib.holm_bonferroni(ps)
    for (key, label, res), ph, (_, _, _, _, mejor) in zip(results, p_holm, METRICS):
        s, a = res[LABEL_SNN], res[LABEL_ANN]
        a12 = res["a12"]
        if ph < alpha:   # a favor de quién (según el sentido "mejor" del indicador)
            ann_mayor = a["median"] > s["median"]
            gana = LABEL_ANN if ann_mayor == (mejor == "alto") else LABEL_SNN
        else:
            gana = "sin diferencia"
        rows.append({"dataset": ds, "algo": lib.ALGO_LABELS[algo], "metric": key, "n_snn": res["n"][0], "n_ann": res["n"][1],
                     "snn_median": s["median"], "snn_q1": s["iqr"][0], "snn_q3": s["iqr"][1], "snn_mean": s["mean"], "snn_std": s["std"],
                     "ann_median": a["median"], "ann_q1": a["iqr"][0], "ann_q3": a["iqr"][1], "ann_mean": a["mean"], "ann_std": a["std"],
                     "diff_median_ann_minus_snn": a["median"] - s["median"],
                     "p_value": res["p_value"], "p_holm": ph, "significant_holm": bool(ph < alpha),
                     "a12_snn_gt_ann": a12, "efecto": efecto(a12), "mejor": gana})
    md = [f"### {lib.ALGO_LABELS[algo]}  (ds{ds}, {nh} ocultas)\n"]
    for (key, label, res), ph in zip(results, p_holm):
        md.append(f"**{label}:**\n")
        md.append(lib.render_comparison_markdown(res, label))
        md.append(f"\np Holm (familia ds{ds} x {lib.ALGO_LABELS[algo]}, m=3): {ph:.4g}"
                  f"{'*' if ph < alpha else ''}.  Efecto: {efecto(res['a12'])}.\n")
    return "\n".join(md), rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--snn-dir", type=Path, default=Path("results_tesis/principal"))
    ap.add_argument("--ann-dir", type=Path, default=Path("results_matlab"))
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--out", type=Path, default=Path("comparison_ann_snn"))
    ap.add_argument("--min-runs", type=int, default=31, help="corridas mínimas por lado para incluir la combinación")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    dss = sorted({int(p.name[2:p.name.index("_")]) for p in args.ann_dir.glob("ds*_matlab")})
    rows, md_by_ds, omitidas = [], {}, []
    for ds in dss:
        for algo in lib.ALGO_LABELS:
            a_csv = args.ann_dir / f"ds{ds}_{algo}_matlab" / f"ds{ds}_{algo}_matlab.csv"
            s_csv = args.snn_dir / f"ds{ds}_{algo}" / "results.csv"
            if not a_csv.exists() or not s_csv.exists():
                omitidas.append(f"ds{ds} {algo}: falta " + ("ANN" if not a_csv.exists() else "SNN"))
                continue
            n_ann = len(pd.read_csv(a_csv)); n_snn = len(pd.read_csv(s_csv))
            if min(n_ann, n_snn) < args.min_runs:
                omitidas.append(f"ds{ds} {algo}: pocas corridas (ANN {n_ann}, SNN {n_snn})")
                continue
            md, r = comparar_combo(args.snn_dir, args.ann_dir, ds, algo, args.alpha)
            md_by_ds.setdefault(ds, []).append(md)
            rows += r
        print(f"ds{ds}: listo")
    if not rows:
        print("No hay combinaciones comparables."); return
    df = pd.DataFrame(rows)
    df.to_csv(args.out / "summary.csv", index=False)

    # Detalle por dataset
    for ds, parts in md_by_ds.items():
        (args.out / f"ds{ds}_ann_vs_snn.md").write_text(f"## Dataset {ds} ({lib.DS_NAMES.get(ds, ds)})\n\n" + "\n\n".join(parts))

    # Informe resumido
    L = ["# ANN (PlatEMO/MATLAB original) vs. SNN (port C++)\n",
         "Métricas y pruebas del ángulo *plataforma* de la tesis: HV, complejidad y accuracy (entrenamiento) de la red de mejor "
         "accuracy; Mann-Whitney U (independientes), Â12 no pareado con la SNN primero (Â12 = P(SNN > ANN); 0,5 = sin efecto), "
         "Holm-Bonferroni por familia dataset × algoritmo (m = 3), α = 0,05. 31 corridas por lado, 40 ocultas.\n",
         "**Salvedades:** (1) los espacios de búsqueda de hiperparámetros difieren (ANN: N y parámetros nativos; SNN: operadores); "
         "(2) los pesos de la ANN no tienen las restricciones de la SNN; (3) el accuracy es de entrenamiento y en la SNN está "
         "inflado por los empates de las salidas (ver CLAUDE.md); (4) el RNG y la implementación difieren, no hay emparejamiento por semilla.\n"]
    for key, label, *_ in METRICS:
        d = df[df.metric == key]
        L.append(f"## {label}\n")
        L.append("Mediana SNN / mediana ANN; `*` = significativo tras Holm; Â12 entre paréntesis.\n")
        algos = [lib.ALGO_LABELS[a] for a in lib.ALGO_LABELS]
        L.append("| Algoritmo | " + " | ".join(f"ds{s}" for s in dss) + " |")
        L.append("|---|" + "---|" * len(dss))
        for al in algos:
            cells = []
            for s in dss:
                r = d[(d.algo == al) & (d.dataset == s)]
                if r.empty:
                    cells.append("–"); continue
                r = r.iloc[0]
                cells.append(f"{r.snn_median:.3f} / {r.ann_median:.3f}{'*' if r.significant_holm else ''} ({r.a12_snn_gt_ann:.2f})")
            L.append(f"| {al} | " + " | ".join(cells) + " |")
        n = len(d)
        L.append(f"\nCombinaciones: {n}. Significativas tras Holm: {int(d.significant_holm.sum())}; "
                 f"a favor de la ANN: {int((d.mejor == LABEL_ANN).sum())}; a favor de la SNN: {int((d.mejor == LABEL_SNN).sum())}; "
                 f"sin diferencia: {int((d.mejor == 'sin diferencia').sum())}. "
                 f"Efecto grande (|Â12−0,5| ≥ 0,21): {int((d.efecto == 'grande').sum())}.\n")
    L.append("## Por dataset (HV)\n")
    L.append("| Dataset | ANN mejor | SNN mejor | sin diferencia |\n|---|---|---|---|")
    for s in dss:
        d = df[(df.metric == "hv") & (df.dataset == s)]
        L.append(f"| ds{s} | {int((d.mejor == LABEL_ANN).sum())} | {int((d.mejor == LABEL_SNN).sum())} | {int((d.mejor == 'sin diferencia').sum())} |")
    if omitidas:
        L.append("\n## Combinaciones omitidas\n")
        L += [f"- {o}" for o in omitidas]
    (args.out / "informe.md").write_text("\n".join(L) + "\n")
    print(f"Escrito en {args.out}/ (informe.md, summary.csv, ds*_ann_vs_snn.md). Omitidas: {len(omitidas)}")


if __name__ == "__main__":
    main()
