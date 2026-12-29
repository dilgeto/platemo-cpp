#!/usr/bin/env python3
"""Control "ANN sin gradiente": separa el efecto del backprop del efecto de la representación SNN.

Tres grupos por dataset × algoritmo (40 ocultas, 31 corridas, semillas 50-80):
  SNN        port C++ SparseSNN, búsqueda evolutiva sola, hiperparámetros afinados con Optuna (results_tesis/principal)
  ANN-sg     port C++ SparseNN con --no-finetune: la MISMA búsqueda sin gradiente, pero con la ANN
             (pesos con signo, sesgos, tanh/sigmoide); parámetros por defecto, sin búsqueda
             (lanzar_faltantes.sh ann-sin-grad -> results_tesis/ann_sin_gradiente*)
  ANN-MATLAB PlatEMO original (Sparse_NN): una época de backprop por solución que NO cuenta como evaluación,
             hiperparámetros afinados (results_matlab)

Contrastes (Mann-Whitney U bilateral, muestras independientes; Â12 no pareado; Holm con m = 3 indicadores por
combinación y contraste, como compare_ann_snn.py):
  A) SNN vs ANN-sg      : mismo método de búsqueda, sin gradiente; lo que queda es la representación y la
                          decodificación de la SNN (pesos solo excitatorios, conteo de spikes, empates al azar).
  B) ANN-sg vs ANN-MATLAB: lo que añade el gradiente (y, mezclado, la búsqueda de hiperparámetros y la
                          implementación distinta: no es un efecto puro).
Descomposición de la brecha de HV: fracción = (HV_ANN-MATLAB - HV_ANN-sg) / (HV_ANN-MATLAB - HV_SNN), con medianas,
solo donde la brecha total es >= --min-gap (por defecto 0,02); puede salir <0 o >1.

Indicadores: HV, y complejidad y accuracy (de ENTRENAMIENTO) de la red de mejor accuracy del frente.

Salvedades: ANN-sg usa parámetros por defecto (favorece a la SNN, que está afinada); el RNG y la implementación de
ANN-MATLAB difieren; el accuracy de la SNN está inflado por los empates de las salidas.

Uso:
    python compare_ann_sin_gradiente.py
    python compare_ann_sin_gradiente.py --sg-dir results_tesis/ann_sin_gradiente results_tesis/ann_sin_gradiente_ds8
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import comparison_lib as lib
from compare_ann_snn import efecto

G_SNN, G_SG, G_ANN = "SNN", "ANN-sg", "ANN-MATLAB"
METRICS = [("hv", "HV", "alto"), ("complexity", "Complejidad de la mejor red", "bajo"),
           ("accuracy", "Accuracy de la mejor red", "alto")]


def cargar_cpp(d: Path, ds: int, algo: str) -> dict:
    """HV + complejidad/accuracy de la mejor red de un directorio al estilo results_tesis/principal."""
    df = lib.load_results_csv(d, ds, algo, columns=("seed", "hv"))
    nh = lib.nhidden_of(d, ds, algo)
    best = lib.load_all_runs_best_accuracy(lib.combo_dir(d, ds, algo) / "fronts", algo, ds, nh, set(df["seed"]))
    return {"hv": df["hv"].to_numpy(), "complexity": best["f1_complexity"].to_numpy(),
            "accuracy": best["accuracy"].to_numpy(), "nhidden": nh}


def buscar(dirs, ds: int, algo: str):
    for d in dirs:
        if (lib.combo_dir(d, ds, algo) / "results.csv").exists():
            return d
    return None


def gana(res, a_lab, b_lab, ph, mejor, alpha):
    if ph >= alpha:
        return "sin diferencia"
    b_mayor = res[b_lab]["median"] > res[a_lab]["median"]
    return b_lab if b_mayor == (mejor == "alto") else a_lab


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--snn-dir", type=Path, default=Path("results_tesis/principal"))
    ap.add_argument("--sg-dir", type=Path, nargs="+",
                    default=[Path("results_tesis/ann_sin_gradiente"), Path("results_tesis/ann_sin_gradiente_ds8")])
    ap.add_argument("--ann-dir", type=Path, default=Path("results_matlab"))
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--min-runs", type=int, default=31)
    ap.add_argument("--min-gap", type=float, default=0.02)
    ap.add_argument("--out", type=Path, default=Path("comparison_ann_sin_gradiente"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    rows, omitidas = [], []
    dss = sorted({int(p.name[2:p.name.index("_")]) for d in args.sg_dir if d.exists() for p in d.glob("ds*_*")})
    for ds in dss:
        for algo in lib.ALGO_LABELS:
            sg_dir = buscar(args.sg_dir, ds, algo)
            a_csv = args.ann_dir / f"ds{ds}_{algo}_matlab" / f"ds{ds}_{algo}_matlab.csv"
            s_csv = args.snn_dir / f"ds{ds}_{algo}" / "results.csv"
            falta = [n for n, ok in (("ANN-sg", sg_dir is not None), ("ANN-MATLAB", a_csv.exists()), ("SNN", s_csv.exists())) if not ok]
            if falta:
                omitidas.append(f"ds{ds} {algo}: falta {', '.join(falta)}"); continue
            snn, sg = cargar_cpp(args.snn_dir, ds, algo), cargar_cpp(sg_dir, ds, algo)
            ann = lib.load_matlab_run_csv(args.ann_dir, ds, algo)
            n = (len(snn["hv"]), len(sg["hv"]), len(ann))
            if min(n) < args.min_runs:
                omitidas.append(f"ds{ds} {algo}: pocas corridas (SNN {n[0]}, ANN-sg {n[1]}, ANN-MATLAB {n[2]})"); continue
            muestras = {G_SNN: snn, G_SG: sg, G_ANN: {k: ann[k].to_numpy() for k in ("hv", "complexity", "accuracy")}}
            r = {"dataset": ds, "algo": lib.ALGO_LABELS[algo]}
            for contraste, (a_lab, b_lab) in (("A", (G_SNN, G_SG)), ("B", (G_SG, G_ANN))):
                res = {k: lib.unpaired_comparison(muestras[a_lab][k], muestras[b_lab][k], a_lab, b_lab, args.alpha) for k, _, _ in METRICS}
                ph = lib.holm_bonferroni([res[k]["p_value"] for k, _, _ in METRICS])
                for (k, _, mejor), p in zip(METRICS, ph):
                    r[f"{k}_{contraste}_p_holm"] = p
                    r[f"{k}_{contraste}_a12"] = res[k]["a12"]          # P(primero > segundo)
                    r[f"{k}_{contraste}_efecto"] = efecto(res[k]["a12"])
                    r[f"{k}_{contraste}_mejor"] = gana(res[k], a_lab, b_lab, p, mejor, args.alpha)
            for g, lab in ((G_SNN, "snn"), (G_SG, "sg"), (G_ANN, "ann")):
                for k, _, _ in METRICS:
                    r[f"{k}_{lab}_median"] = float(np.median(muestras[g][k]))
            brecha = r["hv_ann_median"] - r["hv_snn_median"]
            r["hv_brecha_ann_menos_snn"] = brecha
            r["hv_fraccion_gradiente"] = (r["hv_ann_median"] - r["hv_sg_median"]) / brecha if brecha >= args.min_gap else np.nan
            rows.append(r)
        print(f"ds{ds}: listo")
    if not rows:
        print("No hay combinaciones comparables.", *omitidas, sep="\n  "); return
    df = pd.DataFrame(rows)
    df.to_csv(args.out / "summary.csv", index=False)

    dss = sorted(df.dataset.unique())
    L = ["# Control: ANN sin gradiente\n",
         "Tres grupos, 40 ocultas, 31 corridas (semillas 50-80): **SNN** (C++, afinada), **ANN-sg** (C++ `SparseNN --no-finetune`: "
         "la misma búsqueda sin gradiente, parámetros por defecto) y **ANN-MATLAB** (PlatEMO original, con una época de backprop por "
         "solución que no cuenta como evaluación, afinada). Contraste A = SNN vs ANN-sg (representación); contraste B = ANN-sg vs "
         "ANN-MATLAB (gradiente, mezclado con afinación e implementación). Mann-Whitney + Holm (m = 3 por combinación y contraste), "
         "Â12 no pareado. Medianas.\n",
         "**Salvedades:** ANN-sg usa parámetros por defecto (favorece a la SNN, que sí está afinada); RNG e implementación de "
         "ANN-MATLAB distintos; el accuracy de la SNN es de entrenamiento y está inflado por los empates.\n"]
    for k, label, _ in METRICS:
        L.append(f"## {label}\n\nSNN / ANN-sg / ANN-MATLAB. `*` tras el valor de ANN-sg: ANN-sg difiere de la SNN (Holm); `†` tras el de ANN-MATLAB: difiere de ANN-sg.\n")
        L.append("| Algoritmo | " + " | ".join(f"ds{s}" for s in dss) + " |")
        L.append("|---|" + "---|" * len(dss))
        for al in lib.ALGO_LABELS.values():
            cells = []
            for s in dss:
                q = df[(df.algo == al) & (df.dataset == s)]
                if q.empty:
                    cells.append("–"); continue
                q = q.iloc[0]
                sa = "*" if q[f"{k}_A_p_holm"] < args.alpha else ""
                sb = "†" if q[f"{k}_B_p_holm"] < args.alpha else ""
                cells.append(f"{q[f'{k}_snn_median']:.3f} / {q[f'{k}_sg_median']:.3f}{sa} / {q[f'{k}_ann_median']:.3f}{sb}")
            L.append(f"| {al} | " + " | ".join(cells) + " |")
        L.append("")
    L.append("## Cuánto de la brecha de HV es el gradiente\n")
    L.append(f"Fracción = (ANN-MATLAB − ANN-sg) / (ANN-MATLAB − SNN) en medianas de HV; solo si la brecha total ≥ {args.min_gap}. "
             "1 = todo el gradiente; 0 = nada (la brecha es la representación); <0 o >1 = el control cae fuera del tramo SNN–ANN.\n")
    L.append("| Algoritmo | " + " | ".join(f"ds{s}" for s in dss) + " |")
    L.append("|---|" + "---|" * len(dss))
    for al in lib.ALGO_LABELS.values():
        cells = []
        for s in dss:
            q = df[(df.algo == al) & (df.dataset == s)]
            if q.empty:
                cells.append("–"); continue
            f = q.iloc[0]["hv_fraccion_gradiente"]
            cells.append("(brecha pequeña)" if np.isnan(f) else f"{f:.2f}")
        L.append(f"| {al} | " + " | ".join(cells) + " |")
    L.append("")
    L.append("Mediana de la fracción por dataset: " + ", ".join(
        f"ds{s}: {df[df.dataset == s].hv_fraccion_gradiente.median():.2f}" for s in dss
        if df[df.dataset == s].hv_fraccion_gradiente.notna().any()) + ".\n")
    L.append("## Resumen de contrastes en HV\n")
    L.append("| Dataset | A: ANN-sg mejor | A: SNN mejor | A: sin dif. | B: ANN-MATLAB mejor | B: ANN-sg mejor | B: sin dif. |\n|---|---|---|---|---|---|---|")
    for s in dss:
        q = df[df.dataset == s]
        L.append(f"| ds{s} | {int((q.hv_A_mejor == G_SG).sum())} | {int((q.hv_A_mejor == G_SNN).sum())} | {int((q.hv_A_mejor == 'sin diferencia').sum())} "
                 f"| {int((q.hv_B_mejor == G_ANN).sum())} | {int((q.hv_B_mejor == G_SG).sum())} | {int((q.hv_B_mejor == 'sin diferencia').sum())} |")
    if omitidas:
        L.append("\n## Combinaciones omitidas\n")
        L += [f"- {o}" for o in omitidas]
    (args.out / "informe.md").write_text("\n".join(L) + "\n")
    print(f"Escrito en {args.out}/ (informe.md, summary.csv). Omitidas: {len(omitidas)}")


if __name__ == "__main__":
    main()
