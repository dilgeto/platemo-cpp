#!/usr/bin/env python3
"""Figuras de publicación de la comparación ANN (MATLAB) vs. SNN (C++), a partir de
comparison_ann_snn/summary.csv (salida de compare_ann_snn.py).

  fig_diferencias   Heatmap de la mediana ANN − SNN por algoritmo (filas) y dataset (columnas), un panel por
                    indicador (HV, complejidad, accuracy). Color = quién es mejor (azul = ANN, rojo = SNN,
                    gris = sin diferencia; la complejidad se invierte porque menos es mejor); número = diferencia
                    de medianas con signo. Rayado = diferencia no significativa tras Holm.
  fig_pruebas       La prueba estadística: Â12 de Vargha-Delaney = P(la ANN sea mejor que la SNN en una corrida al
                    azar) con la estrella de significancia de Mann-Whitney + Holm (* p<0,05, ** p<0,01, *** p<0,001).
                    Marcas de la barra de color en los umbrales de tamaño del efecto (|Â12−0,5| = 0,06 / 0,14 / 0,21).

  --relative        En vez de fig_diferencias, genera fig_diferencias_relativa: HV y accuracy como diferencia relativa
                    100·(ANN − SNN)/SNN (en %, sobre las medianas) y la complejidad como diferencia en puntos
                    porcentuales de pesos activos (el relativo se dispara: la SNN tiene ~0,3 % de pesos activos).
                    El color satura en ±100 % en HV y accuracy; el número es el valor real.

  --sin-backprop    Compara la SNN con la ANN SIN ajuste fino (C++ SparseNN --no-finetune, `lanzar_faltantes.sh
                    ann-sin-grad`) en vez de la ANN de MATLAB. Lee los resultados directamente (no usa summary.csv),
                    aplica la misma prueba (Mann-Whitney + Holm, m = 3) y escribe en comparison_ann_sin_gradiente/.
                    Ojo: esa ANN usa hiperparámetros por defecto y la SNN está afinada.

Uso:
    python plot_ann_snn.py [--sin-backprop] [--summary comparison_ann_snn/summary.csv] [--out comparison_ann_snn] [--width 7.16] [--lang es|en] [--relative]
Genera PDF (vectorial) y PNG de cada figura.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle

matplotlib.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "DejaVu Sans",
                            "font.size": 7, "axes.linewidth": 0.5})

INK = "#1a1a1a"        # tinta de texto (nunca el color de la serie)
MUTED = "#6b6b6b"
NODATA = "#f4f4f4"
# Divergente azul <-> rojo con punto medio gris neutro (paleta de referencia de dataviz: azul 600/400/200, rojo, gris #efefef).
CMAP = LinearSegmentedColormap.from_list("ann_snn", [
    "#a82a2c", "#ec4647", "#f4a3a4", "#efefef", "#9dc8f7", "#338ced", "#1757ac"])

NAMES = {"SNSGAII": "S-NSGA-II", "MOEACKF": "MOEA-CKF", "TSSPARSEEA": "TS-SparseEA", "PMMOEA": "PM-MOEA",
         "DKCA": "DKCA", "SECSO": "S-ECSO", "SLMEA": "SLMEA", "SPARSEEA2": "SparseEA2"}
DSORD = [1, 2, 3, 4, 7, 8]
TXT = {
    "es": {"hv": "HV", "complexity": "Complejidad de la mejor red", "accuracy": "Accuracy de la mejor red",
           "diff": "Mediana ANN − SNN", "better": "mejor", "ns": "Rayado: no significativo (Holm, α = 0,05)",
           "rel": "HV y accuracy: 100·(ANN − SNN)/SNN en %, sobre medianas (color saturado en ±100 %)",
           "rel2": "Complejidad: diferencia en puntos porcentuales (pp) de pesos activos",
           "p_ann": "P(ANN mejor que SNN)  (Â12 orientado)", "stars": "* p < 0,05   ** p < 0,01   *** p < 0,001  (Mann-Whitney, Holm)",
           "eff": "umbrales de efecto", "dec": ","},
    "en": {"hv": "HV", "complexity": "Complexity of the best network", "accuracy": "Accuracy of the best network",
           "diff": "Median ANN − SNN", "better": "better", "ns": "Hatched: not significant (Holm, α = 0.05)",
           "rel": "HV and accuracy: 100·(ANN − SNN)/SNN in %, on medians (colour saturates at ±100 %)",
           "rel2": "Complexity: difference in percentage points (pp) of active weights",
           "p_ann": "P(ANN better than SNN)  (oriented Â12)", "stars": "* p < 0.05   ** p < 0.01   *** p < 0.001  (Mann-Whitney, Holm)",
           "eff": "effect thresholds", "dec": "."},
}
METRICS = ["hv", "complexity", "accuracy"]
LOWER_BETTER = {"complexity"}


def fmt(x, nd, dec, sign=True):
    if abs(x) < 0.5 * 10 ** (-nd): x = 0.0            # evita "−0,00" / "+0,00"
    s = f"{x:+.{nd}f}" if (sign and x != 0) else f"{x:.{nd}f}"
    s = s.replace("-", "−")
    return s.replace(".", dec)


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


def orientar(d):
    d["ann_better_sign"] = np.where(d.metric.isin(LOWER_BETTER), -1.0, 1.0) * d.diff_median_ann_minus_snn   # >0: ANN mejor
    d["p_ann_better"] = np.where(d.metric.isin(LOWER_BETTER), d.a12_snn_gt_ann, 1.0 - d.a12_snn_gt_ann)
    return d


def load_sin_backprop(snn_dir, sg_dirs, min_runs=31):
    """Tabla con las mismas columnas que summary.csv, para ANN sin backprop (grupo "ANN") contra SNN."""
    import comparison_lib as lib
    from compare_ann_sin_gradiente import buscar, cargar_cpp
    rows, omitidas = [], []
    for ds in DSORD:
        for key, algo in lib.ALGO_LABELS.items():
            sg_dir = buscar(sg_dirs, ds, key)
            if sg_dir is None or not (lib.combo_dir(snn_dir, ds, key) / "results.csv").exists():
                if sg_dir is None and (lib.combo_dir(snn_dir, ds, key) / "results.csv").exists():
                    omitidas.append(f"ds{ds} {algo}: falta la ANN sin backprop")
                continue
            snn, ann = cargar_cpp(snn_dir, ds, key), cargar_cpp(sg_dir, ds, key)
            n = (len(snn["hv"]), len(ann["hv"]))
            if min(n) < min_runs:
                omitidas.append(f"ds{ds} {algo}: pocas corridas (SNN {n[0]}, ANN {n[1]})"); continue
            res = [lib.unpaired_comparison(snn[m], ann[m], "SNN", "ANN", 0.05) for m in METRICS]
            for m, r, ph in zip(METRICS, res, lib.holm_bonferroni([r["p_value"] for r in res])):
                med_snn, med_ann = float(np.median(snn[m])), float(np.median(ann[m]))
                rows.append({"algo": algo, "dataset": ds, "metric": m, "snn_median": med_snn,
                             "diff_median_ann_minus_snn": med_ann - med_snn, "a12_snn_gt_ann": r["a12"],
                             "p_holm": ph, "significant_holm": bool(ph < 0.05)})
    if not rows:
        raise SystemExit("No hay resultados de la ANN sin backprop en: " + ", ".join(map(str, sg_dirs)) +
                         "\nGenerarlos con `./lanzar_faltantes.sh ann-sin-grad` y ordenarlos (ver CLAUDE.md), o indicar --sg-dir.")
    if omitidas:
        print(f"Celdas vacías ({len(omitidas)}):", *omitidas, sep="\n  ")
    return pd.DataFrame(rows)


def grid(d, metric, col, algos):
    g = d[d.metric == metric].pivot(index="algo", columns="dataset", values=col)
    return g.reindex(index=algos, columns=DSORD)


def text_ink(rgba):
    r, g, b = rgba[:3]
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return "white" if lum < 0.40 else INK


def draw_panel(ax, vals, labels, norm, sig, algos, show_rows, title, hatch_ns, extra=None):
    ax.set_xlim(0, len(DSORD)); ax.set_ylim(len(algos), 0)
    for i, a in enumerate(algos):
        for j, s in enumerate(DSORD):
            v = vals.loc[a, s]
            if np.isnan(v):
                ax.add_patch(Rectangle((j, i), 1, 1, facecolor=NODATA, edgecolor="white", lw=1.2))
                ax.text(j + .5, i + .5, "–", ha="center", va="center", color=MUTED, fontsize=7)
                continue
            rgba = CMAP(norm(v))
            ax.add_patch(Rectangle((j, i), 1, 1, facecolor=rgba, edgecolor="white", lw=1.2))
            if hatch_ns and not sig.loc[a, s]:
                ax.add_patch(Rectangle((j, i), 1, 1, facecolor="none", edgecolor="white", hatch="////", lw=0))
            if extra is None:
                ax.text(j + .5, i + .5, labels.loc[a, s], ha="center", va="center", color=text_ink(rgba), fontsize=7)
            else:   # valor centrado y estrellas pequeñas en la esquina superior derecha
                ax.text(j + .5, i + .56, labels.loc[a, s], ha="center", va="center", color=text_ink(rgba), fontsize=7)
                ax.text(j + .96, i + .05, extra.loc[a, s], ha="right", va="top", color=text_ink(rgba), fontsize=5.5)
    ax.set_xticks(np.arange(len(DSORD)) + .5); ax.set_xticklabels([f"ds{s}" for s in DSORD])
    ax.set_yticks(np.arange(len(algos)) + .5)
    ax.set_yticklabels([NAMES[a] for a in algos] if show_rows else [""] * len(algos))
    ax.xaxis.tick_top(); ax.tick_params(length=0, pad=2)
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.set_title(title, loc="left", fontsize=7.5, fontweight="bold", color=INK, pad=14)


def colorbar(fig, ax, norm, label, ticks, ticklabels, y=0.185, h=0.03):
    pos = ax.get_position()
    cax = fig.add_axes([pos.x0, y, pos.width, h])
    grad = np.linspace(norm.vmin, norm.vmax, 256)[None, :]
    cax.imshow(grad, aspect="auto", cmap=CMAP, norm=norm, extent=[norm.vmin, norm.vmax, 0, 1])
    cax.set_yticks([]); cax.set_xticks(ticks); cax.set_xticklabels(ticklabels, fontsize=6.5, color=INK)
    cax.get_xticklabels()[0].set_ha("left"); cax.get_xticklabels()[-1].set_ha("right")   # extremos hacia adentro
    cax.tick_params(length=2, width=0.5, pad=1.5)
    for sp in cax.spines.values(): sp.set_visible(False)
    cax.set_xlabel(label, fontsize=6.5, color=MUTED, labelpad=2)
    return cax


def order_algos(d):
    s = d[d.metric == "hv"].groupby("algo").p_ann_better.mean()
    algos = [a for a in s.sort_values(ascending=False).index]
    return algos + [a for a in NAMES if a not in algos]


def fig_diferencias_relativa(d, algos, T, width, out):
    """Como fig_diferencias, pero en porcentaje: relativo a la SNN en HV y accuracy; en puntos porcentuales en complejidad."""
    fig, axes = plt.subplots(1, 3, figsize=(width, 3.3), gridspec_kw={"left": 0.105, "right": 0.995, "top": 0.86, "bottom": 0.285, "wspace": 0.07})
    dec = T["dec"]
    for k, (m, ax) in enumerate(zip(METRICS, axes)):
        diff = grid(d, m, "diff_median_ann_minus_snn", algos)
        snn = grid(d, m, "snn_median", algos)
        sig = grid(d, m, "significant_holm", algos).fillna(False).astype(bool)
        if m in LOWER_BETTER:      # puntos porcentuales de pesos activos
            val = 100 * diff; vmax = float(np.ceil(np.nanmax(np.abs(val.values)) / 5) * 5); unit = " pp"
        else:                      # relativo a la mediana de la SNN
            val = 100 * diff / snn.abs(); vmax = 100.0; unit = " %"
        good = -val if m in LOWER_BETTER else val
        norm = Normalize(-vmax, vmax)
        labels = val.map(lambda x: "" if np.isnan(x) else fmt(x, 0, dec))   # la unidad va en el título
        draw_panel(ax, good, labels, norm, sig, algos, k == 0, T[m] + (" (Δ pp)" if m in LOWER_BETTER else " (Δ %)"), True)
        t = [-vmax, 0, vmax]
        sgn = -1 if m in LOWER_BETTER else 1
        tl = [fmt(sgn * x, 0, dec) + unit if x else "0" for x in t]
        colorbar(fig, ax, norm, f"← SNN {T['better']}   |   ANN {T['better']} →", t, tl)
    fig.text(0.105, 0.075, T["rel"], fontsize=6.5, color=MUTED, ha="left")
    fig.text(0.105, 0.045, T["rel2"], fontsize=6.5, color=MUTED, ha="left")
    fig.text(0.105, 0.015, T["ns"], fontsize=6.5, color=MUTED, ha="left")
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig_diferencias_relativa.{ext}", dpi=300)
    plt.close(fig)


def fig_diferencias(d, algos, T, width, out):
    fig, axes = plt.subplots(1, 3, figsize=(width, 3.15), gridspec_kw={"left": 0.105, "right": 0.995, "top": 0.86, "bottom": 0.255, "wspace": 0.07})
    dec = T["dec"]
    for k, (m, ax) in enumerate(zip(METRICS, axes)):
        diff = grid(d, m, "diff_median_ann_minus_snn", algos)
        good = grid(d, m, "ann_better_sign", algos)           # >0 -> ANN mejor
        sig = grid(d, m, "significant_holm", algos).fillna(False).astype(bool)
        vmax = np.nanmax(np.abs(good.values)); vmax = float(np.ceil(vmax * 20) / 20) or 0.05
        norm = Normalize(-vmax, vmax)
        labels = diff.map(lambda x: "" if np.isnan(x) else fmt(x, 2, dec))
        draw_panel(ax, good, labels, norm, sig, algos, k == 0, T[m], True)
        t = [-vmax, 0, vmax]
        sgn = -1 if m in LOWER_BETTER else 1               # etiqueta de la barra en unidades de "ANN − SNN"
        tl = [fmt(sgn * x, 2, dec) if x else "0" for x in t]
        colorbar(fig, ax, norm, f"← SNN {T['better']}   |   ANN {T['better']} →", t, tl)
    fig.text(0.105, 0.03, T["diff"] + "   ·   " + T["ns"], fontsize=6.5, color=MUTED, ha="left")
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig_diferencias.{ext}", dpi=300)
    plt.close(fig)


def fig_pruebas(d, algos, T, width, out):
    fig, axes = plt.subplots(1, 3, figsize=(width, 3.15), gridspec_kw={"left": 0.105, "right": 0.995, "top": 0.86, "bottom": 0.255, "wspace": 0.07})
    dec = T["dec"]
    norm = Normalize(0.0, 1.0)
    for k, (m, ax) in enumerate(zip(METRICS, axes)):
        p = grid(d, m, "p_ann_better", algos)
        ph = grid(d, m, "p_holm", algos)
        labels = p.copy().astype(object); st = p.copy().astype(object)
        for a in algos:
            for s in DSORD:
                v = p.loc[a, s]
                labels.loc[a, s] = "" if np.isnan(v) else fmt(v, 2, dec, sign=False)
                st.loc[a, s] = "" if np.isnan(v) else stars(ph.loc[a, s])
        sig = grid(d, m, "significant_holm", algos).fillna(False).astype(bool)
        draw_panel(ax, p, labels, norm, sig, algos, k == 0, T[m], False, extra=st)
        # La estrella va en el texto; sin estrella = no significativo.
        if k == 1:
            ticks = [0, 0.29, 0.5, 0.71, 1.0]
        else:
            ticks = [0, 0.29, 0.5, 0.71, 1.0]
        colorbar(fig, ax, norm, f"← SNN {T['better']}   |   ANN {T['better']} →", ticks,
                 [fmt(t, 2, dec, sign=False) if t != .5 else "0" + dec + "5" for t in ticks])
    fig.text(0.105, 0.048, T["p_ann"] + "   ·   " + T["stars"], fontsize=6.5, color=MUTED, ha="left")
    fig.text(0.105, 0.012, T["eff"] + ": " + ("0,29 / 0,36 / 0,44  y  0,56 / 0,64 / 0,71 = pequeño / mediano / grande" if dec == "," else
             "0.29 / 0.36 / 0.44  and  0.56 / 0.64 / 0.71 = small / medium / large"), fontsize=6.5, color=MUTED, ha="left")
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig_pruebas.{ext}", dpi=300)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--summary", type=Path, default=Path("comparison_ann_snn/summary.csv"))
    ap.add_argument("--out", type=Path, help="por defecto comparison_ann_snn (o comparison_ann_sin_gradiente)")
    ap.add_argument("--sin-backprop", action="store_true", help="ANN sin ajuste fino (C++) en vez de la de MATLAB")
    ap.add_argument("--snn-dir", type=Path, default=Path("results_tesis/principal"))
    ap.add_argument("--sg-dir", type=Path, nargs="+",
                    default=[Path("results_tesis/ann_sin_gradiente"), Path("results_tesis/ann_sin_gradiente_ds8")])
    ap.add_argument("--width", type=float, default=7.16, help="ancho en pulgadas (7,16 = dos columnas; 3,5 = una)")
    ap.add_argument("--lang", choices=["es", "en"], default="es")
    ap.add_argument("--relative", action="store_true", help="genera fig_diferencias_relativa (en %%) en vez de las figuras normales")
    a = ap.parse_args()
    a.out = a.out or Path("comparison_ann_sin_gradiente" if a.sin_backprop else "comparison_ann_snn")
    d = orientar(load_sin_backprop(a.snn_dir, a.sg_dir) if a.sin_backprop else pd.read_csv(a.summary))
    a.out.mkdir(parents=True, exist_ok=True)
    algos = order_algos(d)
    T = dict(TXT[a.lang])
    if a.sin_backprop:       # que la figura diga de qué ANN se trata
        ann = "ANN sin backprop" if a.lang == "es" else "ANN without backprop"
        T["diff"] = T["diff"].replace("ANN", ann)
        T["p_ann"] = T["p_ann"].replace("ANN", ann)
    if a.relative:
        fig_diferencias_relativa(d, algos, T, a.width, a.out)
        print(f"Escrito en {a.out}/: fig_diferencias_relativa.pdf/.png")
        return
    fig_diferencias(d, algos, T, a.width, a.out)
    fig_pruebas(d, algos, T, a.width, a.out)
    print(f"Escrito en {a.out}/: fig_diferencias.pdf/.png, fig_pruebas.pdf/.png")


if __name__ == "__main__":
    main()
