#!/usr/bin/env python3
"""Ordena las corridas finales de la tesis (results/2026081*) en la estructura que esperan
los scripts compare_*.py, sin modificar ni borrar nada de results/:

    results_tesis/principal/ds1_moeackf/{results.csv, convergence.csv, fronts/, convergence_runs/}
    results_tesis/extras/agosto_bootstrap/ds1_moeackf_bs/...   (las de agosto; ya no se reconstruyen: `results/` no está)

La asignación carpeta -> (normal | bootstrap, algoritmo, dataset) se dedujo así: la primera tanda
(13-ago por la mañana, más la corrida 185457 de MOEA-CKF en ds4) reproduce exactamente las
medianas de HV de la tabla de resultados de la tesis, y la segunda tanda tarda unas 5 veces más
(evaluación por remuestreo). Dos carpetas (MOEA-CKF en ds2) quedaron sin results.csv pero con las
31 corridas completas en tmp_runs/: aquí se fusionan.

Uso: python3 tools/organizar_resultados.py [--src results] [--out results_tesis]

Para incorporar corridas nuevas (cada carpeta de run_experiments.sh puede traer varias
combinaciones algoritmo-dataset; si se interrumpió y no tiene results.csv, se recupera desde
tmp_runs/ con las corridas que hayan terminado):

    python3 tools/organizar_resultados.py --agregar results_nuevos/20261215_101500 [...] \
        [--tipo normal|bootstrap] [--min-corridas 31] [--destino NOMBRE]
"""
import argparse
import re
import shutil
from pathlib import Path

import pandas as pd

NORMAL = {
    ("moeackf", 1): "20260813_074718", ("moeackf", 2): "20260813_075210",
    ("moeackf", 3): "20260813_075415", ("moeackf", 4): "20260814_185457",
    ("snsgaii", 1): "20260813_075729", ("snsgaii", 2): "20260813_115957",
    ("snsgaii", 3): "20260813_120252", ("snsgaii", 4): "20260813_120520",
}
BOOTSTRAP = {
    ("moeackf", 1): "20260813_172715", ("moeackf", 2): "20260813_172947",
    ("moeackf", 3): "20260813_173149", ("moeackf", 4): "20260814_185525",
    ("snsgaii", 1): "20260813_173500", ("snsgaii", 2): "20260814_104729",
    ("snsgaii", 3): "20260814_104946", ("snsgaii", 4): "20260814_105157",
}
RUN = re.compile(r".*_run\d+\.csv$")


def merged_from_tmp(tmp: Path, dst: Path, algo: str = None, ds: int = None):
    """Reconstruye results.csv, convergence.csv, fronts/ y convergence_runs/ desde tmp_runs/
    (opcionalmente solo la combinación `algo`/`ds`, que se reconoce por el nombre del archivo)."""
    key = (lambda f: f.name.upper().startswith(f"{algo.upper()}_DS{ds}_")) if algo else (lambda f: True)
    run_idx = lambda f: int(re.search(r"run(\d+)", f.name).group(1))
    runs = sorted((f for f in tmp.glob("*.csv") if RUN.match(f.name) and key(f)), key=run_idx)
    pd.concat([pd.read_csv(f) for f in runs]).to_csv(dst / "results.csv", index=False)
    convs = sorted((f for f in tmp.glob("*_conv.csv") if key(f)), key=run_idx)
    pd.concat([pd.read_csv(f) for f in convs]).to_csv(dst / "convergence.csv", index=False)
    (dst / "fronts").mkdir(exist_ok=True); (dst / "convergence_runs").mkdir(exist_ok=True)
    for f in tmp.glob("*_front.csv"):
        if key(f): shutil.copy2(f, dst / "fronts" / f.name)
    for f in tmp.glob("*_meta.json"):
        if key(f): shutil.copy2(f, dst / "fronts" / f.name)
    for f in convs: shutil.copy2(f, dst / "convergence_runs" / f.name)


def build(src: Path, out: Path, table: dict, suffix: str):
    for (algo, ds), folder in table.items():
        s, d = src / folder, out / f"ds{ds}_{algo}{suffix}"
        if d.exists(): shutil.rmtree(d)
        d.mkdir(parents=True)
        if (s / "results.csv").exists():
            for name in ("results.csv", "convergence.csv"): shutil.copy2(s / name, d / name)
            shutil.copytree(s / "fronts", d / "fronts"); shutil.copytree(s / "convergence_runs", d / "convergence_runs")
        else:
            merged_from_tmp(s / "tmp_runs", d)
        df = pd.read_csv(d / "results.csv")
        assert set(df.algo.str.lower()) == {algo} and set(df.dataset) == {ds}, (folder, algo, ds)
        assert len(df) == 31 and df.seed.nunique() == 31, (folder, len(df))
        print(f"  {d.relative_to(out.parent)}: 31 corridas, HV mediana {df.hv.median():.4f}  <- {folder}")


def agregar(folders, out: Path, tipo: str, min_runs: int, destino: str = None, datasets=None):
    """Copia al formato estándar las combinaciones algoritmo-dataset de cada carpeta de run_experiments.sh."""
    base = out / (destino or ("extras/agosto_bootstrap" if tipo == "bootstrap" else "principal"))
    suffix = "_bs" if tipo == "bootstrap" else ""
    for folder in map(Path, folders):
        if (folder / "results.csv").exists():
            df = pd.read_csv(folder / "results.csv")
            tmp = None
        else:
            tmp = folder / "tmp_runs"
            runs = [f for f in tmp.glob("*.csv") if RUN.match(f.name)]
            if not runs:
                print(f"  {folder}: sin results.csv ni corridas en tmp_runs, se omite"); continue
            df = pd.concat([pd.read_csv(f) for f in runs])
        for (algo, ds), g in df.groupby([df.algo.str.lower(), df.dataset]):
            if datasets and int(ds) not in datasets:
                continue
            n = g.seed.nunique()
            if n < min_runs:
                print(f"  ADVERTENCIA {algo} ds{ds} en {folder.name}: {n} corridas (< {min_runs}); no se incorpora"); continue
            d = base / f"ds{ds}_{algo}{suffix}"
            if d.exists(): shutil.rmtree(d)
            d.mkdir(parents=True)
            if tmp is None:
                for name in ("results.csv", "convergence.csv"): shutil.copy2(folder / name, d / name)
                # solo los archivos de esta combinación (la carpeta de origen puede traer varias)
                pref = f"{algo}_ds{ds}_".upper()
                for sub in ("fronts", "convergence_runs"):
                    shutil.copytree(folder / sub, d / sub, ignore=lambda _dir, names: [n for n in names if not n.upper().startswith(pref)])
                sel = pd.read_csv(d / "results.csv"); sel = sel[(sel.algo.str.lower() == algo) & (sel.dataset == ds)]
                sel.to_csv(d / "results.csv", index=False)
            else:
                merged_from_tmp(tmp, d, algo, ds)
            print(f"  {d}: {n} corridas, HV mediana {g.hv.median():.4f}, semillas {g.seed.min()}-{g.seed.max()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--src", default="results"); ap.add_argument("--out", default="results_tesis")
    ap.add_argument("--agregar", nargs="+", help="carpetas de run_experiments.sh a incorporar")
    ap.add_argument("--tipo", choices=["normal", "bootstrap"], default="normal")
    ap.add_argument("--min-corridas", type=int, default=31)
    ap.add_argument("--datasets", type=int, nargs="+", help="incorporar solo estos datasets (p. ej. separar ds8)")
    ap.add_argument("--destino", help="subcarpeta de --out donde guardar (por defecto principal, o extras/agosto_bootstrap con --tipo bootstrap); "
                                      "útil para repeticiones que no deben pisar las corridas originales")
    a = ap.parse_args(); src, out = Path(a.src), Path(a.out)
    if a.agregar:
        agregar(a.agregar, out, a.tipo, a.min_corridas, a.destino, a.datasets); raise SystemExit
    print("normal_results"); build(src, out / "normal_results", NORMAL, "")
    print("bootstrap_results"); build(src, out / "bootstrap_results", BOOTSTRAP, "_bs")
