#!/usr/bin/env python3
"""Fase 0 (1/2): comprueba que el HV calculado en Python a partir de los objetivos de los frentes guardados
coincide con el `hv` de results.csv (el de C++). Solo usa la biblioteca estándar.

Uso: python sg/validar_hv.py [--dir results_tesis/principal] [--tol 1e-6]
Sale con código 1 si alguna corrida difiere más que la tolerancia."""
import argparse
import csv
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from comun import hv_2d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=Path("results_tesis/principal"))
    ap.add_argument("--tol", type=float, default=1e-6)
    a = ap.parse_args()
    peor, n_total, n_mal = 0.0, 0, 0
    print(f"{'combinación':22} {'corridas':>8} {'máx |dif|':>11}")
    for d in sorted(a.dir.glob("ds*_*")):
        hv_c = {int(r["seed"]): float(r["hv"]) for r in csv.DictReader(open(d / "results.csv"))}
        maxd, n = 0.0, 0
        for f in sorted((d / "fronts").glob("*_front.csv")):
            run = int(re.search(r"_run(\d+)_front", f.name).group(1))
            # el run k de run_experiments.sh usa la semilla BASE_SEED + k (50 por defecto)
            filas = list(csv.DictReader(open(f)))
            hv_py = hv_2d([(float(r["f1_complexity"]), float(r["f2_train_error"])) for r in filas])
            seed = min(hv_c) + run
            maxd = max(maxd, abs(hv_py - hv_c[seed])); n += 1
        n_total += n; peor = max(peor, maxd)
        n_mal += maxd > a.tol
        print(f"{d.name:22} {n:>8} {maxd:>11.2e}" + ("   <-- DIFIERE" if maxd > a.tol else ""))
    print(f"\n{n_total} corridas comparadas; diferencia máxima {peor:.2e}; combinaciones fuera de tolerancia: {n_mal}")
    sys.exit(1 if n_mal else 0)


if __name__ == "__main__":
    main()
