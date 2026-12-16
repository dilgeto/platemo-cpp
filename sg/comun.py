"""Piezas compartidas del baseline de gradientes subrogados (SG): datos y HV idénticos a los de platemo-cpp."""
import csv
import math
from pathlib import Path


def cargar_dataset(ds, datapath="data"):
    """Réplica de SparseSNN::loadData: min-max por característica sobre TODAS las muestras (rango ~0 -> 0.5),
    etiquetas 0..K-1 (valores ordenados), el primer ceil(0.8 n) como entrenamiento y el resto como prueba, y una
    entrada extra de sesgo = 1.0 al final de cada vector. Devuelve (Xtr, ytr, Xte, yte, n_clases) como listas."""
    filas = [[float(v) for v in r] for r in csv.reader(open(Path(datapath) / f"Dataset_NN_{ds}.csv")) if r]
    n, nf = len(filas), len(filas[0]) - 1
    mn = [min(f[j] for f in filas) for j in range(nf)]
    mx = [max(f[j] for f in filas) for j in range(nf)]
    X = [[0.5 if mx[j] - mn[j] < 1e-10 else (f[j] - mn[j]) / (mx[j] - mn[j]) for j in range(nf)] + [1.0] for f in filas]
    cats = sorted({f[nf] for f in filas})
    y = [cats.index(f[nf]) for f in filas]
    k = math.ceil(n * 0.8)
    return X[:k], y[:k], X[k:], y[k:], len(cats)


def hv_2d(puntos):
    """HV exacto de C++ (HV.hpp) para M=2 con objetivos (complejidad, error) en [0,1].
    HV.hpp normaliza con fmin=min(objetivos, 0)=0 y fmax=1 (optimum = unos), escala 1.1, y punto de referencia 1:
    equivale al área dominada con referencia 1.1 dividida por 1.21. Los puntos con algún objetivo > 1.1 se descartan."""
    pts = sorted({(a / 1.1, b / 1.1) for a, b in puntos if a / 1.1 <= 1.0 and b / 1.1 <= 1.0})
    area, mejor = 0.0, 1.0
    # barrido por f1 creciente: cada punto aporta el rectángulo hasta el siguiente f1 con el menor f2 visto
    for i, (f1, f2) in enumerate(pts):
        mejor = min(mejor, f2)
        sig = pts[i + 1][0] if i + 1 < len(pts) else 1.0
        area += (sig - f1) * (1.0 - mejor)
    return area
