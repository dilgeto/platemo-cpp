"""Datos como SparseNN::loadData (para validar.py y piloto.py; en las corridas los envía C++)."""
import csv
import math
from pathlib import Path

import torch


def cargar(ds, datapath=Path(__file__).resolve().parent.parent / "data"):
    """(Xtrain z-score, objetivo train, min, max de cada característica sobre todos los datos)."""
    D = torch.tensor([[float(v) for v in r] for r in csv.reader(open(Path(datapath) / f"Dataset_NN_{ds}.csv")) if r],
                     dtype=torch.float64)
    X, y = D[:, :-1], D[:, -1]
    std = X.std(0, unbiased=False)
    X = (X - X.mean(0)) / torch.where(std < 1e-10, torch.ones_like(std), std)
    clases = sorted(set(y.tolist()))
    Y = (y == clases[0]).double()[:, None] if len(clases) <= 2 else torch.stack([(y == c).double() for c in clases], 1)
    k = math.ceil(len(D) * 0.8)
    return X[:k], Y[:k], X.min(0).values, X.max(0).values
