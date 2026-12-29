#!/usr/bin/env python3
"""Piloto de SparseLIF sobre soluciones esparcidas al azar (no ejecuta ningún algoritmo): ¿disparan las redes?,
¿cuánto cambia una época de gradiente?, ¿cuánto densifica?, ¿cuánto cuesta una evaluación?

Uso: python3 lif/piloto.py [--ds 1 7] [--hidden 40] [--threads 2]"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lif_worker as w
import torch
from datos import cargar

DENSIDADES = (0.05, 0.2, 0.5, 1.0)
POR_DENSIDAD = 25
CONFIGS = [  # nombre, argumentos de RedLIF
    ("base: current T25 s5", {}),
    ("T=10", {"T": 10}),
    ("T=50", {"T": 50}),
    ("pendiente 25", {"pendiente": 25.0}),
    ("pendiente 2", {"pendiente": 2.0}),
    ("umbral 0.5", {"umbral": 0.5}),
    ("poisson", {"codificador": "poisson"}),
    ("ttfs", {"codificador": "ttfs"}),
    ("float32", {"dtype": torch.float32}),
]


def poblacion(D):
    g = torch.Generator().manual_seed(0)
    partes = [(torch.rand(POR_DENSIDAD, D, generator=g, dtype=torch.float64) * 2 - 1)
              * (torch.rand(POR_DENSIDAD, D, generator=g) < d) for d in DENSIDADES]
    return torch.cat(partes)


def error_y_mudas(red, dec):
    Z, _ = red.adelante(*red.pesos(dec.to(red.dtype)))
    sin = (Z.sum(-1) == 0).double().mean(1)  # fracción de muestras sin ningún spike de salida, por red
    err = (red.predecir(Z) != red.etiqueta).double().mean(1)
    return err, sin


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", type=int, nargs="+", default=[1, 7])
    ap.add_argument("--hidden", type=int, default=40)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    for ds in a.ds:
        X, Y, lo, hi = cargar(ds)
        may = Y.mean(0)
        trivial = min(may.item(), 1 - may.item()) if Y.shape[1] == 1 else 1 - may.max().item()
        print(f"\n=== ds{ds}: {len(X)} muestras, {a.hidden} ocultas; error de la clase mayoritaria {trivial:.3f}; "
              f"{len(DENSIDADES)}x{POR_DENSIDAD} soluciones al azar ===")
        print(f"{'configuración':22} {'mudas%':>6} {'sin spk%':>8} | {'error medio: 0 ép.':>18} {'1':>6} {'10':>6} "
              f"| {'mejor 0':>7} {'1':>6} {'10':>6} | {'dens. 0.05 ->':>13} {'0.2 ->':>6} | {'ms/eval':>7}")
        for nombre, cfg in CONFIGS:
            red = w.RedLIF(X, Y, a.hidden, lo=lo, hi=hi, **cfg)
            dec = poblacion(red.D)
            with torch.no_grad():
                e0, sin = error_y_mudas(red, dec)
            t0 = time.perf_counter()
            d1 = red.caldec(dec)
            o1 = red.calobj(d1)
            ms = 1000 * (time.perf_counter() - t0) / len(dec)
            d10 = d1
            for _ in range(9):
                d10 = red.caldec(d10)
            o10 = red.calobj(d10)
            comp = o1[:, 0].reshape(len(DENSIDADES), -1).mean(1)
            print(f"{nombre:22} {100 * (sin == 1).double().mean().item():6.0f} {100 * sin.mean().item():8.0f} | "
                  f"{e0.mean().item():18.3f} {o1[:, 1].mean().item():6.3f} {o10[:, 1].mean().item():6.3f} | "
                  f"{e0.min().item():7.3f} {o1[:, 1].min().item():6.3f} {o10[:, 1].min().item():6.3f} | "
                  f"{comp[0].item():13.3f} {comp[1].item():6.3f} | {ms:7.1f}", flush=True)

        # referencia: la ANN (tanh/sigmoide, misma época que SparseNN) sobre las mismas soluciones
        red = w.RedLIF(X, Y, a.hidden, lo=lo, hi=hi)
        dec = poblacion(red.D)
        errores, comps = [], None
        for ep in range(11):
            W1, W2 = red.pesos(dec)
            V1, V2 = W1.clone().requires_grad_(True), W2.clone().requires_grad_(True)
            oculta = torch.tanh(red.Xb @ V1)
            Z = torch.sigmoid(oculta @ V2[:, 1:, :] + V2[:, :1, :])
            errores.append((red.predecir(Z) != red.etiqueta).double().mean(1))
            if ep == 1:
                comps = (dec != 0).double().mean(1).reshape(len(DENSIDADES), -1).mean(1)
            (0.5 * ((Z - red.objetivo) ** 2).sum() / red.n).backward()
            m = len(dec)
            dec = torch.cat([(W1 - V1.grad).transpose(1, 2).reshape(m, -1),
                             (W2 - V2.grad).transpose(1, 2).reshape(m, -1)], 1)
        e0, e1, e10 = errores[0], errores[1], errores[10]
        print(f"{'(ANN de referencia)':22} {'-':>6} {'-':>8} | {e0.mean().item():18.3f} {e1.mean().item():6.3f} "
              f"{e10.mean().item():6.3f} | {e0.min().item():7.3f} {e1.min().item():6.3f} {e10.min().item():6.3f} | "
              f"{comps[0].item():13.3f} {comps[1].item():6.3f} |")


if __name__ == "__main__":
    main()
