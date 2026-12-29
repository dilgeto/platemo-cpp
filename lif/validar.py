#!/usr/bin/env python3
"""Valida el código alrededor de snnTorch en SparseLIF (la neurona y el autograd son de la librería).

1. Orden de los pesos, paso adelante y época de gradiente contra una referencia de una sola red escrita
   aparte, con los mismos índices que SparseNN::decodeWeights.
2. Evaluar en bloque (y partido en trozos) da lo mismo que evaluar una solución a la vez.
3. Misma semilla -> mismo resultado.
4. De punta a punta: el frente que guarda C++ tiene los objetivos que da la referencia, y no cambia con las
   hebras de torch.

Uso (desde la raíz, con build/platemo_cpp compilado): python3 lif/validar.py"""
import csv
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lif_worker as w
import torch
import snntorch as snn
from snntorch import surrogate
from datos import cargar

RAIZ = Path(__file__).resolve().parent.parent
fallos = 0


def comprobar(nombre, ok, detalle=""):
    global fallos
    fallos += not ok
    print(f"{'OK  ' if ok else 'MAL '} {nombre} {detalle}")


def referencia(red, fila, entradas):
    """Una red, neurona por neurona en el orden de decodeWeights. entradas: (T, n, F+1) con el bias primero."""
    F, H, O = red.F, red.H, red.O
    W1 = torch.zeros(F + 1, H, dtype=torch.float64)
    W2 = torch.zeros(H + 1, O, dtype=torch.float64)
    i = 0
    for j in range(H):
        for k in range(F + 1):
            W1[k, j] = fila[i]; i += 1
    for j in range(O):
        for k in range(H + 1):
            W2[k, j] = fila[i]; i += 1
    W1.requires_grad_(True); W2.requires_grad_(True)
    lif = snn.Leaky(beta=0.9, threshold=1.0, spike_grad=surrogate.fast_sigmoid(slope=5)).double()
    m1 = torch.zeros(red.n, H, dtype=torch.float64); m2 = torch.zeros(red.n, O, dtype=torch.float64)
    cuenta = 0
    for t in range(red.T):
        s1, m1 = lif(entradas[t] @ W1, m1)
        s2, m2 = lif(torch.cat([torch.ones(red.n, 1, dtype=torch.float64), s1.double()], 1) @ W2, m2)
        cuenta = cuenta + s2.double()
    Z = cuenta / red.T
    (0.5 * ((Z - red.objetivo) ** 2).sum() / red.n).backward()
    g1, g2 = W1.grad, W2.grad
    nueva = torch.cat([(W1 - g1).t().reshape(-1), (W2 - g2).t().reshape(-1)]).detach()
    pred = (Z[:, 0] >= 0.5).long() if O == 1 else Z.argmax(1)
    return Z.detach(), nueva, (pred != red.etiqueta).double().mean().item(), (fila != 0).double().mean().item()


def entradas_de(red):
    return red.entradas if red.entradas is not None else red.Xb.expand(red.T, -1, -1)


def main():
    torch.set_num_threads(2)
    torch.manual_seed(1)
    for ds in (1, 7):
        X, Y, lo, hi = cargar(ds)
        for cod in w.ENCODERS:
            red = w.RedLIF(X, Y, 12, codificador=cod, semilla=3, lo=lo, hi=hi)
            dec = (torch.rand(6, red.D, dtype=torch.float64) * 2 - 1) * (torch.rand(6, red.D) < 0.5)
            refs = [referencia(red, dec[i], entradas_de(red)) for i in range(6)]
            Z, _ = red.adelante(*red.pesos(dec))
            dif_z = max((Z[i] - refs[i][0]).abs().max().item() for i in range(6))
            nuevas, obj = red.caldec(dec), red.calobj(dec)
            dif_w = max((nuevas[i] - refs[i][1]).abs().max().item() for i in range(6))
            dif_o = max(max(abs(obj[i, 0].item() - refs[i][3]), abs(obj[i, 1].item() - refs[i][2])) for i in range(6))
            comprobar(f"ds{ds} {cod:8} referencia: adelante, gradiente, objetivos",
                      dif_z < 1e-12 and dif_w < 1e-9 and dif_o < 1e-12,
                      f"(máx dif {dif_z:.1e}, {dif_w:.1e}, {dif_o:.1e}; cambio por la época "
                      f"{(nuevas - dec).abs().max().item():.1e})")
            uno_w = torch.cat([red.caldec(dec[i:i + 1]) for i in range(6)])
            uno_o = torch.cat([red.calobj(dec[i:i + 1]) for i in range(6)])
            w.MAX_ELEMENTOS, previo = 1, w.MAX_ELEMENTOS  # un bloque por solución dentro de la misma llamada
            trozos_w = red.caldec(dec)
            w.MAX_ELEMENTOS = previo
            comprobar(f"ds{ds} {cod:8} bloque = una a una = en trozos",
                      (uno_w - nuevas).abs().max().item() < 1e-12 and torch.equal(uno_o, obj)
                      and (trozos_w - nuevas).abs().max().item() < 1e-12)
            otra = w.RedLIF(X, Y, 12, codificador=cod, semilla=3, lo=lo, hi=hi)
            comprobar(f"ds{ds} {cod:8} misma semilla, mismo resultado", torch.equal(otra.caldec(dec), nuevas))

    # De punta a punta por C++. SLMEA guarda los pesos ya pasados por CalDec, con sus objetivos.
    with tempfile.TemporaryDirectory() as tmp:
        for ds in (1, 7):
            X, Y, lo, hi = cargar(ds)
            textos = []
            for hebras in (1, 2):
                f = Path(tmp) / f"ds{ds}_{hebras}_front.csv"
                subprocess.run([RAIZ / "build/platemo_cpp", "--problem", "SparseLIF", "--algo", "SLMEA", "--dataset",
                                str(ds), "--nhidden", "12", "--maxfe", "400", "--seed", "5", "--datapath",
                                RAIZ / "data", "--out", f], check=True, capture_output=True,
                               env=dict(os.environ, LIF_THREADS=str(hebras)))
                textos.append(f.read_text())
            comprobar(f"ds{ds} frente de C++ igual con 1 y 2 hebras de torch", textos[0] == textos[1])
            filas = list(csv.reader(textos[0].splitlines()))[1:]
            red = w.RedLIF(X, Y, 12, lo=lo, hi=hi)
            dif = 0.0
            for fila in filas:
                pesos = torch.tensor([float(v) for v in fila[2:]], dtype=torch.float64)
                _, _, err, comp = referencia(red, pesos, entradas_de(red))
                dif = max(dif, abs(comp - float(fila[0])), abs(err - float(fila[1])))
            # los pesos del CSV tienen 10 cifras; los objetivos, también
            comprobar(f"ds{ds} objetivos del frente de C++ = referencia", dif < 1e-9,
                      f"({len(filas)} soluciones, máx dif {dif:.1e})")
    print("\nTODO OK" if not fallos else f"\n{fallos} comprobaciones fallidas")
    sys.exit(1 if fallos else 0)


if __name__ == "__main__":
    main()
