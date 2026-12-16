#!/usr/bin/env python3
"""Fase 0 (2/2): mide cuánto tarda una época de entrenamiento con gradientes subrogados (snnTorch, LIF) y una
pasada hacia adelante, para dimensionar el experimento y el presupuesto de "cómputo igualado".

Red: (nCaract + 1 sesgo) -> H LIF -> nSalidas LIF, sin sesgos propios (como SparseSNN; el sesgo es una entrada
constante en 1.0). T pasos de tiempo (por defecto 150 = EVAL_DUR/dt de run_experiments.sh). Entrada: codificación de tasa
simple de snnTorch (solo para medir; el codificador de Poisson con periodo refractario se porta en la Fase 1).
Época = una pasada hacia adelante + hacia atrás sobre TODO el conjunto de entrenamiento (lote completo).

Uso: python sg/medir_tiempo.py [--ds 1 2] [--hidden 20 40 80] [--steps 150] [--epochs 10] [--device cpu|cuda]
                               [--threads N]
En el portátil usa pocas hebras (--threads 2); lo pesado va al clúster."""
import argparse
import statistics as st
import sys
import time
from pathlib import Path

import torch
import snntorch as snn
from snntorch import functional as SF
from snntorch import spikegen, surrogate

sys.path.insert(0, str(Path(__file__).resolve().parent))
from comun import cargar_dataset

MAXFE = {1: 20000, 2: 20000, 3: 40000, 4: 40000, 7: 10000, 8: 30000}  # los finales de run_experiments.sh


class Red(torch.nn.Module):
    def __init__(self, n_in, n_h, n_out, beta=0.9, umbral=1.0):
        super().__init__()
        self.f1 = torch.nn.Linear(n_in, n_h, bias=False)
        self.f2 = torch.nn.Linear(n_h, n_out, bias=False)
        g = surrogate.fast_sigmoid(slope=25)
        self.l1 = snn.Leaky(beta=beta, threshold=umbral, spike_grad=g)
        self.l2 = snn.Leaky(beta=beta, threshold=umbral, spike_grad=g)

    def forward(self, x):  # x: [T, B, n_in]
        m1, m2 = self.l1.init_leaky(), self.l2.init_leaky()
        salida = []
        for t in range(x.shape[0]):
            s1, m1 = self.l1(self.f1(x[t]), m1)
            s2, m2 = self.l2(self.f2(s1), m2)
            salida.append(s2)
        return torch.stack(salida)  # [T, B, n_out]


def sincronizar(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()


def medir(ds, h, args, dev):
    Xtr, ytr, _, _, k = cargar_dataset(ds, args.datapath)
    X = torch.tensor(Xtr, dtype=torch.float32, device=dev)
    y = torch.tensor(ytr, dtype=torch.long, device=dev)
    entrada = spikegen.rate(X, num_steps=args.steps)  # [T, B, n_in]
    red = Red(X.shape[1], h, k).to(dev)
    opt = torch.optim.Adam(red.parameters(), lr=1e-3)
    perdida = SF.ce_rate_loss()
    t_ep, t_fw = [], []
    for e in range(args.epochs + 1):  # la primera es de calentamiento
        sincronizar(dev); t0 = time.perf_counter()
        opt.zero_grad(); p = perdida(red(entrada), y); p.backward(); opt.step()
        sincronizar(dev); t1 = time.perf_counter()
        with torch.no_grad():
            red(entrada)
        sincronizar(dev); t2 = time.perf_counter()
        if e > 0:
            t_ep.append(t1 - t0); t_fw.append(t2 - t1)
    return len(Xtr), X.shape[1], k, st.median(t_ep), st.median(t_fw), float(p)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ds", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--hidden", type=int, nargs="+", default=[20, 40, 80])
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--datapath", default="data")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(a.threads); torch.manual_seed(0)
    dev = torch.device(a.device)
    print(f"torch {torch.__version__}, snntorch {snn.__version__ if hasattr(snn, '__version__') else '?'}, "
          f"dispositivo {dev}, hebras {torch.get_num_threads()}, T={a.steps}, {a.epochs} épocas medidas (mediana)\n")
    print(f"{'ds':>3} {'H':>3} {'n_train':>7} {'ent.':>5} {'sal.':>4} {'época (s)':>10} {'adelante (s)':>13} "
          f"{'época/adelante':>15} {'épocas = maxFE':>15}")
    for ds in a.ds:
        for h in a.hidden:
            n, ni, k, te, tf, _ = medir(ds, h, a, dev)
            ratio = te / tf
            # cómputo igualado: maxFE pasadas hacia adelante equivalen a maxFE/ratio épocas completas de SG
            ep = MAXFE[ds] / ratio if ds in MAXFE else float("nan")
            print(f"{ds:>3} {h:>3} {n:>7} {ni:>5} {k:>4} {te:>10.4f} {tf:>13.4f} {ratio:>15.2f} {ep:>15.0f}")


if __name__ == "__main__":
    main()
