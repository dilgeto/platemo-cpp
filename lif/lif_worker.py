#!/usr/bin/env python3
"""Red LIF (snnTorch) de SparseLIF: la versión con neuronas LIF del Sparse_NN de PlatEMO.

Misma estructura que Sparse_NN: (bias + nCaract) -> H -> nSalidas con bias en ambas capas, pesos en [-1, 1];
CalDec = 1 época de gradiente sobre todo el entrenamiento (paso 1, gradiente de 0.5*sum((Z-T)^2)/n);
CalObj = fracción de pesos no nulos y error de entrenamiento. Cambia la neurona: LIF (snn.Leaky) con gradiente
subrogado fast_sigmoid, T pasos de tiempo, y Z = spikes de salida / T.

Lo lanza include/problems/SparseLIF.hpp y le habla por stdin/stdout (binario, orden nativo, float64):
  inicio:  struct int64[7] = n, nCaract, H, nSalidas, T, codificador, float32?
           double[3] = beta, umbral, pendiente; int64 semilla
           double: X (n x nCaract, por filas), objetivo (n x nSalidas), min[nCaract], max[nCaract]
  pedido:  char 'D' (CalDec) u 'O' (CalObj), int64 filas, double[filas * D]
  respuesta: 'D' -> double[filas * D];  'O' -> double[filas * 2]
El orden de los pesos es el de SparseNN::encodeWeights: W1 por columnas ((F+1) x H) y luego W2 ((H+1) x O);
la fila 0 de cada matriz es el bias.
"""
import ctypes
import os
import struct
import sys
import warnings

warnings.filterwarnings("ignore")

import torch
import snntorch as snn
from snntorch import spikegen, surrogate

ENCODERS = ("current", "poisson", "ttfs")
# Máximo de elementos (soluciones x muestras x ocultas x pasos) por bloque: acota la memoria del autograd.
MAX_ELEMENTOS = int(float(os.environ.get("LIF_MAX_ELEMS", "2e7")))


class RedLIF:
    def __init__(self, X, objetivo, H, T=25, beta=0.9, umbral=1.0, pendiente=5.0, codificador="current",
                 semilla=0, dtype=torch.float64, lo=None, hi=None):
        """X: (n, F) ya normalizado con z-score; objetivo: (n, O). lo/hi: rango por característica sobre todos
        los datos, para reescalar a [0,1] en los codificadores de spikes."""
        self.dtype = dtype
        self.n, self.F = X.shape
        self.O = objetivo.shape[1]
        self.H, self.T = H, T
        self.D = (self.F + 1) * H + (H + 1) * self.O
        self.objetivo = objetivo.to(dtype)
        self.etiqueta = objetivo[:, 0].long() if self.O == 1 else objetivo.argmax(1)
        self.lif = snn.Leaky(beta=beta, threshold=umbral, spike_grad=surrogate.fast_sigmoid(slope=pendiente)).to(dtype)
        uno = torch.ones(self.n, 1, dtype=dtype)
        if codificador == "current":  # el valor entra como corriente constante: una sola matriz para todos los pasos
            self.entradas = None
            self.Xb = torch.cat([uno, X.to(dtype)], 1)
        else:  # spikes generados una vez por corrida: todas las soluciones ven la misma entrada
            lo = X.min(0).values if lo is None else lo
            hi = X.max(0).values if hi is None else hi
            rango = hi - lo
            x01 = torch.where(rango > 1e-10, (X - lo) / rango.clamp_min(1e-10), torch.full_like(X, 0.5))
            x01 = x01.clamp(0, 1).float()
            if codificador == "poisson":
                torch.manual_seed(semilla)
                s = spikegen.rate(x01, num_steps=T)
            elif codificador == "ttfs":
                s = spikegen.latency(x01, num_steps=T, normalize=True, linear=True, clip=False)
            else:
                raise ValueError(f"codificador desconocido: {codificador}")
            self.entradas = torch.cat([uno.expand(T, -1, -1), s.to(dtype)], 2)  # el bias dispara en cada paso

    def pesos(self, dec):
        """(m, D) -> W1 (m, F+1, H) y W2 (m, H+1, O) en el orden de SparseNN::encodeWeights."""
        m, corte = dec.shape[0], (self.F + 1) * self.H
        W1 = dec[:, :corte].reshape(m, self.H, self.F + 1).transpose(1, 2)
        W2 = dec[:, corte:].reshape(m, self.O, self.H + 1).transpose(1, 2)
        return W1, W2

    def adelante(self, W1, W2):
        """Devuelve Z = spikes de salida / T, (m, n, O), y los spikes ocultos totales (m, n, H)."""
        m = W1.shape[0]
        mem1 = torch.zeros(m, self.n, self.H, dtype=self.dtype)
        mem2 = torch.zeros(m, self.n, self.O, dtype=self.dtype)
        cuenta = torch.zeros_like(mem2)
        ocultos = torch.zeros_like(mem1)
        corriente = self.Xb @ W1 if self.entradas is None else None
        pesos2, bias2 = W2[:, 1:, :], W2[:, :1, :]
        for t in range(self.T):
            i1 = corriente if corriente is not None else self.entradas[t] @ W1
            s1, mem1 = self.lif(i1, mem1)
            s1 = s1.to(self.dtype)
            s2, mem2 = self.lif(s1 @ pesos2 + bias2, mem2)
            cuenta = cuenta + s2.to(self.dtype)
            ocultos = ocultos + s1.detach()
        return cuenta / self.T, ocultos

    def _bloques(self, dec):
        por_bloque = max(1, MAX_ELEMENTOS // (self.n * max(self.H, self.O) * self.T))
        return dec.split(por_bloque)

    def caldec(self, dec):
        """Una época de gradiente por solución (independientes entre sí: la pérdida es la suma)."""
        salida = []
        for bloque in self._bloques(dec.to(self.dtype)):
            w = bloque.clone().requires_grad_(True)
            Z, _ = self.adelante(*self.pesos(w))
            (0.5 * ((Z - self.objetivo) ** 2).sum() / self.n).backward()
            salida.append((w - w.grad).detach())
        return torch.cat(salida).double()

    def predecir(self, Z):
        if self.O == 1:
            return (Z[..., 0] >= 0.5).long()
        return Z.argmax(-1)  # empate: la primera clase, como max() en el original

    def calobj(self, dec):
        salida = []
        with torch.no_grad():
            for bloque in self._bloques(dec):
                Z, _ = self.adelante(*self.pesos(bloque.to(self.dtype)))
                error = (self.predecir(Z) != self.etiqueta).double().mean(1)
                complejidad = (bloque != 0).double().mean(1)
                salida.append(torch.stack([complejidad, error], 1))
        return torch.cat(salida)


def leer(f, n):
    datos = bytearray()
    while len(datos) < n:
        trozo = f.read(n - len(datos))
        if not trozo:
            raise EOFError
        datos += trozo
    return datos


def leer_matriz(f, filas, columnas):
    return torch.frombuffer(leer(f, 8 * filas * columnas), dtype=torch.float64).reshape(filas, columnas)


def main():
    entrada, salida = sys.stdin.buffer, sys.stdout.buffer
    sys.stdout = sys.stderr  # cualquier print de una librería no debe ensuciar el canal binario
    torch.set_num_threads(int(os.environ.get("LIF_THREADS", "1")))
    n, F, H, O, T, cod, simple = struct.unpack("7q", leer(entrada, 56))
    beta, umbral, pendiente = struct.unpack("3d", leer(entrada, 24))
    semilla, = struct.unpack("q", leer(entrada, 8))
    X = leer_matriz(entrada, n, F)
    objetivo = leer_matriz(entrada, n, O)
    lo, hi = leer_matriz(entrada, 1, F)[0], leer_matriz(entrada, 1, F)[0]
    red = RedLIF(X, objetivo, H, T, beta, umbral, pendiente, ENCODERS[cod], semilla,
                 torch.float32 if simple else torch.float64, lo, hi)
    salida.write(struct.pack("q", red.D))
    salida.flush()
    while True:
        try:
            op = bytes(leer(entrada, 1))
        except EOFError:
            return
        filas, = struct.unpack("q", leer(entrada, 8))
        dec = leer_matriz(entrada, filas, red.D)
        res = (red.caldec(dec) if op == b"D" else red.calobj(dec)).contiguous()
        salida.write(ctypes.string_at(res.data_ptr(), 8 * res.numel()))
        salida.flush()


if __name__ == "__main__":
    main()
