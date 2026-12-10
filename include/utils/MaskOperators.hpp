#pragma once
#include "../core/Solution.hpp"
#include "Random.hpp"

// Cruce de un punto + mutación por inversión de bits sobre máscaras (TS-SparseEA y SLMEA).
// Parent: 2N x D (primeras N filas = padre 1, siguientes N = padre 2). Retorna N x D.
// proC = 1 y probabilidad de inversión por bit = 1/D, como en los originales.
inline MatrixB onePointFlip(const MatrixB& Parent) {
    const int N = Parent.rows() / 2, D = Parent.cols();
    MatrixB Off(N, D);
    for (int i = 0; i < N; i++) {
        const int cut = rng::randint(1, D);  // columnas (base 0) >= cut vienen del padre 2
        for (int j = 0; j < D; j++) {
            bool b = (j >= cut) ? Parent(N + i, j) : Parent(i, j);
            if (rng::uniform() < 1.0 / D) b = !b;
            Off(i, j) = b;
        }
    }
    return Off;
}
