#pragma once
#include "../core/Solution.hpp"
#include "Random.hpp"
#include <cmath>
#include <algorithm>

// Parte real de OperatorGAhalf de PlatEMO: SBX (solo el primer hijo) + mutación polinomial.
// Parent: 2N x D (primeras N filas = padre 1, siguientes N = padre 2). Retorna N x D.
// proC = 1 como en PlatEMO. La probabilidad de mutación por gen es proM/D, con D = columnas.
// MOEA-CKF tiene su propia copia de estos operadores; no se modificó.
inline Matrix gaHalfReal(const Matrix& Parent, const Vector& lower, const Vector& upper,
                         double disC = 20.0, double disM = 20.0, double proM = 1.0) {
    const int N = Parent.rows() / 2, D = Parent.cols();
    Matrix Off(N, D);
    for (int j = 0; j < D; j++) {
        const double lo = lower(j), hi = upper(j), range = hi - lo;
        for (int i = 0; i < N; i++) {
            const double p1 = Parent(i, j), p2 = Parent(N + i, j);
            const double mu = rng::uniform();
            double beta = (mu <= 0.5) ? std::pow(2.0 * mu, 1.0 / (disC + 1.0))
                                      : std::pow(2.0 - 2.0 * mu, -1.0 / (disC + 1.0));
            if (rng::randint(0, 1)) beta = -beta;
            if (rng::uniform() < 0.5) beta = 1.0;

            double x = (p1 + p2) / 2.0 + beta * (p1 - p2) / 2.0;
            x = std::min(std::max(x, lo), hi);

            if (range > 0 && rng::uniform() < proM / D) {
                const double u = rng::uniform();
                if (u <= 0.5) {
                    x += range * (std::pow(2.0 * u + (1.0 - 2.0 * u) *
                                  std::pow(1.0 - (x - lo) / range, disM + 1.0),
                                  1.0 / (disM + 1.0)) - 1.0);
                } else {
                    x += range * (1.0 - std::pow(2.0 * (1.0 - u) + 2.0 * (u - 0.5) *
                                  std::pow(1.0 - (hi - x) / range, disM + 1.0),
                                  1.0 / (disM + 1.0)));
                }
                x = std::min(std::max(x, lo), hi);
            }
            Off(i, j) = x;
        }
    }
    return Off;
}
