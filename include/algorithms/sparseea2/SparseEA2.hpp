#pragma once
#include "../../core/Problem.hpp"
#include "../../core/AlgoConfig.hpp"
#include "../../utils/SparseEnvSelection.hpp"
#include <algorithm>
#include <climits>
#include <cmath>
#include <iostream>
#include <numeric>
#include <set>
#include <vector>

// SparseEA2: SparseEA mejorado.
// Referencia: Y. Zhang, Y. Tian, and X. Zhang. Improved SparseEA for sparse large-scale
// multi-objective optimization problems. Complex & Intelligent Systems, 2023, 9: 1127-1142.
// Port fiel de PlatEMO (Algorithms/Multi-objective optimization/SparseEA2):
//   SparseEA2.m, Operator.m, GLP_OperatorGAhalf.m, EnvironmentalSelection.m.
//   - Inicialización: la aptitud de cada variable es la suma de los números de frente de
//     sondas de una sola variable (5 repeticiones en problemas reales); la máscara inicial
//     toma ceil(rand*D) variables por torneo binario sobre esa aptitud.
//   - Operador de máscara: el cruce quita (o agrega) una variable en que difieren los padres,
//     elegida por torneo sobre la aptitud; la mutación hace lo mismo dentro de un grupo.
//   - Operador real (GLP_OperatorGAhalf): SBX de un hijo y mutación polinomial aplicada solo a
//     las variables de un grupo elegido al azar; los grupos son 4 tramos de las variables
//     ordenadas por su valor en el hijo.
namespace sparseea2 {

constexpr int N_GROUPS = 4;  // número de grupos de variables del operador real

// Torneo binario sobre un criterio (menor = mejor): se sortean dos candidatos con reemplazo y
// gana el de menor valor; en empate, el primero sorteado. Es lo que hace TournamentSelection de
// PlatEMO (los empates comparten rango, y min() devuelve la primera posición) y la utilidad
// común de este repositorio, sin el costo de ordenar todo el vector en cada llamada.
inline int tournament(const std::vector<double>& fit, double sign, const std::vector<int>& idx) {
    const int n = (int)idx.size();
    const int a = rng::randint(0, n - 1), b = rng::randint(0, n - 1);
    return (sign * fit[idx[b]] < sign * fit[idx[a]]) ? idx[b] : idx[a];
}

// CreateGroups: ordena las variables de cada solución por valor (orden estable) y las reparte
// en G tramos consecutivos de floor(D/G) variables; el último tramo toma las que sobran.
// Retorna el grupo (0..G-1) de cada variable de cada solución.
inline std::vector<std::vector<int>> createGroups(const Matrix& X, int G) {
    const int n = X.rows(), D = X.cols();
    const int perGroup = D / G;
    std::vector<std::vector<int>> group(n, std::vector<int>(D, G - 1));
    std::vector<int> order(D);
    for (int i = 0; i < n; i++) {
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return X(i, a) < X(i, b); });
        if (perGroup > 0)
            for (int k = 0; k < D; k++) group[i][order[k]] = std::min(k / perGroup, G - 1);
    }
    return group;
}

struct RealOffspring {
    Matrix dec;
    std::vector<std::vector<int>> group;  // grupo de cada variable
    std::vector<int> chosen;              // grupo elegido por solución
};

// GLP_OperatorGAhalf: P1 y P2 son N x D. proC = 1; disC y disM vienen de acfg (20 en el original).
inline RealOffspring glpOperatorGAhalf(const Problem& prob, const Matrix& P1, const Matrix& P2,
                                       double disC, double disM) {
    const int N = P1.rows(), D = P1.cols();
    RealOffspring out;
    out.dec.resize(N, D);
    for (int i = 0; i < N; i++)
        for (int j = 0; j < D; j++) {
            const double mu = rng::uniform();
            double beta = (mu <= 0.5) ? std::pow(2.0 * mu, 1.0 / (disC + 1.0))
                                      : std::pow(2.0 - 2.0 * mu, -1.0 / (disC + 1.0));
            if (rng::randint(0, 1)) beta = -beta;
            if (rng::uniform() < 0.5) beta = 1.0;
            out.dec(i, j) = (P1(i, j) + P2(i, j)) / 2.0 + beta * (P1(i, j) - P2(i, j)) / 2.0;
        }
    // Los grupos se forman con el hijo antes de acotarlo, como en el original.
    out.group = createGroups(out.dec, N_GROUPS);
    out.chosen.resize(N);
    for (int i = 0; i < N; i++) out.chosen[i] = rng::randint(0, N_GROUPS - 1);

    for (int i = 0; i < N; i++) {
        const double mu = rng::uniform();  // un mu por solución, común a todas sus variables
        for (int j = 0; j < D; j++) {
            const double lo = prob.lower(j), hi = prob.upper(j), range = hi - lo;
            double x = std::min(std::max(out.dec(i, j), lo), hi);
            if (out.group[i][j] == out.chosen[i] && range > 0) {
                if (mu <= 0.5)
                    x += range * (std::pow(2.0 * mu + (1.0 - 2.0 * mu) *
                                  std::pow(1.0 - (x - lo) / range, disM + 1.0), 1.0 / (disM + 1.0)) - 1.0);
                else
                    x += range * (1.0 - std::pow(2.0 * (1.0 - mu) + 2.0 * (mu - 0.5) *
                                  std::pow(1.0 - (hi - x) / range, disM + 1.0), 1.0 / (disM + 1.0)));
            }
            out.dec(i, j) = x;
        }
    }
    return out;
}

// Operator.m: ParentDec/ParentMask son (2N) x D; devuelve N hijos.
inline void op(const Problem& prob, const Matrix& ParentDec, const MatrixB& ParentMask,
               const std::vector<double>& fitness, const AlgoConfig& acfg,
               Matrix& OffDec, MatrixB& OffMask) {
    const int half = ParentDec.rows() / 2, D = ParentDec.cols();
    const Matrix P1Dec = ParentDec.topRows(half), P2Dec = ParentDec.middleRows(half, half);
    const MatrixB P1Mask = ParentMask.topRows(half), P2Mask = ParentMask.middleRows(half, half);

    bool anyReal = false;
    for (int e : prob.encoding) if (e != 4) { anyReal = true; break; }

    RealOffspring real;
    if (anyReal) {
        real = glpOperatorGAhalf(prob, P1Dec, P2Dec, acfg.disC, acfg.disM);
        OffDec = real.dec;
        for (int j = 0; j < D; j++)
            if (j < (int)prob.encoding.size() && prob.encoding[j] == 4) OffDec.col(j).setOnes();
    } else {
        OffDec = Matrix::Ones(half, D);
    }

    // Cruce de la máscara
    OffMask = P1Mask;
    std::vector<int> idx;
    for (int i = 0; i < half; i++) {
        idx.clear();
        if (rng::uniform() < 0.5) {
            for (int j = 0; j < D; j++) if (P1Mask(i, j) && !P2Mask(i, j)) idx.push_back(j);
            if (!idx.empty()) OffMask(i, tournament(fitness, -1.0, idx)) = false;  // quita la peor
        } else {
            for (int j = 0; j < D; j++) if (!P1Mask(i, j) && P2Mask(i, j)) idx.push_back(j);
            if (!idx.empty()) { const int v = tournament(fitness, 1.0, idx); OffMask(i, v) = P2Mask(i, v); }
        }
    }

    // Mutación de la máscara dentro del grupo elegido
    if (anyReal) {
        for (int i = 0; i < half; i++) {
            idx.clear();
            if (rng::uniform() < 0.5) {
                for (int j = 0; j < D; j++) if (OffMask(i, j) && real.group[i][j] == real.chosen[i]) idx.push_back(j);
                if (!idx.empty()) OffMask(i, tournament(fitness, -1.0, idx)) = false;
            } else {
                for (int j = 0; j < D; j++) if (!OffMask(i, j) && real.group[i][j] == real.chosen[i]) idx.push_back(j);
                if (!idx.empty()) OffMask(i, tournament(fitness, 1.0, idx)) = true;
            }
        }
    }
}

}  // namespace sparseea2

inline Population SPARSEEA2(Problem& prob, bool verbose = false,
                            const AlgoConfig& acfg = AlgoConfig{}) {
    using namespace sparseea2;
    const int N = prob.N, D = prob.D;
    bool isReal = false;
    for (int e : prob.encoding) if (e != 4) { isReal = true; break; }

    // ── Aptitud de cada variable: sondas de una sola variable ─────────────
    // Desviación deliberada: de las sondas solo se conservan las de objetivos distintos
    // (la selección ambiental elimina el resto de todos modos, así que es equivalente y evita
    // guardar 5·D vectores de D pesos).
    std::vector<double> fitness(D, 0.0);
    Population tempPop;
    Matrix tDec(0, D);
    MatrixB tMask(0, D);
    std::set<std::vector<double>> seen;
    const int reps = isReal ? 5 : 1;
    for (int r = 0; r < reps; r++) {
        Matrix Dec = isReal ? rng::unifrndBounded(D, prob.lower, prob.upper) : Matrix::Ones(D, D);
        for (int j = 0; j < D; j++)
            if (j < (int)prob.encoding.size() && prob.encoding[j] == 4) Dec.col(j).setOnes();
        const MatrixB Mask = MatrixB::Identity(D, D);
        const Population probes = prob.Evaluation(applyMask(Dec, Mask));

        Matrix oc(D, prob.M + probes[0].con.size());
        oc << getObjs(probes), getCons(probes);
        auto [front, maxF] = NDSort(oc, INT_MAX);
        for (int j = 0; j < D; j++) fitness[j] += front[j];

        std::vector<int> keep;
        for (int j = 0; j < D; j++) {
            std::vector<double> o(probes[j].obj.data(), probes[j].obj.data() + probes[j].obj.size());
            if (seen.insert(o).second) keep.push_back(j);
        }
        tempPop = concat(tempPop, subset(probes, keep));
        tDec  = vstack(tDec, selectRows(Dec, keep));
        tMask = vstack(tMask, selectRows(Mask, keep));
    }

    // ── Población inicial ─────────────────────────────────────────────────
    Matrix Dec = isReal ? rng::unifrndBounded(N, prob.lower, prob.upper) : Matrix::Ones(N, D);
    for (int j = 0; j < D; j++)
        if (j < (int)prob.encoding.size() && prob.encoding[j] == 4) Dec.col(j).setOnes();
    MatrixB Mask = MatrixB::Zero(N, D);
    std::vector<int> all(D);
    std::iota(all.begin(), all.end(), 0);
    for (int i = 0; i < N; i++) {
        const int n = (int)std::ceil(rng::uniform() * D);
        for (int t = 0; t < n; t++) Mask(i, tournament(fitness, 1.0, all)) = true;
    }
    Population Pop = prob.Evaluation(applyMask(Dec, Mask));

    SparseSelection sel = sparseEnvSelection(concat(Pop, tempPop), vstack(Dec, tDec),
                                             vstack(Mask, tMask), N);
    Pop = sel.pop; Dec = sel.dec; Mask = sel.mask;
    std::vector<double> front = sel.frontNo, crowd = sel.crowd;
    prob.LogInitial(Pop);

    // ── Optimización ──────────────────────────────────────────────────────
    int gen = 0;
    while (prob.NotTerminated(Pop)) {
        const auto mp = matingByCrowding(2 * N, front, crowd);
        Matrix OffDec;
        MatrixB OffMask;
        op(prob, selectRows(Dec, mp), selectRows(Mask, mp), fitness, acfg, OffDec, OffMask);
        const Population Off = prob.Evaluation(applyMask(OffDec, OffMask));

        sel = sparseEnvSelection(concat(Pop, Off), vstack(Dec, OffDec), vstack(Mask, OffMask), N);
        Pop = sel.pop; Dec = sel.dec; Mask = sel.mask;
        front = sel.frontNo; crowd = sel.crowd;

        if (verbose)
            std::cout << "FE=" << prob.FE << " popSize=" << Pop.size() << "\n";
        prob.LogGeneration(++gen, Pop);
    }
    return Pop;
}
