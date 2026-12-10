#pragma once
#include "../../core/Problem.hpp"
#include "../../core/AlgoConfig.hpp"
#include "../../utils/MatrixUtils.hpp"
#include "../../utils/NDSort.hpp"
#include "../../utils/Random.hpp"
#include "../../utils/Truncation.hpp"
#include <cmath>
#include <iostream>

// S-ECSO: Enhanced competitive swarm optimizer for sparse multi-objective problems.
// Referencia: X. Wang, K. Zhang, J. Wang, and Y. Jin. IEEE TETCI, 2022.
// Port fiel de PlatEMO (Algorithms/Multi-objective optimization/S-ECSO).
// No usa máscaras: la esparsidad sale del umbralizado suave y del recorte a las cotas.
// No usa disC/disM/proM (no tiene SBX ni mutación polinomial).
namespace secso {

constexpr double L_MAX = 0.35, L_MIN = 0.0;
constexpr double W_IN = 0.7968, C1 = 1.4962, C2 = 1.4962;

// SCSparse.m: umbralizado suave; reemplaza cada partícula si el resultado no empeora de frente.
inline void scSparse(Problem& prob, Population& pop, const Vector& L) {
    const Matrix x = getDecs(pop);
    const int n = x.rows(), D = x.cols();
    Matrix nx = Matrix::Zero(n, D);
    for (int i = 0; i < n; i++)
        for (int j = 0; j < D; j++) {
            const double v = x(i, j);
            if (L(j) < std::abs(v)) nx(i, j) = v - L(j) * (v > 0 ? 1.0 : -1.0);
            // Como el original: fuera de rango -> rand*(upper-lower), sin sumar lower.
            if (nx(i, j) > prob.upper(j) || nx(i, j) < prob.lower(j))
                nx(i, j) = rng::uniform() * (prob.upper(j) - prob.lower(j));
        }
    const Population np = prob.Evaluation(nx);
    auto [front, maxF] = NDSort(getObjs(concat(pop, np)), INT_MAX);
    for (int i = 0; i < n; i++)
        if (front[i + n] <= front[i]) pop[i] = np[i];
}

// A_get.m: actualiza el archivo A y escoge gBest.
inline Population archiveUpdate(Problem& prob, const Population& swarm, const Population& A,
                                int iter, Vector& gBest) {
    const Population cc = (iter == 1) ? swarm : concat(A, swarm);
    auto [front, maxF] = NDSort(getObjs(cc), INT_MAX);
    Population nd;
    for (int i = 0; i < (int)cc.size(); i++)
        if (front[i] == 1) nd.push_back(cc[i]);
    Population AA = subset(nd, uniqueRowIndices(getDecs(nd)));

    // Búsqueda local elitista: perturba una dimensión por solución.
    Matrix els = getDecs(AA);
    for (int i = 0; i < els.rows(); i++) {
        const int j = rng::randint(0, prob.D - 1);
        els(i, j) += (prob.upper(j) - prob.lower(j)) * rng::normal();
        els(i, j) = std::min(std::max(els(i, j), prob.lower(j)), prob.upper(j));
    }
    AA = concat(AA, prob.Evaluation(els));

    if ((int)AA.size() > prob.N) {
        const Matrix objs = getObjs(AA);
        auto [fn, mf] = NDSort(objs, prob.N);
        std::vector<bool> next(AA.size(), false);
        std::vector<int> last;
        int taken = 0;
        Eigen::RowVectorXd fmax = Eigen::RowVectorXd::Constant(objs.cols(), -1e300);
        Eigen::RowVectorXd fmin = Eigen::RowVectorXd::Constant(objs.cols(),  1e300);
        for (int i = 0; i < (int)AA.size(); i++) {
            if (fn[i] < mf)       { next[i] = true; taken++; }
            else if (fn[i] == mf) last.push_back(i);
            if (fn[i] == 1) {
                fmax = fmax.cwiseMax(objs.row(i));
                fmin = fmin.cwiseMin(objs.row(i));
            }
        }
        Eigen::RowVectorXd range = fmax - fmin;
        for (int m = 0; m < range.size(); m++)
            if (range(m) == 0) range(m) = 1;  // el original divide por 0 aquí
        Matrix norm(last.size(), objs.cols());
        for (int k = 0; k < (int)last.size(); k++)
            norm.row(k) = (objs.row(last[k]) - fmin).array() / range.array();
        const auto del = truncationByDistance(
            (int)last.size(), (int)last.size() - prob.N + taken,
            [&](int a, int b) { return (norm.row(a) - norm.row(b)).norm(); });
        for (int k = 0; k < (int)last.size(); k++)
            if (!del[k]) next[last[k]] = true;
        AA = subsetMask(AA, next);
    }

    const Matrix objs = getObjs(AA);
    Eigen::RowVectorXd r(objs.cols());
    for (int m = 0; m < r.size(); m++) r(m) = rng::uniform();
    int best = 0;
    double bestF = 1e300;
    for (int i = 0; i < objs.rows(); i++) {
        const double f = objs.row(i).cwiseProduct(r).sum() / r.sum();
        if (f < bestF) { bestF = f; best = i; }
    }
    gBest = AA[best].dec;
    return AA;
}

// ECSO.m: competencia entre tres subenjambres.
inline Population ecso(Problem& prob, const Population& swarm, Matrix& v, const Vector& gBest) {
    Matrix x = getDecs(swarm);
    const Matrix objs = getObjs(swarm);
    const int n = x.rows(), D = x.cols(), s = n / 3;
    // El original usa [1, 1+s, N-s], que falla si N es múltiplo de 3.
    // [0, s, 2s] da los mismos índices cuando N = 100.
    const int start[4] = {0, s, 2 * s, n};

    Matrix llBest(n, D);
    for (int k = 0; k < 3; k++) {
        const int len = start[k + 1] - start[k];
        auto [fn, mf] = NDSort(objs.middleRows(start[k], len), INT_MAX);
        std::vector<int> nd;
        for (int i = 0; i < len; i++)
            if (fn[i] == 1) nd.push_back(start[k] + i);
        const int lb = nd[rng::randint(0, (int)nd.size() - 1)];
        const RowVec best = x.row(lb);
        for (int i = start[k]; i < start[k + 1]; i++) llBest.row(i) = best;
    }

    std::vector<int> perm[3];
    for (int k = 0; k < 3; k++)
        for (int i : rng::randperm(start[k + 1] - start[k])) perm[k].push_back(start[k] + i);

    auto [front, maxF] = NDSort(objs, INT_MAX);

    for (int i = 0; i < s; i++) {
        const int c[3] = {perm[0][i], perm[1][i], perm[2][i]};
        int win = 0;
        for (int k = 1; k < 3; k++)
            if (front[c[k]] < front[c[win]]) win = k;
        const int w  = c[win];
        const int l1 = c[win == 0 ? 1 : 0];
        const int l2 = c[win == 2 ? 1 : 2];

        auto learn = [&](int l) {  // el primer perdedor aprende del ganador
            const double a = rng::uniform(), b = rng::uniform();
            v.row(l) = a * v.row(l) + b * (x.row(w) - x.row(l));
            x.row(l) += v.row(l);
        };
        auto pso = [&](int l) {    // el segundo sigue al mejor local y global
            const double a = rng::uniform(), b = rng::uniform();
            v.row(l) = W_IN * v.row(l) + C1 * a * (llBest.row(l) - x.row(l))
                     + C2 * b * (gBest.transpose() - x.row(l));
            x.row(l) += v.row(l);
        };
        if (rng::uniform() < 0.5) { learn(l1); pso(l2); }
        else                      { learn(l2); pso(l1); }
    }

    for (int j = 0; j < D; j++)
        x.col(j) = x.col(j).cwiseMax(prob.lower(j)).cwiseMin(prob.upper(j));
    return prob.Evaluation(x);
}

}  // namespace secso

inline Population SECSO(Problem& prob, bool verbose = false,
                        const AlgoConfig& = AlgoConfig{}) {
    using namespace secso;
    const int N = prob.N, D = prob.D;
    const Vector range = prob.upper - prob.lower;
    const double iterLimit = (double)prob.maxFE / N / 3 - 1;
    const Vector step = (L_MAX - L_MIN) * range / iterLimit;
    Vector lamb = L_MAX * range;

    const Matrix x0 = rng::unifrndBounded(N, prob.lower, prob.upper);
    Matrix v(N, D);
    for (int j = 0; j < D; j++)
        for (int i = 0; i < N; i++) v(i, j) = rng::uniform() * range(j) + prob.lower(j);

    Population A = prob.Evaluation(x0);  // archivo (A en el artículo)
    Population swarm = A;                // población x
    prob.LogInitial(A);

    int iter = 0;
    while (prob.NotTerminated(A)) {
        iter++;
        // Última iteración: el original fuerza FE = maxFE. prob.evalCount conserva
        // las evaluaciones realmente hechas.
        if (iter > iterLimit) prob.FE = prob.maxFE;
        scSparse(prob, swarm, lamb);
        Vector gBest;
        A = archiveUpdate(prob, swarm, A, iter, gBest);
        swarm = ecso(prob, swarm, v, gBest);
        lamb -= step;

        if (verbose)
            std::cout << "FE=" << prob.FE << " evals=" << prob.evalCount
                      << " archive=" << A.size() << "\n";
        prob.LogGeneration(iter, A);
    }
    return A;
}
