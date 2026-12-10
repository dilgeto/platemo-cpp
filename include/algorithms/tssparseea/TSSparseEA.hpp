#pragma once
#include "../../core/Problem.hpp"
#include "../../core/AlgoConfig.hpp"
#include "../../utils/GAhalf.hpp"
#include "../../utils/MaskOperators.hpp"
#include "../../utils/SparseEnvSelection.hpp"
#include <cmath>
#include <iostream>
#include <limits>
#include <numeric>

// TS-SparseEA: Two-stage SparseEA.
// Referencia: J. Jiang, F. Han, J. Wang, Q. Ling, H. Han, and Y. Wang.
// Port fiel de PlatEMO (Algorithms/Multi-objective optimization/TS-SparseEA).
//   Etapa 1: agrupa variables según sondas de una sola variable y optimiza
//            máscaras binarias de grupos.
//   Etapa 2: SparseEA con emparejamiento Dec-Mask por similitud coseno.
namespace tssparseea {

constexpr double R_EVA   = 0.1;  // fracción de evaluaciones para la etapa 1
constexpr int    N_GROUP = 50;   // número de grupos de variables

struct Grouping {
    std::vector<std::vector<int>> sub;  // variables de cada grupo
    Population pop;                     // sondas de la última repetición
    Matrix     dec;
    MatrixB    mask;
};

inline Grouping group(Problem& prob, bool isReal) {
    const int D = prob.D;
    std::vector<double> fitness(D, 0.0);
    Grouping g;
    g.mask = MatrixB::Identity(D, D);
    const int reps = isReal ? 5 : 1;
    for (int r = 0; r < reps; r++) {
        g.dec = isReal ? rng::unifrndBounded(D, prob.lower, prob.upper) : Matrix::Ones(D, D);
        g.pop = prob.Evaluation(applyMask(g.dec, g.mask));
        Matrix oc(D, prob.M + g.pop[0].con.size());
        oc << getObjs(g.pop), getCons(g.pop);
        auto [front, maxF] = NDSort(oc, INT_MAX);
        for (int j = 0; j < D; j++) fitness[j] += front[j];
    }

    const int gamma = (D + N_GROUP - 1) / N_GROUP;  // ceil(D / nGroup)
    int remaining = D;
    while (remaining > gamma) {
        std::vector<int> order(D);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(),
                         [&](int a, int b) { return fitness[a] < fitness[b]; });
        g.sub.emplace_back(order.begin(), order.begin() + gamma);
        for (int j : g.sub.back()) fitness[j] = std::numeric_limits<double>::infinity();
        remaining -= gamma;
    }
    std::vector<int> rest;
    for (int j = 0; j < D; j++)
        if (std::isfinite(fitness[j])) rest.push_back(j);
    g.sub.push_back(rest);
    // Como el cell array 1 x nGroup del original: los grupos sin variables quedan vacíos.
    if ((int)g.sub.size() < N_GROUP) g.sub.resize(N_GROUP);
    return g;
}

// Expande la máscara de grupos W a máscara de variables.
inline MatrixB expand(const MatrixB& W, const std::vector<std::vector<int>>& sub, int D) {
    MatrixB mask = MatrixB::Zero(W.rows(), D);
    for (int i = 0; i < W.rows(); i++)
        for (int g = 0; g < W.cols(); g++)
            if (W(i, g))
                for (int j : sub[g]) mask(i, j) = true;
    return mask;
}

// Evalúa en un solo lote (para paralelizar) lo que el original evalúa de uno en uno.
inline Population fitfunc(Problem& prob, const MatrixB& W,
                          const std::vector<std::vector<int>>& sub, const RowVec& ref) {
    const MatrixB mask = expand(W, sub, prob.D);
    const Matrix  dec  = ref.replicate(W.rows(), 1);
    return prob.Evaluation(applyMask(dec, mask));
}

// Match.m: a cada máscara le asigna el Dec (normalizado) de mayor similitud coseno,
// sin repetir Dec. Los cosenos indefinidos (vector nulo) se ignoran como en max() de MATLAB.
inline Matrix match(const Matrix& Dec, const MatrixB& Mask, const Problem& prob) {
    const int D = prob.D;
    const Eigen::RowVectorXd lo = prob.lower.transpose();
    const Eigen::RowVectorXd range = (prob.upper - prob.lower).transpose();
    Matrix NDec = (Dec.rowwise() - lo).array().rowwise() / range.array();
    const Vector norms = NDec.rowwise().norm();

    Matrix out = Matrix::Zero(Mask.rows(), D);
    std::vector<int> avail(NDec.rows()), pending(Mask.rows());
    std::iota(avail.begin(), avail.end(), 0);
    std::iota(pending.begin(), pending.end(), 0);

    while (!pending.empty() && !avail.empty()) {
        const int k = rng::randint(0, (int)pending.size() - 1);
        const int i = pending[k];
        const Vector m = Mask.row(i).transpose().cast<double>();
        const double mn = m.norm();
        int best = 0;
        double bestCos = -std::numeric_limits<double>::infinity();
        for (int a = 0; a < (int)avail.size(); a++) {
            const double den = mn * norms(avail[a]);
            if (den <= 0) continue;
            const double c = NDec.row(avail[a]).dot(m) / den;
            if (c > bestCos) { bestCos = c; best = a; }
        }
        out.row(i) = NDec.row(avail[best]);
        pending.erase(pending.begin() + k);
        avail.erase(avail.begin() + best);
    }
    return (out.array().rowwise() * range.array()).matrix().rowwise() + lo;
}

}  // namespace tssparseea

inline Population TSSPARSEEA(Problem& prob, bool verbose = false,
                             const AlgoConfig& acfg = AlgoConfig{}) {
    using namespace tssparseea;
    const int N = prob.N, D = prob.D;
    const bool isReal = prob.encoding.empty() || prob.encoding[0] != 4;

    Matrix Dec = isReal ? rng::unifrndBounded(N, prob.lower, prob.upper) : Matrix::Ones(N, D);
    MatrixB Mask(N, D);
    for (int i = 0; i < N; i++)
        for (int j = 0; j < D; j++) Mask(i, j) = rng::uniform() < 0.5;
    Population Pop = prob.Evaluation(applyMask(Dec, Mask));

    // ── Etapa 1: optimización de grupos binarios ──────────────────────────
    {
        const Matrix Ref = isReal
            ? sparseEnvSelection(Pop, Dec, Mask, prob.M + 1, true).dec
            : Matrix::Ones(1, D);
        const Grouping G = group(prob, isReal);
        const int nSub = G.sub.size();
        const double evalBudget = R_EVA * prob.maxFE - prob.FE;

        for (int r = 0; r < Ref.rows(); r++) {
            const RowVec ref = Ref.row(r);
            MatrixB W(N, nSub);
            for (int i = 0; i < N; i++)
                for (int g = 0; g < nSub; g++) W(i, g) = rng::randint(0, 1) == 1;
            W.row(0).setConstant(false);
            W(0, 0) = true;

            Population GPop = fitfunc(prob, W, G.sub, ref);
            SparseSelection sel = sparseEnvSelection(GPop, ref.replicate(N, 1), W, N, true);
            std::vector<double> front = sel.frontNo, crowd = sel.crowd;

            // Con presupuestos pequeños evalBudget es negativo y no hay iteraciones.
            const double iters = std::floor(evalBudget / N / Ref.rows());
            for (int it = 0; it < iters; it++) {
                // Como el original: en la 1ª iteración los índices provienen de la
                // población deduplicada pero se aplican sobre W completo.
                const auto mp = matingByCrowding(N, front, crowd);
                const MatrixB OffW = onePointFlip(selectRows(W, mp));
                const Population OffPop = fitfunc(prob, OffW, G.sub, ref);
                const MatrixB allW = vstack(W, OffW);
                sel   = sparseEnvSelection(concat(GPop, OffPop),
                                           ref.replicate(allW.rows(), 1), allW, N, true);
                GPop  = sel.pop;
                W     = sel.mask;
                front = sel.frontNo;
                crowd = sel.crowd;
            }

            const MatrixB OffMask = expand(W, G.sub, D);
            Matrix OffDec = Matrix::Ones(W.rows(), D);
            if (isReal)
                for (int j = 0; j < W.rows(); j++)
                    OffDec.row(j) = match(Dec, OffMask.row(j), prob);
            const Population Off = prob.Evaluation(applyMask(OffDec, OffMask));

            SparseSelection s = sparseEnvSelection(concat(concat(Pop, Off), G.pop),
                                                   vstack(vstack(Dec, OffDec), G.dec),
                                                   vstack(vstack(Mask, OffMask), G.mask),
                                                   N, true);
            Pop = s.pop; Dec = s.dec; Mask = s.mask;
        }
    }

    // ── Etapa 2: SparseEA ─────────────────────────────────────────────────
    SparseSelection sel = sparseEnvSelection(Pop, Dec, Mask, N, true);
    std::vector<double> front = sel.frontNo, crowd = sel.crowd;
    prob.LogInitial(Pop);

    int gen = 0;
    while (prob.NotTerminated(Pop)) {
        const auto mp = matingByCrowding(N, front, crowd);
        const MatrixB OffMask = onePointFlip(selectRows(Mask, mp));
        Matrix OffDec = Matrix::Ones(OffMask.rows(), D);
        if (isReal) {
            OffDec = gaHalfReal(selectRows(Dec, mp), prob.lower, prob.upper,
                                acfg.disC, acfg.disM, acfg.proM);
            OffDec = match(OffDec, OffMask, prob);
        }
        const Population Off = prob.Evaluation(applyMask(OffDec, OffMask));
        sel = sparseEnvSelection(concat(Pop, Off), vstack(Dec, OffDec),
                                 vstack(Mask, OffMask), N, true);
        Pop = sel.pop; Dec = sel.dec; Mask = sel.mask;
        front = sel.frontNo; crowd = sel.crowd;

        if (verbose)
            std::cout << "FE=" << prob.FE << " popSize=" << Pop.size() << "\n";
        prob.LogGeneration(++gen, Pop);
    }
    return Pop;
}
