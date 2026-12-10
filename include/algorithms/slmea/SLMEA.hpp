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

// SLMEA: Super-large-scale multi-objective evolutionary algorithm.
// Referencia: Y. Tian et al. IEEE Transactions on Neural Networks and Learning Systems.
// Port fiel de PlatEMO (Algorithms/Multi-objective optimization/SLMEA), sin la rama GPU.
// Desde la generación T agrupa variables según un archivo de máscaras y aplica los
// operadores también en el espacio reducido de grupos.
//
// std::fmin/std::fmax se usan a propósito: ignoran NaN como min/max de MATLAB,
// y este algoritmo produce NaN (0/0) cuando ningún hijo viene de grupos.
namespace slmea {

constexpr int T_GROUP = 20;  // generación desde la que se agrupa

struct ArchiveInfo {
    std::vector<double> fitness;    // distancia de cada variable a la de referencia
    std::vector<int> mix, zero, one;
};

// CalculateFitness.m
inline ArchiveInfo calculateFitness(const MatrixB& A, int D) {
    const int len = A.rows();
    std::vector<double> ratio(D);
    double minR = std::numeric_limits<double>::infinity();
    for (int j = 0; j < D; j++) {
        ratio[j] = (double)A.col(j).count() / len;
        minR = std::min(minR, std::abs(ratio[j] - 0.5));
    }
    std::vector<int> EL;
    for (int j = 0; j < D; j++)
        if (std::abs(ratio[j] - 0.5) == minR) EL.push_back(j);
    const int ref = EL[rng::randint(0, (int)EL.size() - 1)];

    ArchiveInfo info;
    info.fitness.resize(D);
    for (int j = 0; j < D; j++) {
        int hd = 0, ad = 0;
        for (int i = 0; i < len; i++) {
            const bool a = A(i, ref), b = A(i, j);
            hd += (a != b);
            ad += (a && b);
        }
        info.fitness[j] = (double)hd / (hd + ad);  // NaN si ambas columnas son nulas
        if (ratio[j] > 0 && ratio[j] < 1) info.mix.push_back(j);
        else if (ratio[j] == 0)           info.zero.push_back(j);
        else                              info.one.push_back(j);
    }
    return info;
}

// CpuGroup.m: etiqueta (1..MAX) por variable mixta, en orden creciente de fitness.
inline std::vector<int> groupLabels(int G, const std::vector<double>& x, int& MAX) {
    const int n = x.size();
    const int per = n / G;
    std::vector<int> label(n);
    if (per == 1) {
        std::iota(label.begin(), label.end(), 1);
        MAX = n;
        return label;
    }
    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {  // NaN al final
        if (std::isnan(x[b])) return !std::isnan(x[a]);
        return x[a] < x[b];
    });
    for (int k = 0; k < n; k++)
        label[order[k]] = (k < per * G) ? k / per + 1 : G + 1;
    MAX = (n % G == 0) ? G : G + 1;
    return label;
}

struct Offspring {
    Matrix  dec;
    MatrixB mask;
    int     nGrouped = 0;  // hijos (los primeros) generados en el espacio de grupos
};

// Operator.m. ParentDec/ParentMask: 2N x D.
inline Offspring reproduce(const Problem& prob, const Matrix& ParentDec, const MatrixB& ParentMask,
                           const ArchiveInfo& info, double P, double RC, double& numGroup,
                           int globalGen, const AlgoConfig& acfg) {
    const int half = ParentDec.rows() / 2, D = ParentDec.cols();
    const bool grouping = globalGen >= T_GROUP;

    std::vector<int> Index(D, 0);
    int MAX = 0;
    if (grouping) {
        const int nMix = info.mix.size();
        numGroup = std::fmin(200.0, std::fmin((double)nMix, std::ceil(numGroup * RC)));
        std::vector<int> label;
        if (nMix > 0) {
            // El original falla si numGroup llega a 0 (ocurre tras una generación sin
            // variables mixtas). Se fuerza un mínimo de 1 grupo.
            if (numGroup < 1) numGroup = 1;
            std::vector<double> x(nMix);
            for (int k = 0; k < nMix; k++) x[k] = info.fitness[info.mix[k]];
            label = groupLabels((int)numGroup, x, MAX);
        }
        if (!info.zero.empty()) { MAX++; for (int j : info.zero) Index[j] = MAX; }
        if (!info.one.empty())  { MAX++; for (int j : info.one)  Index[j] = MAX; }
        for (int k = 0; k < nMix; k++) Index[info.mix[k]] = label[k];
    }

    std::vector<int> loc, rest;
    for (int i = 0; i < half; i++) {
        const bool g = rng::uniform() < P;
        (grouping && g ? loc : rest).push_back(i);
    }

    auto pairRows = [&](const std::vector<int>& idx) {
        std::vector<int> r = idx;
        for (int i : idx) r.push_back(half + i);
        return r;
    };

    Offspring off;
    off.dec.resize(0, D);
    off.mask.resize(0, D);

    if (!loc.empty()) {
        const std::vector<int> rows = pairRows(loc);
        const int n = rows.size();
        std::vector<std::vector<int>> members(MAX);
        for (int j = 0; j < D; j++) members[Index[j] - 1].push_back(j);

        // Codificación: un gen por grupo.
        MatrixB gMask(n, MAX);
        Matrix  gDec(n, MAX);
        for (int i = 0; i < n; i++) {
            for (int g = 0; g < MAX; g++) {
                int ones = 0;
                double sum = 0;
                for (int j : members[g]) {
                    ones += ParentMask(rows[i], j);
                    sum  += (ParentDec(rows[i], j) - prob.lower(j)) /
                            (prob.upper(j) - prob.lower(j));
                }
                const double m = members[g].size();
                gMask(i, g) = (ones / m) > rng::uniform();
                gDec(i, g)  = sum / m;
            }
        }
        const MatrixB cMask = onePointFlip(gMask);
        const Matrix  cDec  = gaHalfReal(gDec, Vector::Zero(MAX), Vector::Ones(MAX),
                                         acfg.disC, acfg.disM, acfg.proM);
        // Decodificación.
        const int nc = cMask.rows();
        MatrixB dMask(nc, D);
        Matrix  dDec(nc, D);
        for (int j = 0; j < D; j++) {
            const int g = Index[j] - 1;
            for (int i = 0; i < nc; i++) {
                dMask(i, j) = cMask(i, g);
                dDec(i, j)  = cDec(i, g) * (prob.upper(j) - prob.lower(j)) + prob.lower(j);
            }
        }
        off.mask = dMask;
        off.dec  = dDec;
        off.nGrouped = nc;
    }

    if (!rest.empty()) {
        const std::vector<int> rows = pairRows(rest);
        const MatrixB m = onePointFlip(selectRows(ParentMask, rows));
        const Matrix  d = gaHalfReal(selectRows(ParentDec, rows), prob.lower, prob.upper,
                                     acfg.disC, acfg.disM, acfg.proM);
        off.mask = vstack(off.mask, m);
        off.dec  = vstack(off.dec, d);
    }
    return off;
}

}  // namespace slmea

inline Population SLMEA(Problem& prob, bool verbose = false,
                        const AlgoConfig& acfg = AlgoConfig{}) {
    using namespace slmea;
    const int N = prob.N, D = prob.D;
    double P = 0.5, numGroup = 10, Lr = 0, RC = 1;
    int globalGen = 1;

    MatrixB Mask = MatrixB::Zero(N, D);
    for (int i = 0; i < N; i++) {
        const int k = std::max(1, (int)std::ceil(rng::uniform() * D));
        for (int t = 0; t < k; t++) Mask(i, rng::randint(0, D - 1)) = true;
    }
    Matrix Dec = rng::unifrndBounded(N, prob.lower, prob.upper);
    Population Pop = prob.Evaluation(applyMask(Dec, Mask));

    SparseSelection sel = sparseEnvSelection(Pop, Dec, Mask, N);
    Pop = sel.pop; Dec = sel.dec; Mask = sel.mask;
    std::vector<double> front = sel.frontNo, crowd = sel.crowd;

    // Archivo de soluciones del primer frente.
    Matrix  arcObj(0, prob.M);
    MatrixB arcMask(0, D);
    auto addElite = [&]() {
        std::vector<int> idx;
        for (int i = 0; i < (int)Pop.size(); i++)
            if (front[i] == 1) idx.push_back(i);
        const Matrix objs = getObjs(Pop);
        arcObj  = vstack(arcObj, selectRows(objs, idx));
        arcMask = vstack(arcMask, selectRows(Mask, idx));
    };
    addElite();
    ArchiveInfo info = calculateFitness(arcMask, D);
    prob.LogInitial(Pop);

    int gen = 0;
    while (prob.NotTerminated(Pop)) {
        const auto mp = matingByCrowding(2 * N, front, crowd);
        const slmea::Offspring off = reproduce(prob, selectRows(Dec, mp), selectRows(Mask, mp),
                                               info, P, RC, numGroup, globalGen, acfg);
        const Population Off = prob.Evaluation(applyMask(off.dec, off.mask));
        globalGen++;
        sel = sparseEnvSelection(concat(Pop, Off), vstack(Dec, off.dec),
                                 vstack(Mask, off.mask), N);
        Pop = sel.pop; Dec = sel.dec; Mask = sel.mask;
        front = sel.frontNo; crowd = sel.crowd;

        if (globalGen >= T_GROUP + 1) {
            auto [fn, maxF] = NDSort(getObjs(Off), 1);
            const double len = off.nGrouped;
            double a = 0, b = 0;
            for (int i = 0; i < (int)fn.size(); i++)
                if (fn[i] == 1) (i < off.nGrouped ? a : b) += 1;
            P  = std::fmin(0.95, std::fmax(0.05,
                     0.5 * (P + (a * (N - len) / (a * (N - len) + b * len)))));
            RC = std::exp((a / (len + 0.00001) - Lr) / numGroup);
            Lr = a / len;
        }

        // Actualizar archivo: únicos (por objetivo), no dominados y máximo 100.
        addElite();
        {
            const std::vector<int> uni = uniqueRowIndices(arcObj);
            const Matrix  o = selectRows(arcObj, uni);
            const MatrixB m = selectRows(arcMask, uni);
            auto [fn, maxF] = NDSort(o, 1);
            std::vector<int> keep;
            for (int i = 0; i < o.rows(); i++)
                if (fn[i] == 1) keep.push_back(i);
            if (keep.size() > 100) {
                const auto r = rng::randperm(keep.size(), 100);
                std::vector<int> k2;
                for (int i : r) k2.push_back(keep[i]);
                keep = k2;
            }
            arcObj  = selectRows(o, keep);
            arcMask = selectRows(m, keep);
        }
        info = calculateFitness(arcMask, D);

        if (verbose)
            std::cout << "FE=" << prob.FE << " popSize=" << Pop.size()
                      << " numGroup=" << numGroup << "\n";
        prob.LogGeneration(++gen, Pop);
    }
    return Pop;
}
