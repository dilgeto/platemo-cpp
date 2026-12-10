#pragma once
#include "../../core/Problem.hpp"
#include "../../core/AlgoConfig.hpp"
#include "../../utils/GAhalf.hpp"
#include "../../utils/SparseEnvSelection.hpp"
#include <cmath>
#include <iostream>
#include <set>

// DKCA: Dynamic knowledge-guided coevolutionary algorithm.
// Referencia: Y. Li, C. Lyu, and J. Liu. Swarm and Evolutionary Computation, 2024.
// Port fiel de PlatEMO (Algorithms/Multi-objective optimization/DKCA).
// Coevoluciona la población completa y otra restringida a un subconjunto de
// variables (dim) escogido mediante sondas.
namespace dkca {

constexpr int    N2 = 4;    // repeticiones de las sondas
constexpr double T_RATIO = 0.3;  // t
constexpr int    K_SAME  = 4;    // k

// TournamentSelection(2,1,f): el mejor (menor) de dos candidatos al azar.
inline int pick(const std::vector<double>& fitness, const std::vector<int>& idx, double sign) {
    const int n = idx.size();
    const int a = idx[rng::randint(0, n - 1)];
    const int b = idx[rng::randint(0, n - 1)];
    return (sign * fitness[b] < sign * fitness[a]) ? b : a;
}

// Parte de máscaras de Operator.m. ParentMask: 2N x W (W = D o d1).
// Como en el original, para W = d1 se indexa Fitness con las posiciones reducidas.
inline MatrixB maskOperator(const MatrixB& ParentMask, const std::vector<double>& fitness) {
    const int N = ParentMask.rows() / 2, W = ParentMask.cols();
    MatrixB Off = ParentMask.topRows(N);
    std::vector<int> idx;
    for (int i = 0; i < N; i++) {
        const bool drop = rng::uniform() < 0.5;
        idx.clear();
        for (int j = 0; j < W; j++) {
            const bool p1 = ParentMask(i, j), p2 = ParentMask(N + i, j);
            if (drop ? (p1 && !p2) : (!p1 && p2)) idx.push_back(j);
        }
        if (!idx.empty()) {
            const int j = pick(fitness, idx, drop ? -1.0 : 1.0);
            Off(i, j) = drop ? false : ParentMask(N + i, j);
        }
    }
    for (int i = 0; i < N; i++) {
        const bool drop = rng::uniform() < 0.5;
        idx.clear();
        for (int j = 0; j < W; j++)
            if (Off(i, j) == drop) idx.push_back(j);
        if (!idx.empty()) {
            const int j = pick(fitness, idx, drop ? -1.0 : 1.0);
            Off(i, j) = !drop;
        }
    }
    return Off;
}

// DimSelection.m: variables cuya sonda no queda en un frente peor que la solución nula.
inline std::vector<int> dimSelection(Problem& prob, const Matrix& Dec, const Matrix& Dec2,
                                     double T) {
    const int D = prob.D;
    auto good = [&](const Matrix& dec) {
        Matrix test = Matrix::Zero(D + 1, D);       // fila 0: solución nula
        for (int j = 0; j < D; j++) test(j + 1, j) = dec(j, j);
        const Population ind = prob.Evaluation(test);
        auto [front, maxF] = NDSort(getObjs(ind), INT_MAX);
        std::set<int> s;                            // 0 = solución nula, j+1 = variable j
        for (int i = 0; i <= D; i++)
            if (front[i] <= front[0]) s.insert(i);
        return s;
    };
    const std::set<int> a = good(Dec);
    const std::set<int> b = good(Dec2);

    std::vector<int> dim;
    if ((double)a.size() <= T) {
        std::set<int> u = a;
        u.insert(b.begin(), b.end());
        for (int i : u) if (i > 0) dim.push_back(i - 1);
    } else {
        for (int i : a) if (i > 0 && b.count(i)) dim.push_back(i - 1);
    }
    return dim;
}

// Escribe en OffMask los bits de la población reducida (solo activa, nunca apaga).
inline void injectReduced(MatrixB& OffMask, const MatrixB& reduced, const std::vector<int>& dim) {
    const int n = std::min(OffMask.rows(), reduced.rows());
    for (int i = 0; i < n; i++)
        for (int j = 0; j < reduced.cols(); j++)
            if (reduced(i, j)) OffMask(i, dim[j]) = true;
}

}  // namespace dkca

inline Population DKCA(Problem& prob, bool verbose = false,
                       const AlgoConfig& acfg = AlgoConfig{}) {
    using namespace dkca;
    const int N = prob.N, D = prob.D;
    const double T = T_RATIO * D;
    const bool isReal = prob.encoding.empty() || prob.encoding[0] != 4;
    auto randomDec = [&](int n) -> Matrix {
        return isReal ? rng::unifrndBounded(n, prob.lower, prob.upper) : Matrix::Ones(n, D);
    };

    // ── Sondas de una variable ────────────────────────────────────────────
    // Del conjunto de sondas solo importan las primeras apariciones de cada vector
    // objetivo (la selección posterior descarta el resto), así que solo esas se
    // guardan. Equivale al original y evita matrices de 4D x D.
    std::vector<double> fitness(D, 0.0);
    Population probePop;
    std::vector<Vector> probeDec;
    std::vector<int>    probeVar;
    std::set<std::vector<double>> seenObj;
    Matrix Dec, Dec2;
    for (int r = 0; r < N2; r++) {
        Dec  = randomDec(D);
        Dec2 = randomDec(D);
        const Population p = prob.Evaluation(applyMask(Dec, MatrixB::Identity(D, D)));
        Matrix oc(D, prob.M + p[0].con.size());
        oc << getObjs(p), getCons(p);
        auto [front, maxF] = NDSort(oc, INT_MAX);
        for (int j = 0; j < D; j++) {
            fitness[j] += front[j];
            std::vector<double> key(p[j].obj.data(), p[j].obj.data() + p[j].obj.size());
            if (seenObj.insert(key).second) {
                probePop.push_back(p[j]);
                probeDec.push_back(Dec.row(j).transpose());
                probeVar.push_back(j);
            }
        }
    }

    // ── Selección de dimensiones y población reducida ─────────────────────
    const std::vector<int> dim = dimSelection(prob, Dec, Dec2, T);
    const int d1 = dim.size();
    Population Pop1;
    MatrixB Mask1(0, d1);
    std::vector<double> front1, crowd1;
    if (d1 == 0) {
        // El original falla en este caso. Aquí se continúa solo con la población completa.
        std::cerr << "DKCA: ninguna dimensión seleccionada; sin población reducida.\n";
    } else {
        const MatrixB I = MatrixB::Identity(d1, d1);
        Population lastPop, allPop;
        MatrixB allMask(0, d1);
        for (int it = 0; it < 4; it++) {
            const Matrix dec = randomDec(d1);
            Matrix x = Matrix::Zero(d1, D);
            for (int j = 0; j < d1; j++) x(j, dim[j]) = dec(j, dim[j]);
            lastPop = prob.Evaluation(x);
            allPop  = concat(allPop, lastPop);
            allMask = vstack(allMask, I);
        }
        const int numE = std::min(4 * d1, N);
        const SparseSelection s = sparseEnvSelection(concat(lastPop, allPop), Matrix(0, 0),
                                                     vstack(I, allMask), numE);
        Pop1 = s.pop; Mask1 = s.mask; front1 = s.frontNo; crowd1 = s.crowd;
    }

    // ── Población completa ────────────────────────────────────────────────
    Matrix PDec = randomDec(N);
    MatrixB Mask = MatrixB::Zero(N, D);
    {
        std::vector<int> all(D);
        for (int j = 0; j < D; j++) all[j] = j;
        for (int i = 0; i < N; i++) {
            const int k = std::max(1, (int)std::ceil(rng::uniform() * D));
            for (int t = 0; t < k; t++) Mask(i, pick(fitness, all, 1.0)) = true;
        }
    }
    Population Pop = prob.Evaluation(applyMask(PDec, Mask));
    SparseSelection sel;
    {
        const int np = probePop.size();
        Matrix  tDec(np, D);
        MatrixB tMask = MatrixB::Zero(np, D);
        for (int i = 0; i < np; i++) {
            tDec.row(i) = probeDec[i].transpose();
            tMask(i, probeVar[i]) = true;
        }
        sel = sparseEnvSelection(concat(Pop, probePop), vstack(PDec, tDec),
                                 vstack(Mask, tMask), N);
    }
    Pop = sel.pop; PDec = sel.dec; Mask = sel.mask;
    std::vector<double> front = sel.frontNo, crowd = sel.crowd;
    prob.LogInitial(Pop);

    // ── Bucle evolutivo ───────────────────────────────────────────────────
    std::vector<int> nonZero(N, 0);
    int generation = 1, numTemp = 0, same = 0, gen = 0;
    while (prob.NotTerminated(Pop)) {
        const auto mp = matingByCrowding(2 * N, front, crowd);
        MatrixB OffMask = maskOperator(selectRows(Mask, mp), fitness);
        const Matrix OffDec = isReal
            ? gaHalfReal(selectRows(PDec, mp), prob.lower, prob.upper,
                         acfg.disC, acfg.disM, acfg.proM)
            : Matrix::Ones(N, D);

        MatrixB OffReduced(0, d1);
        if (d1 > 0) {
            const auto mp1 = matingByCrowding(2 * N, front1, crowd1);
            OffReduced = maskOperator(selectRows(Mask1, mp1), fitness);
            injectReduced(OffMask, OffReduced, dim);
        }

        const Population Off = prob.Evaluation(applyMask(OffDec, OffMask));
        if (d1 > 0) {
            const SparseSelection s = sparseEnvSelection(concat(Pop1, Off), Matrix(0, 0),
                                                         vstack(Mask1, OffReduced), N);
            Pop1 = s.pop; Mask1 = s.mask; front1 = s.frontNo; crowd1 = s.crowd;
        }
        sel = sparseEnvSelection(concat(Pop, Off), vstack(PDec, OffDec),
                                 vstack(Mask, OffMask), N);
        Pop = sel.pop; PDec = sel.dec; Mask = sel.mask;
        front = sel.frontNo; crowd = sel.crowd;

        // Conocimiento dinámico: si la moda de esparsidad se estanca, premia sus variables.
        // nonZero conserva N entradas, como el vector del original.
        for (int i = 0; i < Mask1.rows() && i < N; i++) nonZero[i] = Mask1.row(i).count();
        std::map<int, int> freq;
        for (int v : nonZero) freq[v]++;
        int mode = 0, best = 0;
        for (const auto& [v, c] : freq)
            if (c > best) { best = c; mode = v; }

        same = (generation > 1 && numTemp == mode) ? same + 1 : 1;
        numTemp = mode;
        generation++;
        if (same > K_SAME) {
            std::set<int> base;
            for (int i = 0; i < Mask1.rows(); i++)
                if (Mask1.row(i).count() == numTemp)
                    for (int j = 0; j < d1; j++)
                        if (Mask1(i, j)) base.insert(dim[j]);
            for (int j : base) fitness[j] -= std::ceil(fitness[j] / N2);
        }

        if (verbose)
            std::cout << "FE=" << prob.FE << " popSize=" << Pop.size() << " d1=" << d1 << "\n";
        prob.LogGeneration(++gen, Pop);
    }
    return Pop;
}
