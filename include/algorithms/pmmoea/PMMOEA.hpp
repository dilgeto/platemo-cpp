#pragma once
#include "../../core/Problem.hpp"
#include "../../core/AlgoConfig.hpp"
#include "../../utils/GAhalf.hpp"
#include "../../utils/MatrixUtils.hpp"
#include "../../utils/NDSort.hpp"
#include "../../utils/TournamentSelection.hpp"
#include "../../utils/Truncation.hpp"
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <set>

// PM-MOEA: Pattern mining based multi-objective evolutionary algorithm.
// Referencia: Y. Tian, C. Lu, X. Zhang, F. Cheng, and Y. Jin. IEEE Trans. Cybernetics, 2022.
// Port fiel de PlatEMO (Algorithms/Multi-objective optimization/PM-MOEA).
// En cada generación mina de la élite patrones "máximos" y "mínimos" de variables
// activas y los usa para construir las máscaras de los hijos.
//
// Los operadores de máscara son los de PM-MOEA (no los del port de MOEA-CKF).
namespace pmmoea {

constexpr int N_PATTERNS = 20;

using Bits = std::vector<char>;                // patrón o máscara
using Words = std::vector<std::uint64_t>;      // versión empaquetada

inline Words pack(const Bits& b) {
    Words w((b.size() + 63) / 64, 0);
    for (size_t j = 0; j < b.size(); j++)
        if (b[j]) w[j / 64] |= std::uint64_t(1) << (j % 64);
    return w;
}
inline int popcount(const Words& a) {
    int c = 0;
    for (auto x : a) c += __builtin_popcountll(x);
    return c;
}
inline int hamming(const Words& a, const Words& b) {
    int c = 0;
    for (size_t k = 0; k < a.size(); k++) c += __builtin_popcountll(a[k] ^ b[k]);
    return c;
}
inline bool isSubset(const Words& a, const Words& b) {  // a ⊆ b
    for (size_t k = 0; k < a.size(); k++)
        if (a[k] & ~b[k]) return false;
    return true;
}

// BinaryCrossover.m (no balanceado) sobre una fila.
inline Bits crossover(const Bits& p1, const Bits& p2) {
    Bits off = p1;
    std::vector<int> diff;
    int ones = 0;
    for (size_t j = 0; j < p1.size(); j++)
        if (p1[j] != p2[j]) { diff.push_back(j); ones += p1[j] ? 1 : 0; }
    if (diff.empty()) return off;
    const double m = (double)ones / diff.size();
    const double r = std::min(std::min(0.5, 2 * m), 2 * (1 - m));
    if (r <= 0) return off;
    for (int j : diff) {
        const double rate = off[j] ? r / 2 / m : r / 2 / (1 - m);
        if (rng::uniform() < rate) off[j] = !off[j];
    }
    return off;
}

// BinaryMutation.m (no balanceada) sobre una fila. Con la fila vacía o llena no muta.
inline void mutate(Bits& x) {
    const int D = x.size();
    if (D == 0) return;
    int ones = 0;
    for (char b : x) ones += b ? 1 : 0;
    const double m = (double)ones / D;
    const double r = std::min(std::min(1.0 / D, 2 * m), 2 * (1 - m));
    if (r <= 0) return;
    const double r1 = r / 2 / m, r0 = r / 2 / (1 - m);
    for (int j = 0; j < D; j++)
        if (rng::uniform() < (x[j] ? r1 : r0)) x[j] = !x[j];
}

struct PatternSet {
    std::vector<Bits>   pat;
    std::vector<double> front;
};

// Objetivos de cada patrón respecto de las máscaras de la élite (CalObj en POSMining.m).
inline Matrix patternObjs(const std::vector<Bits>& pats, const std::vector<Words>& masks,
                          const std::vector<int>& lens, bool maximize) {
    Matrix o(pats.size(), 2);
    for (size_t i = 0; i < pats.size(); i++) {
        const Words p = pack(pats[i]);
        const int len = popcount(p);
        int n = 0;
        double sum = 0;
        for (size_t j = 0; j < masks.size(); j++) {
            const bool hit = maximize ? isSubset(masks[j], p) : isSubset(p, masks[j]);
            if (!hit) continue;
            n++;
            sum += maximize ? (double)lens[j] : (double)len / lens[j];
        }
        if (n == 0) { o(i, 0) = 1; o(i, 1) = 1; continue; }
        o(i, 0) = 1.0 - (double)n / masks.size();
        o(i, 1) = maximize ? 1.0 - (sum / n) / len : 1.0 - sum / n;
    }
    return o;
}

// EnvironmentalSelection.m en su variante de patrones.
inline PatternSet selectPatterns(const std::vector<Bits>& pats, const Matrix& objs, int N,
                                 Matrix& outObjs) {
    std::vector<int> uni;
    {
        std::set<Words> seen;
        for (size_t i = 0; i < pats.size(); i++)
            if (seen.insert(pack(pats[i])).second) uni.push_back(i);
    }
    const int n = uni.size();

    // Un patrón vacío con máscara vacía en la élite da un objetivo 0/0. En MATLAB una
    // fila con NaN no es dominada por nadie: se le asigna el frente 1.
    std::vector<double> front(n, std::numeric_limits<double>::infinity());
    std::vector<int> valid;
    for (int i = 0; i < n; i++) {
        if (std::isnan(objs(uni[i], 0)) || std::isnan(objs(uni[i], 1))) front[i] = 1;
        else valid.push_back(i);
    }
    const int nNan = n - valid.size();
    double maxF = nNan > 0 ? 1 : 0;
    if (!valid.empty() && N - nNan > 0) {
        Matrix o(valid.size(), 2);
        for (size_t k = 0; k < valid.size(); k++) o.row(k) = objs.row(uni[valid[k]]);
        auto [fn, mf] = NDSort(o, N - nNan);
        for (size_t k = 0; k < valid.size(); k++) front[valid[k]] = fn[k];
        maxF = std::max(maxF, (double)mf);
    }

    std::vector<bool> next(n, false);
    std::vector<int> last;
    int count = 0;
    for (int i = 0; i < n; i++) {
        if (front[i] <= maxF) { next[i] = true; count++; }
        if (front[i] == maxF) last.push_back(i);
    }
    // La distancia es euclidiana entre patrones binarios (monótona en Hamming).
    std::vector<Words> lw;
    for (int i : last) lw.push_back(pack(pats[uni[i]]));
    const auto del = truncationByDistance((int)last.size(), count - N,
        [&](int a, int b) { return (double)hamming(lw[a], lw[b]); });
    for (size_t k = 0; k < last.size(); k++)
        if (del[k]) next[last[k]] = false;

    PatternSet out;
    std::vector<int> rows;
    for (int i = 0; i < n; i++) {
        if (!next[i]) continue;
        out.pat.push_back(pats[uni[i]]);
        out.front.push_back(front[i]);
        rows.push_back(uni[i]);
    }
    outObjs = selectRows(objs, rows);
    return out;
}

// Mining() de POSMining.m. masks y prev están restringidos a las columnas no nulas.
inline std::vector<Bits> mine(const std::vector<Bits>& masks, const std::vector<Bits>& prev,
                              int K, bool maximize) {
    const int M = masks.size(), N = N_PATTERNS;
    std::vector<Words> mw;
    std::vector<int> lens;
    for (const auto& m : masks) { mw.push_back(pack(m)); lens.push_back(popcount(mw.back())); }

    std::vector<Bits> pats = prev;
    for (int i = 0; i < N; i++) {  // unión / intersección de subconjuntos aleatorios
        const double u = rng::uniform();
        const int k = std::max(1, (int)std::ceil(u * u * M));
        const auto pick = rng::randperm(M, std::min(k, M));
        Bits d(K, maximize ? 0 : 1);
        for (int r : pick)
            for (int j = 0; j < K; j++)
                d[j] = maximize ? (d[j] | masks[r][j]) : (d[j] & masks[r][j]);
        pats.push_back(d);
    }
    for (int j = 0; j < K; j++) {  // todas-menos-una (max) o solo-una (min)
        Bits e(K, maximize ? 1 : 0);
        e[j] = !e[j];
        pats.push_back(e);
    }
    pats.insert(pats.end(), masks.begin(), masks.end());

    Matrix objs;
    PatternSet set = selectPatterns(pats, patternObjs(pats, mw, lens, maximize), N, objs);
    for (int gen = 0; gen < 10; gen++) {
        const auto mp = TournamentSelection(2, 2 * N, set.front);
        std::vector<Bits> off;
        for (int i = 0; i < N; i++) {
            Bits c = crossover(set.pat[mp[2 * i]], set.pat[mp[2 * i + 1]]);
            mutate(c);
            off.push_back(c);
        }
        const Matrix offObjs = patternObjs(off, mw, lens, maximize);
        std::vector<Bits> all = set.pat;
        all.insert(all.end(), off.begin(), off.end());
        const Matrix allObjs = vstack(objs, offObjs);
        set = selectPatterns(all, allObjs, N, objs);
    }
    return set.pat;
}

// POSMining.m: actualiza MaxP/MinP (patrones de ancho D) y devuelve las columnas no nulas.
inline std::vector<int> posMining(const std::vector<Bits>& elite, std::vector<Bits>& MaxP,
                                  std::vector<Bits>& MinP, int D) {
    std::vector<int> nz;
    std::vector<char> active(D, 0);
    for (const auto& m : elite)
        for (int j = 0; j < D; j++) active[j] |= m[j];
    for (int j = 0; j < D; j++)
        if (active[j]) nz.push_back(j);
    const int K = nz.size();
    if (K == 0) return nz;  // élite formada solo por la solución nula

    auto reduce = [&](const std::vector<Bits>& full) {
        std::vector<Bits> r;
        for (const auto& f : full) {
            Bits b(K);
            for (int k = 0; k < K; k++) b[k] = f[nz[k]];
            r.push_back(b);
        }
        return r;
    };
    const std::vector<Bits> masks = reduce(elite);

    auto update = [&](std::vector<Bits>& P, bool maximize) {
        const std::vector<Bits> res = mine(masks, reduce(P), K, maximize);
        std::vector<Bits> out(res.size(), Bits(D, 0));
        for (size_t r = 0; r < res.size(); r++) {
            for (int k = 0; k < K; k++) out[r][nz[k]] = res[r][k];
            // Las columnas hoy inactivas conservan los bits anteriores de la misma fila.
            if (r < P.size())
                for (int j = 0; j < D; j++)
                    if (!active[j]) out[r][j] = P[r][j];
        }
        P = out;
    };
    update(MaxP, true);
    update(MinP, false);
    return nz;
}

struct Offspring {
    Matrix  dec;
    MatrixB mask;
};

// Operator.m. ParentDec/ParentMask: N x D (N padres -> N/2 hijos).
inline Offspring reproduce(const Problem& prob, const Matrix& ParentDec, const MatrixB& ParentMask,
                           const std::vector<Bits>& MaxP, const std::vector<Bits>& MinP,
                           const std::vector<int>& nz, const Population& pop,
                           const AlgoConfig& acfg) {
    const int half = ParentMask.rows() / 2, D = ParentMask.cols(), K = nz.size();

    auto reduce = [&](const std::vector<Bits>& full) {
        std::vector<Words> r;
        for (const auto& f : full) {
            Bits b(K);
            for (int k = 0; k < K; k++) b[k] = f[nz[k]];
            r.push_back(pack(b));
        }
        return r;
    };
    const std::vector<Words> mx = reduce(MaxP), mn = reduce(MinP);
    std::vector<char> useMax(mx.size(), 0), useMin(mn.size(), 0);
    for (size_t i = 0; i < mx.size(); i++)
        for (size_t j = 0; j < mn.size(); j++)
            if (isSubset(mn[j], mx[i])) { useMax[i] = 1; useMin[j] = 1; }
    std::vector<int> okMax, okMin;
    for (size_t i = 0; i < mx.size(); i++) if (useMax[i]) okMax.push_back(i);
    for (size_t j = 0; j < mn.size(); j++) if (useMin[j]) okMin.push_back(j);

    MatrixB mask = MatrixB::Zero(half, D);
    for (int i = 0; i < half; i++) {
        std::vector<int> cols;
        std::vector<int> forced;
        if (!okMax.empty() && !okMin.empty()) {
            const Bits& a = MaxP[okMax[rng::randint(0, (int)okMax.size() - 1)]];
            const Bits& b = MinP[okMin[rng::randint(0, (int)okMin.size() - 1)]];
            for (int j : nz) {
                if (a[j] && !b[j]) cols.push_back(j);
                if (b[j]) forced.push_back(j);
            }
        } else {
            for (int j = 0; j < D; j++) cols.push_back(j);
        }
        Bits p1(cols.size()), p2(cols.size());
        for (size_t k = 0; k < cols.size(); k++) {
            p1[k] = ParentMask(i, cols[k]);
            p2[k] = ParentMask(half + i, cols[k]);
        }
        const Bits c = crossover(p1, p2);
        for (size_t k = 0; k < cols.size(); k++) mask(i, cols[k]) = c[k];
        for (int j : forced) mask(i, j) = true;

        Bits row(D);
        for (int j = 0; j < D; j++) row[j] = mask(i, j);
        mutate(row);
        for (int j = 0; j < D; j++) mask(i, j) = row[j];
    }

    const Matrix dec = gaHalfReal(ParentDec, prob.lower, prob.upper,
                                  acfg.disC, acfg.disM, acfg.proM);

    // Quita hijos repetidos entre sí o ya presentes en la población.
    const Matrix x = applyMask(dec, mask);
    std::set<std::vector<double>> existing;
    for (const auto& s : pop)
        existing.insert(std::vector<double>(s.dec.data(), s.dec.data() + s.dec.size()));
    std::vector<int> keep;
    std::vector<double> row(D);
    for (int i : uniqueRowIndices(x)) {
        for (int j = 0; j < D; j++) row[j] = x(i, j);
        if (!existing.count(row)) keep.push_back(i);
    }
    return {selectRows(dec, keep), selectRows(mask, keep)};
}

// EnvironmentalSelection.m en su variante de población (truncamiento tipo SPEA2).
inline void select(Population& pop, Matrix& Dec, MatrixB& Mask, std::vector<double>& front, int N) {
    const Matrix objs = getObjs(pop);
    auto [fn, maxF] = NDSort(objs, getCons(pop), N);
    std::vector<bool> next(pop.size(), false);
    std::vector<int> last;
    int count = 0;
    for (int i = 0; i < (int)pop.size(); i++) {
        if (fn[i] <= maxF) { next[i] = true; count++; }
        if (fn[i] == maxF) last.push_back(i);
    }
    const auto del = truncationByDistance((int)last.size(), count - N,
        [&](int a, int b) { return (objs.row(last[a]) - objs.row(last[b])).norm(); });
    for (size_t k = 0; k < last.size(); k++)
        if (del[k]) next[last[k]] = false;

    std::vector<int> rows;
    front.clear();
    for (int i = 0; i < (int)pop.size(); i++)
        if (next[i]) { rows.push_back(i); front.push_back(fn[i]); }
    pop  = subset(pop, rows);
    Dec  = selectRows(Dec, rows);
    Mask = selectRows(Mask, rows);
}

}  // namespace pmmoea

inline Population PMMOEA(Problem& prob, bool verbose = false,
                         const AlgoConfig& acfg = AlgoConfig{}) {
    using namespace pmmoea;
    const int N = prob.N, D = prob.D;

    Matrix Dec = rng::unifrndBounded(N, prob.lower, prob.upper);
    MatrixB Mask = MatrixB::Zero(N, D);
    for (int i = 0; i < N; i++) {
        const double u = rng::uniform();
        const int k = std::min(D, std::max(1, (int)std::ceil(u * u * D)));
        for (int j : rng::randperm(D, k)) Mask(i, j) = true;
    }
    Population Pop = prob.Evaluation(applyMask(Dec, Mask));
    std::vector<double> front;
    select(Pop, Dec, Mask, front, N);

    std::vector<Bits> MaxP(N_PATTERNS, Bits(D, 0));
    std::vector<Bits> MinP = MaxP;
    prob.LogInitial(Pop);

    int gen = 0, empty = 0;
    while (prob.NotTerminated(Pop)) {
        std::vector<Bits> elite;
        for (size_t i = 0; i < Pop.size(); i++) {
            if (front[i] != 1) continue;
            Bits m(D);
            for (int j = 0; j < D; j++) m[j] = Pop[i].dec(j) != 0.0;
            elite.push_back(m);
        }
        const std::vector<int> nz = posMining(elite, MaxP, MinP, D);

        const auto mp = TournamentSelection(2, N, front);
        const pmmoea::Offspring off = reproduce(prob, selectRows(Dec, mp), selectRows(Mask, mp),
                                                MaxP, MinP, nz, Pop, acfg);
        // El original no avanza FE si no hay hijos nuevos y podría no terminar nunca.
        empty = off.dec.rows() > 0 ? 0 : empty + 1;
        if (empty >= 1000) {
            std::cerr << "PM-MOEA: 1000 generaciones sin hijos nuevos; se detiene en FE=" << prob.FE << "\n";
            break;
        }
        if (off.dec.rows() > 0) {
            Pop = concat(Pop, prob.Evaluation(applyMask(off.dec, off.mask)));
            Dec  = vstack(Dec, off.dec);
            Mask = vstack(Mask, off.mask);
            select(Pop, Dec, Mask, front, N);
        }

        if (verbose)
            std::cout << "FE=" << prob.FE << " popSize=" << Pop.size()
                      << " nonzeroVars=" << nz.size() << "\n";
        prob.LogGeneration(++gen, Pop);
    }
    return Pop;
}
