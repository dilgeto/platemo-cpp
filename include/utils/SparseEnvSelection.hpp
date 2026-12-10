#pragma once
#include "../core/Solution.hpp"
#include "NDSort.hpp"
#include "CrowdingDistance.hpp"
#include "MatrixUtils.hpp"
#include "TournamentSelection.hpp"
#include <algorithm>
#include <vector>

struct SparseSelection {
    Population pop;
    Matrix     dec;    // vacía si no se entregó Dec
    MatrixB    mask;
    std::vector<double> frontNo;
    std::vector<double> crowd;
};

// Selección ambiental común de TS-SparseEA, SLMEA y DKCA:
// elimina objetivos repetidos, ordena por frentes y corta el último por crowding.
// Puede devolver menos de N soluciones si hay pocas distintas.
// Dec puede ser una matriz sin filas (población reducida de DKCA).
// decFallback: si todos los objetivos son iguales, deduplica por decisiones (TS-SparseEA).
inline SparseSelection sparseEnvSelection(const Population& pop, const Matrix& Dec,
                                          const MatrixB& Mask, int N,
                                          bool decFallback = false) {
    std::vector<int> uni = uniqueRowIndices(getObjs(pop));
    if (decFallback && uni.size() == 1) uni = uniqueRowIndices(getDecs(pop));

    const Population p2 = subset(pop, uni);
    N = std::min(N, (int)p2.size());
    const Matrix objs = getObjs(p2);

    auto [FrontNo, MaxFNo] = NDSort(objs, getCons(p2), N);
    const std::vector<double> crowd = CrowdingDistance(objs, FrontNo);

    std::vector<bool> next(p2.size(), false);
    std::vector<int> last;
    int taken = 0;
    for (int i = 0; i < (int)p2.size(); i++) {
        if (FrontNo[i] < MaxFNo)       { next[i] = true; taken++; }
        else if (FrontNo[i] == MaxFNo) last.push_back(i);
    }
    std::stable_sort(last.begin(), last.end(), [&](int a, int b) { return crowd[a] > crowd[b]; });
    for (int k = 0; k < N - taken && k < (int)last.size(); k++) next[last[k]] = true;

    SparseSelection out;
    std::vector<int> rows;
    for (int i = 0; i < (int)p2.size(); i++) {
        if (!next[i]) continue;
        out.pop.push_back(p2[i]);
        out.frontNo.push_back(FrontNo[i]);
        out.crowd.push_back(crowd[i]);
        rows.push_back(uni[i]);
    }
    if (Dec.rows() > 0) out.dec = selectRows(Dec, rows);
    out.mask = selectRows(Mask, rows);
    return out;
}

// Torneo binario con criterios (frente, -crowding), como en los originales.
inline std::vector<int> matingByCrowding(int n, const std::vector<double>& frontNo,
                                         const std::vector<double>& crowd) {
    std::vector<double> neg(crowd.size());
    for (size_t i = 0; i < crowd.size(); i++) neg[i] = -crowd[i];
    return TournamentSelection(2, n, frontNo, neg);
}
