#pragma once
#include "../core/Solution.hpp"
#include <map>
#include <vector>

// Utilidades de matrices compartidas por los algoritmos con representación Dec + Mask.

// Concatena por filas (equivalente a [A;B]). Una matriz sin filas se ignora.
template <typename M>
inline M vstack(const M& A, const M& B) {
    if (A.rows() == 0) return B;
    if (B.rows() == 0) return A;
    M R(A.rows() + B.rows(), A.cols());
    R.topRows(A.rows())    = A;
    R.bottomRows(B.rows()) = B;
    return R;
}

// Selecciona filas por índice (equivalente a A(idx,:)).
template <typename M>
inline M selectRows(const M& A, const std::vector<int>& idx) {
    M R(idx.size(), A.cols());
    for (int i = 0; i < (int)idx.size(); i++) R.row(i) = A.row(idx[i]);
    return R;
}

// Dec .* Mask
inline Matrix applyMask(const Matrix& Dec, const MatrixB& Mask) {
    return Dec.array() * Mask.array().cast<double>();
}

// Índices de las filas únicas, ordenados lexicográficamente por fila y conservando
// la primera aparición (equivalente a [~,uni] = unique(A,'rows') de MATLAB).
inline std::vector<int> uniqueRowIndices(const Matrix& A) {
    std::map<std::vector<double>, int> seen;
    std::vector<double> row(A.cols());
    for (int i = 0; i < A.rows(); i++) {
        for (int j = 0; j < A.cols(); j++) row[j] = A(i, j);
        seen.emplace(row, i);
    }
    std::vector<int> idx;
    idx.reserve(seen.size());
    for (const auto& kv : seen) idx.push_back(kv.second);
    return idx;
}
