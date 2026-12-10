#pragma once
#include <algorithm>
#include <utility>
#include <vector>

// Truncamiento tipo SPEA2 (función Truncation de PM-MOEA y S-ECSO):
// elimina K puntos, uno a uno, escogiendo el que tenga la lista ordenada de
// distancias a los demás lexicográficamente menor (empate: el de menor índice).
//
// La lista de cada punto se guarda comprimida como pares (distancia, repeticiones).
// El resultado es el mismo que reordenar en cada paso, pero es mucho más rápido
// cuando hay muchas distancias repetidas (máscaras binarias en PM-MOEA).
//
// n: número de puntos. K: cuántos eliminar. dist(i,j): distancia simétrica.
// Retorna: vector de n bool, true = eliminado.
template <typename Dist>
std::vector<bool> truncationByDistance(int n, int K, Dist dist) {
    std::vector<bool> del(n, false);
    if (K <= 0) return del;
    K = std::min(K, n);

    using Profile = std::vector<std::pair<double, int>>;
    std::vector<Profile> prof(n);
    std::vector<double> row;
    for (int i = 0; i < n; i++) {
        row.clear();
        for (int j = 0; j < n; j++)
            if (j != i) row.push_back(dist(i, j));
        std::sort(row.begin(), row.end());
        for (double d : row) {
            if (!prof[i].empty() && prof[i].back().first == d) prof[i].back().second++;
            else prof[i].push_back({d, 1});
        }
    }

    auto smaller = [](const Profile& a, const Profile& b) {
        const size_t m = std::min(a.size(), b.size());
        for (size_t k = 0; k < m; k++) {
            if (a[k].first != b[k].first) return a[k].first < b[k].first;
            // Misma distancia: quien la repite más veces tiene el siguiente elemento menor.
            if (a[k].second != b[k].second) return a[k].second > b[k].second;
        }
        return false;
    };

    for (int removed = 0; removed < K; removed++) {
        int best = -1;
        for (int i = 0; i < n; i++)
            if (!del[i] && (best < 0 || smaller(prof[i], prof[best]))) best = i;
        del[best] = true;
        for (int i = 0; i < n; i++) {
            if (del[i]) continue;
            const double d = dist(i, best);
            auto it = std::lower_bound(prof[i].begin(), prof[i].end(), d,
                [](const std::pair<double, int>& p, double v) { return p.first < v; });
            if (it != prof[i].end() && it->first == d && --it->second == 0) prof[i].erase(it);
        }
    }
    return del;
}
