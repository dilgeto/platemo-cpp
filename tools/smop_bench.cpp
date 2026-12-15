/*
 * Banco de fidelidad: ejecuta un algoritmo sobre SMOP1-8 (definiciones de PlatEMO,
 * M=2, theta=0.1) y reporta IGD, para comparar los ports C++ con los originales.
 * Configuración: N=100, maxFE=100*D, hiperparámetros por defecto.
 *
 * Uso:    ./smop_bench <ALGO> <k:1-8> <D> <semilla>
 * Stdout: RES,<algo>,<k>,<D>,<semilla>,<IGD>,<fracción de ceros>,<FE>,<evals>,<segundos>
 */
#include "../include/core/Problem.hpp"
#include "../include/algorithms/moeackf/MOEACKF.hpp"
#include "../include/algorithms/snsgaii/SNSGAII.hpp"
#include "../include/algorithms/pmmoea/PMMOEA.hpp"
#include "../include/algorithms/secso/SECSO.hpp"
#include "../include/algorithms/slmea/SLMEA.hpp"
#include "../include/algorithms/tssparseea/TSSparseEA.hpp"
#include "../include/algorithms/dkca/DKCA.hpp"
#include "../include/algorithms/sparseea2/SparseEA2.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <string>

class SMOP : public Problem {
public:
    int k;
    SMOP(int k_, int D_) : k(k_) { D = D_; }

    void Setting() override {
        M = 2;
        lower = Vector::Constant(D, -1.0);
        upper = Vector::Constant(D, 2.0);
        lower(0) = 0.0;
        upper(0) = 1.0;
        encoding.assign(D, 1);
    }

    Population Initialization(int n = -1) override {
        if (n < 0) n = N;
        return Evaluation(rng::unifrndBounded(n, lower, upper));
    }

    Matrix CalObj(const Matrix& dec) override {
        const double PI = std::acos(-1.0);
        const int K = static_cast<int>(std::ceil(0.1 * (D - 1)));
        auto g1 = [](double x, double t) { return (x - t) * (x - t); };
        auto g2 = [&](double x, double t) {
            const double s = std::sin(2 * PI * (x - t));
            return 2 * (x - t) * (x - t) + s * s;
        };
        auto g3 = [](double x, double t) {
            return 4 - (x - t) - 4 / std::exp(100 * (x - t) * (x - t));
        };
        Matrix obj(dec.rows(), 2);
        for (int i = 0; i < dec.rows(); i++) {
            auto x = [&](int j) { return dec(i, j); };  // base 0; x(0) es la posición
            double g = 0;
            switch (k) {
            case 1:
                for (int j = 1; j <= K; j++) g += g1(x(j), PI / 3);
                for (int j = K + 1; j < D; j++) g += g2(x(j), 0);
                break;
            case 2:
                for (int j = 1; j <= K; j++) g += g2(x(j), PI / 3);
                for (int j = K + 1; j < D; j++) g += g3(x(j), 0);
                break;
            case 3:
                for (int j = 1; j <= K; j++) g += g1(x(j), PI / 3);
                for (int b = K + 1; b < D; b += 10) {
                    double s = 0;
                    for (int j = b; j < std::min(b + 10, D); j++) s += g1(x(j), 0);
                    if (50 - s < 50) g += 50 - s;
                }
                break;
            case 4: {
                std::vector<double> v;
                for (int j = 1; j < D; j++) v.push_back(g3(x(j), 0));
                std::sort(v.begin(), v.end());
                for (int j = 0; j < D - 1 - K; j++) g += v[j];
                break;
            }
            case 5: {
                int nz = 0;
                for (int j = 1; j < D; j++) {
                    g += g1(x(j), PI / 3) * g2(x(j), 0);
                    nz += x(j) != 0.0;
                }
                g += std::abs(K - nz);
                break;
            }
            case 6: {
                const int n = D - 1;
                std::vector<std::pair<double, int>> v;
                for (int j = 0; j < n; j++) {
                    const double t = static_cast<double>(j) / (n - 1);
                    const double z = x(j + 1) - PI / 3;
                    const double s = std::sin(6 * PI * z);
                    v.push_back({z * z + t * s * s, j});
                }
                std::stable_sort(v.begin(), v.end(),
                    [](const auto& a, const auto& b) { return a.first < b.first; });
                for (int r = 0; r < n; r++)
                    if (r < K || x(v[r].second + 1) != 0.0) g += v[r].first;
                break;
            }
            case 7:
                for (int j = 1; j <= K; j++) g += g2(x(j), PI / 3);
                for (int j = K + 1; j < D; j++)
                    g += g2(x(j), x(j + 1 < D ? j + 1 : K + 1) * 0.9);
                break;
            case 8:
                for (int j = 1; j <= K; j++) {
                    double t = std::fmod(x(j + 1) + PI, 2.0);
                    if (t < 0) t += 2.0;
                    g += g3(x(j), t);
                }
                for (int j = K + 1; j < D - 1; j++) g += g3(x(j), x(j + 1) * 0.9);
                break;
            }
            const double h = 1 + g / (D - 1);
            const double p = x(0);
            if (k <= 3) {
                obj(i, 0) = h * p;
                obj(i, 1) = h * (1 - p);
            } else if (k <= 6) {
                obj(i, 0) = h * (1 - std::cos(p * PI / 2));
                obj(i, 1) = h * (1 - std::sin(p * PI / 2));
            } else {
                obj(i, 0) = h * std::cos(p * PI / 2);
                obj(i, 1) = h * std::sin(p * PI / 2);
            }
        }
        return obj;
    }

    // Puntos del frente óptimo, como GetOptimum(10000) de PlatEMO.
    Matrix GetOptimum(int n) override {
        Matrix R(n, 2);
        for (int i = 0; i < n; i++) {
            double a = static_cast<double>(i) / (n - 1), b = 1 - a;
            a = std::max(a, 1e-6);
            b = std::max(b, 1e-6);
            if (k >= 4 && k <= 6) {
                const double t = b / a;
                const double c = (t * t - t + std::sqrt(2 * t)) / (t * t + 1);
                const double p = std::acos(c) * 2 / std::acos(-1.0);
                R(i, 0) = 1 - std::cos(p * std::acos(-1.0) / 2);
                R(i, 1) = 1 - std::sin(p * std::acos(-1.0) / 2);
            } else if (k >= 7) {
                const double s = std::sqrt(a * a + b * b);
                R(i, 0) = a / s;
                R(i, 1) = b / s;
            } else {
                R(i, 0) = a;
                R(i, 1) = b;
            }
        }
        return R;
    }
};

int main(int argc, char** argv) {
    if (argc < 5) {
        std::fprintf(stderr, "Uso: %s <ALGO> <k:1-8> <D> <semilla>\n", argv[0]);
        return 1;
    }
    const std::string algo = argv[1];
    const int k = std::stoi(argv[2]), D = std::stoi(argv[3]);
    const unsigned seed = std::stoul(argv[4]);
    rng::seed(seed);

    SMOP prob(k, D);
    prob.N = 100;
    prob.maxFE = 100 * D;
    prob.init();

    const auto t0 = std::chrono::steady_clock::now();
    Population pop;
    if      (algo == "MOEACKF")    pop = MOEACKF(prob);
    else if (algo == "SNSGAII")    pop = SNSGAII(prob);
    else if (algo == "PMMOEA")     pop = PMMOEA(prob);
    else if (algo == "SECSO")      pop = SECSO(prob);
    else if (algo == "SLMEA")      pop = SLMEA(prob);
    else if (algo == "TSSPARSEEA") pop = TSSPARSEEA(prob);
    else if (algo == "DKCA")       pop = DKCA(prob);
    else if (algo == "SPARSEEA2")  pop = SPARSEEA2(prob);
    else { std::fprintf(stderr, "Algoritmo desconocido: %s\n", algo.c_str()); return 1; }
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    // IGD: distancia media de cada punto óptimo al más cercano del primer frente.
    const Population best = getBest(pop);
    const Matrix objs = getObjs(best);
    double igd = 0;
    for (int i = 0; i < prob.optimum.rows(); i++)
        igd += (objs.rowwise() - prob.optimum.row(i)).rowwise().norm().minCoeff();
    igd /= prob.optimum.rows();

    long zeros = 0;
    for (const auto& s : pop) zeros += (s.dec.array() == 0.0).count();

    std::printf("RES,%s,%d,%d,%u,%.5f,%.4f,%d,%d,%.1f\n", algo.c_str(), k, D, seed, igd,
                static_cast<double>(zeros) / (pop.size() * D), prob.FE, prob.evalCount, secs);
    return 0;
}
