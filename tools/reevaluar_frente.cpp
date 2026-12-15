// reevaluar_frente: corre un algoritmo sobre SparseSNN (mismos argumentos que platemo_cpp,
// p. ej. el comando "To reproduce" de los logs de la búsqueda) y re-evalúa su frente final
// con otras semillas del codificador y del desempate, en entrenamiento y en prueba.
//
// Sirve para separar aprendizaje de suerte: cuando las neuronas de salida empatan, la clase
// se sortea, y el algoritmo tiende a quedarse con las redes a las que el sorteo favoreció.
//
// Uso: reevaluar_frente --algo SLMEA --dataset 9 --nhidden 20 --maxfe 10000 --encoder ttfs \
//          --wscale 2.5 --disC 74.6 ... [--k 5]     (--k: semillas de re-evaluación)
#include <cstdio>
#include <iostream>
#include <map>
#include <random>
#include <string>

#include "algorithms/dkca/DKCA.hpp"
#include "algorithms/sparseea2/SparseEA2.hpp"
#include "algorithms/moeackf/MOEACKF.hpp"
#include "algorithms/pmmoea/PMMOEA.hpp"
#include "algorithms/secso/SECSO.hpp"
#include "algorithms/slmea/SLMEA.hpp"
#include "algorithms/snsgaii/SNSGAII.hpp"
#include "algorithms/tssparseea/TSSparseEA.hpp"
#include "metrics/HV.hpp"
#include "problems/SparseSNN.hpp"
#include "utils/NDSort.hpp"

int main(int argc, char** argv) {
    std::map<std::string, std::string> a;
    for (int i = 1; i + 1 < argc; i += 2) a[argv[i]] = argv[i + 1];
    auto num = [&](const char* k, double d) { return a.count(k) ? std::stod(a[k]) : d; };
    auto str = [&](const char* k, const char* d) { return a.count(k) ? a[k] : std::string(d); };

    const std::string algo = str("--algo", "SNSGAII");
    const unsigned seed = (unsigned)num("--seed", 1);
    const int K = (int)num("--k", 5);

    AlgoConfig ac;
    ac.disC = num("--disC", ac.disC);   ac.disM = num("--disM", ac.disM);   ac.proM = num("--proM", ac.proM);
    ac.disSM = num("--disSM", ac.disSM); ac.proSM = num("--proSM", ac.proSM);
    ac.sLower = num("--sLower", ac.sLower); ac.sUpper = num("--sUpper", ac.sUpper);

    rng::seed(seed);
    SparseSNN p((int)num("--dataset", 1), (int)num("--nhidden", 20), str("--datapath", "data"));
    p.N = (int)num("--popsize", 100);
    p.maxFE = (int)num("--maxfe", 10000);
    p.simSeed = seed;
    p.wScale = num("--wscale", 1.0);
    p.dt = num("--dt", 1.0);
    p.encoding_duration = num("--encoding-duration", 75.0);
    p.evaluation_duration = num("--eval-duration", 150.0);
    p.max_rate = num("--max-rate", p.max_rate);
    p.refractory_period = num("--refractory-period", p.refractory_period);
    p.twoOutputBinary = (int)num("--binary-outputs", 2) == 2;
    const bool ttfs = str("--encoder", "poisson") == "ttfs";
    p.encoderType = ttfs ? EncoderType::TTFS : EncoderType::POISSON;
    p.init();

    Population pop = algo == "SLMEA" ? SLMEA(p, false, ac)
                   : algo == "SECSO" ? SECSO(p, false, ac)
                   : algo == "MOEACKF" ? MOEACKF(p, false, ac)
                   : algo == "PMMOEA" ? PMMOEA(p, false, ac)
                   : algo == "TSSPARSEEA" ? TSSPARSEEA(p, false, ac)
                   : algo == "DKCA" ? DKCA(p, false, ac)
                   : algo == "SPARSEEA2" ? SPARSEEA2(p, false, ac)
                                      : SNSGAII(p, false, ac);
    Population front = getBest(pop);

    SeededPoissonEncoder* enc = nullptr;
    auto [net, sim] = p.makeNetSim(&enc);
    auto evaluate = [&](const Solution& sol, const auto& data, double& ties) {
        std::vector<double> w(p.D);
        for (int j = 0; j < p.D; j++) w[j] = sol.dec(j) * p.wScale;
        sim->setWeights(w);
        double wrong = 0; long tied = 0, n = 0;
        for (int k = 0; k < K; k++) {
            if (enc) enc->seed(1000 + k);
            std::mt19937 g(5000 + k);
            for (const auto& [input, label] : data) {
                const auto r = sim->simulateEncoded(input);
                size_t mx = 0;
                for (const auto& o : r.output_spike_times) mx = std::max(mx, o.size());
                int cand = 0;
                for (const auto& o : r.output_spike_times) cand += o.size() == mx;
                tied += cand > 1;
                wrong += predictClassSeeded(r.output_spike_times, g) != label;
                n++;
            }
        }
        ties = 100.0 * tied / n;
        return wrong / n;
    };
    auto majority = [](const auto& d) {
        std::map<int, int> c;
        for (const auto& x : d) c[x.second]++;
        int m = 0;
        for (const auto& [k, v] : c) m = std::max(m, v);
        return 1.0 - double(m) / d.size();
    };

    std::printf("%s ds%d %s | muestras: entrenamiento=%zu prueba=%zu | error de la clase mayoritaria: "
                "entrenamiento=%.3f prueba=%.3f\n", algo.c_str(), (int)num("--dataset", 1),
                ttfs ? "ttfs" : "poisson", p.trainDataset.size(), p.testDataset.size(),
                majority(p.trainDataset), majority(p.testDataset));
    std::printf("  %-14s %-22s %-22s %-8s\n", "pesos activos", "error entrenamiento", "error prueba", "empates");
    std::printf("  %-14s %-22s %-22s %-8s\n", "", "(reportado -> re-eval.)", "(re-evaluado)", "(prueba)");
    Population honest = front;
    double tieSum = 0, bestTest = 1;
    for (size_t i = 0; i < honest.size(); i++) {
        double tr = 0, te = 0;
        honest[i].obj(1) = evaluate(honest[i], p.trainDataset, tr);
        const double err = evaluate(honest[i], p.testDataset, te);
        tieSum += te; bestTest = std::min(bestTest, err);
        std::printf("  %-14.0f %.3f -> %.3f          %.3f                  %3.0f%%\n",
                    front[i].obj(0) * p.D, front[i].obj(1), honest[i].obj(1), err, te);
    }
    std::printf("HV del frente: reportado=%.4f  re-evaluado=%.4f  (diferencia %+.4f) | mejor error de prueba=%.3f | "
                "empates en prueba (promedio)=%.0f%%\n", HV(front, p.optimum), HV(honest, p.optimum),
                HV(honest, p.optimum) - HV(front, p.optimum), bestTest, tieSum / honest.size());
}
