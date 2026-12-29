// confusion_guardado: para la mejor red de cada frente guardado (*_front.csv, menor error de
// entrenamiento guardado; empate -> menor complejidad) calcula la matriz de confusión en
// entrenamiento y en prueba, con K semillas de codificación/desempate. Las muestras donde ninguna
// salida dispara (SIN) o donde empatan varias salidas con el máximo de spikes (EMP) se cuentan
// aparte; las empatadas se resuelven al azar como en el decodificador, y esa predicción se suma
// también a las columnas de clase.
//
// Uso: confusion_guardado --dataset 7 --nhidden 40 --wscale 35.7 --encoder ttfs [--k 3]
//          [--datapath data] [--max-rate .. --refractory-period ..] frente1_front.csv ...
// Salida (TSV, formato largo): archivo, partición, clase_verdadera, n, SIN, EMP, pred_0 .. pred_{C-1}
#include <cstdio>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "utils/Random.hpp"
#include "problems/SparseSNN.hpp"

int main(int argc, char** argv) {
    std::map<std::string, std::string> a;
    std::vector<std::string> files;
    for (int i = 1; i < argc;) {
        if (std::string(argv[i]).rfind("--", 0) == 0 && i + 1 < argc) { a[argv[i]] = argv[i + 1]; i += 2; }
        else files.push_back(argv[i++]);
    }
    auto num = [&](const char* k, double d) { return a.count(k) ? std::stod(a[k]) : d; };
    auto str = [&](const char* k, const char* d) { return a.count(k) ? a[k] : std::string(d); };
    const int K = (int)num("--k", 3);

    SparseSNN p((int)num("--dataset", 1), (int)num("--nhidden", 20), str("--datapath", "data"));
    p.wScale = num("--wscale", 1.0);
    p.dt = num("--dt", 1.0);
    p.encoding_duration = num("--encoding-duration", 75.0);
    p.evaluation_duration = num("--eval-duration", 150.0);
    p.max_rate = num("--max-rate", p.max_rate);
    p.refractory_period = num("--refractory-period", p.refractory_period);
    p.twoOutputBinary = (int)num("--binary-outputs", 2) == 2;
    p.encoderType = str("--encoder", "poisson") == "ttfs" ? EncoderType::TTFS : EncoderType::POISSON;
    p.init();
    const int C = p.nOutputs;

    SeededPoissonEncoder* enc = nullptr;
    auto [net, sim] = p.makeNetSim(&enc);

    auto confusion = [&](const std::vector<double>& dec, const auto& data) {
        std::vector<double> w(p.D);
        for (int j = 0; j < p.D; j++) w[j] = dec[j] * p.wScale;
        sim->setWeights(w);
        // fila = clase verdadera; columnas: SIN, EMP, pred_0..pred_{C-1}
        std::vector<std::vector<long>> m(C, std::vector<long>(C + 2, 0));
        for (int k = 0; k < K; k++) {
            if (enc) enc->seed(1000 + k);
            std::mt19937 g(5000 + k);
            for (const auto& [input, label] : data) {
                const auto r = sim->simulateEncoded(input);
                size_t mx = 0;
                for (const auto& o : r.output_spike_times) mx = std::max(mx, o.size());
                int cand = 0;
                for (const auto& o : r.output_spike_times) cand += o.size() == mx;
                if (mx == 0) m[label][0]++; else if (cand > 1) m[label][1]++;
                m[label][2 + predictClassSeeded(r.output_spike_times, g)]++;
            }
        }
        return m;
    };

    std::printf("archivo\tparticion\tclase\tn\tSIN\tEMP");
    for (int c = 0; c < C; c++) std::printf("\tpred_%d", c);
    std::printf("\n");
    for (const auto& file : files) {
        std::ifstream f(file);
        std::string line;
        std::getline(f, line);
        double bestErr = 2, bestF1 = 2;
        std::vector<double> best;
        while (std::getline(f, line)) {
            std::stringstream ss(line);
            std::string tok;
            std::vector<double> v;
            while (std::getline(ss, tok, ',')) v.push_back(std::stod(tok));
            if (v.size() < 3) continue;
            if (v[1] < bestErr || (v[1] == bestErr && v[0] < bestF1)) {
                bestErr = v[1]; bestF1 = v[0]; best.assign(v.begin() + 2, v.end());
            }
        }
        if ((int)best.size() != p.D) {
            std::fprintf(stderr, "%s: %zu pesos, se esperaban D=%d\n", file.c_str(), best.size(), p.D);
            continue;
        }
        for (int part = 0; part < 2; part++) {
            const auto m = part == 0 ? confusion(best, p.trainDataset) : confusion(best, p.testDataset);
            for (int c = 0; c < C; c++) {
                long n = 0;
                for (int j = 2; j < C + 2; j++) n += m[c][j];
                std::printf("%s\t%s\t%d\t%ld\t%ld\t%ld", file.c_str(), part == 0 ? "train" : "test", c, n / 1, m[c][0], m[c][1]);
                for (int j = 0; j < C; j++) std::printf("\t%ld", m[c][2 + j]);
                std::printf("\n");
            }
        }
        std::fflush(stdout);
    }
}
