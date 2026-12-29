// reevaluar_guardado: lee frentes ya guardados (*_front.csv, con los pesos) y los re-evalúa sin
// volver a correr el algoritmo. De todo el frente calcula el HV guardado, el re-evaluado en
// entrenamiento y el re-evaluado en prueba. De la mejor red (menor error de entrenamiento
// re-evaluado) mide su error de prueba y cuántas muestras quedan sin ninguna salida disparada,
// cuántas empatan con al menos un spike y cuántas tienen ganador único.
//
// Uso: reevaluar_guardado --dataset 8 --nhidden 40 --wscale 15.96 --encoder ttfs [--k 5]
//          [--dt 1 --encoding-duration 75 --eval-duration 150 --max-rate .. --refractory-period ..]
//          frente1_front.csv frente2_front.csv ...
// Salida: una línea TSV por archivo (la cabecera va primero).
#include <cstdio>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "utils/Random.hpp"
#include "utils/NDSort.hpp"
#include "metrics/HV.hpp"
#include "problems/SparseSNN.hpp"

struct Stats { double wrong = 0, none = 0, tie = 0, uniq = 0, uniqWrong = 0; long n = 0; };

int main(int argc, char** argv) {
    std::map<std::string, std::string> a;
    std::vector<std::string> files;
    for (int i = 1; i < argc;) {
        if (std::string(argv[i]).rfind("--", 0) == 0 && i + 1 < argc) { a[argv[i]] = argv[i + 1]; i += 2; }
        else files.push_back(argv[i++]);
    }
    auto num = [&](const char* k, double d) { return a.count(k) ? std::stod(a[k]) : d; };
    auto str = [&](const char* k, const char* d) { return a.count(k) ? a[k] : std::string(d); };
    const int K = (int)num("--k", 5);

    SparseSNN p((int)num("--dataset", 1), (int)num("--nhidden", 20), str("--datapath", "data"));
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

    SeededPoissonEncoder* enc = nullptr;
    auto [net, sim] = p.makeNetSim(&enc);

    auto evaluate = [&](const std::vector<double>& dec, const auto& data) {
        std::vector<double> w(p.D);
        for (int j = 0; j < p.D; j++) w[j] = dec[j] * p.wScale;
        sim->setWeights(w);
        Stats s;
        for (int k = 0; k < K; k++) {
            if (enc) enc->seed(1000 + k);
            std::mt19937 g(5000 + k);
            for (const auto& [input, label] : data) {
                const auto r = sim->simulateEncoded(input);
                size_t mx = 0;
                for (const auto& o : r.output_spike_times) mx = std::max(mx, o.size());
                int cand = 0;
                for (const auto& o : r.output_spike_times) cand += o.size() == mx;
                const bool bad = predictClassSeeded(r.output_spike_times, g) != label;
                s.wrong += bad;
                if (mx == 0) s.none++;
                else if (cand > 1) s.tie++;
                else { s.uniq++; s.uniqWrong += bad; }
                s.n++;
            }
        }
        return s;
    };

    std::printf("archivo\tD\tn_soluciones\thv_guardado\thv_reeval_entren\thv_reeval_prueba"
                "\tmejor_err_entren_guardado\tmejor_err_entren_reeval\terr_prueba_de_esa_red\tcomplejidad_de_esa_red"
                "\tsin_spikes_entren_pct\tempate_entren_pct\tunico_entren_pct\terr_entre_los_unicos_entren"
                "\tsin_spikes_prueba_pct\tempate_prueba_pct\tunico_prueba_pct\n");
    for (const auto& file : files) {
        std::ifstream f(file);
        std::string line;
        std::getline(f, line);                       // cabecera
        std::vector<double> f1s, f2s;
        std::vector<std::vector<double>> decs;
        while (std::getline(f, line)) {
            std::stringstream ss(line);
            std::string tok;
            std::vector<double> v;
            while (std::getline(ss, tok, ',')) v.push_back(std::stod(tok));
            if (v.size() < 3) continue;
            f1s.push_back(v[0]); f2s.push_back(v[1]);
            decs.emplace_back(v.begin() + 2, v.end());
        }
        if (decs.empty() || (int)decs[0].size() != p.D) {
            std::fprintf(stderr, "%s: %zu pesos, se esperaban D=%d (revisar --dataset/--nhidden)\n",
                         file.c_str(), decs.empty() ? 0 : decs[0].size(), p.D);
            continue;
        }
        // Frente guardado, frente re-evaluado en entrenamiento y frente re-evaluado en prueba.
        Population saved, reTr, reTe;
        std::vector<Stats> tr, te;
        for (size_t i = 0; i < decs.size(); i++) {
            tr.push_back(evaluate(decs[i], p.trainDataset));
            te.push_back(evaluate(decs[i], p.testDataset));
            auto mk = [&](double e) {
                Solution s;
                s.dec = Eigen::Map<const Eigen::VectorXd>(decs[i].data(), decs[i].size());
                s.obj.resize(2); s.obj << f1s[i], e;
                return s;
            };
            saved.push_back(mk(f2s[i]));
            reTr.push_back(mk(tr[i].wrong / tr[i].n));
            reTe.push_back(mk(te[i].wrong / te[i].n));
        }
        // "Mejor red" = menor error de entrenamiento re-evaluado (sin mirar prueba).
        size_t b = 0;
        for (size_t i = 1; i < decs.size(); i++)
            if (reTr[i].obj(1) < reTr[b].obj(1)) b = i;
        const Stats &sb = tr[b], &tb = te[b];
        auto pct = [](double x, long n) { return 100.0 * x / n; };
        std::printf("%s\t%d\t%zu\t%.6f\t%.6f\t%.6f\t%.4f\t%.4f\t%.4f\t%.4f\t%.1f\t%.1f\t%.1f\t%.4f\t%.1f\t%.1f\t%.1f\n",
                    file.c_str(), p.D, decs.size(), HV(saved, p.optimum), HV(reTr, p.optimum), HV(reTe, p.optimum),
                    saved[b].obj(1), reTr[b].obj(1), reTe[b].obj(1), f1s[b],
                    pct(sb.none, sb.n), pct(sb.tie, sb.n), pct(sb.uniq, sb.n),
                    sb.uniq ? sb.uniqWrong / sb.uniq : -1.0,
                    pct(tb.none, tb.n), pct(tb.tie, tb.n), pct(tb.uniq, tb.n));
        std::fflush(stdout);
    }
}
