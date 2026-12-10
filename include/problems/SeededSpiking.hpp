#pragma once
#include "encoding/encoder.hpp"
#include <algorithm>
#include <cstdint>
#include <random>
#include <vector>

// Aleatoriedad reproducible para SparseSNN, sin modificar snn-simulator.
// El PoissonEncoder y el ClassificationDecoder del simulador se siembran con
// random_device, así que --seed no controlaba las evaluaciones. Aquí están las
// mismas reglas con generadores que SparseSNN siembra antes de cada solución.

// Mezcla (splitmix64) la semilla de la corrida con un índice de evaluación.
inline std::uint32_t mixSeed(std::uint64_t seed, std::uint64_t index) {
    std::uint64_t z = seed * 0x9E3779B97F4A7C15ULL + index + 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return static_cast<std::uint32_t>(z ^ (z >> 31));
}

// Misma lógica que PoissonEncoder::encode de snn-simulator.
// Si cambia el codificador del simulador, hay que reflejarlo aquí.
class SeededPoissonEncoder : public Encoder {
public:
    SeededPoissonEncoder(double maxRate, bool useRefractory, double refractoryPeriod)
        : max_rate(maxRate), use_refractory(useRefractory),
          refractory_period(refractoryPeriod) {}

    void seed(std::uint32_t s) { gen.seed(s); }

    std::vector<double> encode(double value, double duration, double dt) const override {
        if (!isValid(value)) return {};
        std::vector<double> spikes;
        const double prob = (value * max_rate / 1000.0) * dt;
        std::uniform_real_distribution<> dis(0.0, 1.0);
        double last = -refractory_period - 1.0;
        for (double t = 0; t < duration; t += dt) {
            if (use_refractory && (t - last) < refractory_period) continue;
            if (dis(gen) < prob) {
                spikes.push_back(t);
                last = t;
            }
        }
        return spikes;
    }

private:
    double max_rate;
    bool   use_refractory;
    double refractory_period;
    mutable std::mt19937 gen;
};

// Misma regla que ClassificationDecoder::predictClass: gana la salida con más spikes
// y los empates (incluido el caso sin spikes) se resuelven al azar.
inline int predictClassSeeded(const std::vector<std::vector<double>>& output, std::mt19937& gen) {
    if (output.empty()) return 0;
    size_t maxSpikes = 0;
    for (const auto& s : output) maxSpikes = std::max(maxSpikes, s.size());
    std::vector<int> candidates;
    for (size_t i = 0; i < output.size(); i++)
        if (output[i].size() == maxSpikes) candidates.push_back(static_cast<int>(i));
    std::uniform_int_distribution<int> dist(0, static_cast<int>(candidates.size()) - 1);
    return candidates[dist(gen)];
}
