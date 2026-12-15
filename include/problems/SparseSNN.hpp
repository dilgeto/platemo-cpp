#pragma once
#include "../core/Problem.hpp"
#include "../utils/Random.hpp"
#include "SeededSpiking.hpp"

#include "core/network.hpp"
#include "core/simulator.hpp"
#include "encoding/ttfsEncoder.hpp"

#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <stdexcept>
#include <cmath>
#include <set>
#include <algorithm>
#include <memory>
#include <omp.h>

// Multi-objective optimization of a spiking neural network on classification tasks.
// Objectives (both minimized):
//   f1 = fraction of active (non-zero) synaptic weights  [sparsity]
//   f2 = training classification error / 1-AUC           [configurable]
//
// Decision variables: one weight per synapse in [0, 1].
// Zero weight = inactive synapse (contributes to sparsity).
//
// Topology: fully-connected, no recurrence.
//   (nFeatures+1) input+bias_h -> nHidden hidden neurons -> nOutputs output neurons
//   bias_h only connects to the hidden layer (no direct bias to output) to prevent
//   the majority-class shortcut where a sparse network trivially predicts one class.
//   For binary problems (nClasses==2):
//     twoOutputBinary=false (default): nOutputs=1 (threshold/AUC-based decoding).
//     twoOutputBinary=true           : nOutputs=2 (winner-take-all, same as multiclass).
//   For multiclass: nOutputs=nClasses (winner-take-all decoding).
//   D = (nFeatures+1)*nHidden + nHidden*nOutputs synapses (all excitatory).
//
// Input normalization: min-max to [0,1] so RateEncoder receives valid inputs.

// Métrica de segundo objetivo para el modo binario (nOutputs==1).
enum class FitnessMode {
    ACCURACY,  // f2 = 1 - accuracy(threshold=accuracyThreshold); ROC/AUC solo post-hoc
    AUC        // f2 = 1 - AUC (barre thresholds 1..T_max durante la optimización)
};

// Tipo de encoder de spikes a usar en la SNN.
enum class EncoderType {
    POISSON,  // PoissonEncoder: tasa estocástica proporcional al valor de entrada
    TTFS      // TTFSEncoder: time-to-first-spike, un spike por neurona cuyo tiempo codifica el valor
};

class SparseSNN : public Problem {
public:
    int dataNo   = 1;
    int nHidden  = 20;
    std::string dataPath;

    int    nFeatures = 0;
    int    nClasses  = 0;
    int    nOutputs  = 0;
    int    nSamples  = 0;
    double wScale    = 1.0;   // multiplicador sobre pesos antes de setWeights(); sparsity se mide sin escala

    // SNN simulation timing — tuneable via CLI / Bayesian optimization
    double dt                  = 1.0;    // timestep (ms)
    double encoding_duration   = 50.0;  // Poisson encoding window (ms)
    double evaluation_duration = 100.0; // total simulation window (ms)
    double max_rate            = 100.0; // PoissonEncoder max firing rate (Hz)
    double refractory_period   = 5.0;   // PoissonEncoder refractory period (ms)

    // Salidas para clasificación binaria (nClasses==2):
    //   false (default) → nOutputs=1, decodificación por umbral / AUC.
    //   true            → nOutputs=2, decodificación WTA igual que multiclase.
    bool twoOutputBinary = false;

    // Configuración de métrica para modo binario (nOutputs==1)
    FitnessMode fitnessMode    = FitnessMode::ACCURACY;
    int accuracyThreshold      = 1;  // umbral fijo cuando fitnessMode == ACCURACY

    // Encoder de spikes — selecciona entre Poisson y TTFS
    EncoderType encoderType    = EncoderType::POISSON;

    // Bootstrap resampling fitness evaluation (replicates Loyola-Jara et al. 2026)
    bool   bootstrapEval    = false;  // activar evaluación por subconjuntos aleatorios
    int    bootstrapN       = 50;     // cantidad de subconjuntos por evaluación
    int    bootstrapSize    = 50;     // muestras por subconjunto (con reemplazo)
    double bootstrapSizePct = 0.0;    // si > 0, bootstrapSize = round(pct * |trainDataset|); tiene prioridad sobre bootstrapSize

    // Semilla de la aleatoriedad de la SNN (codificador Poisson y desempates).
    // Cada evaluación usa una semilla derivada de (simSeed, número de evaluación),
    // así que el resultado no depende del número de hilos.
    std::uint64_t simSeed = std::random_device{}();

    // Training dataset (80%) and test dataset (20%)
    std::vector<std::pair<std::vector<double>, int>> trainDataset;
    std::vector<std::pair<std::vector<double>, int>> testDataset;

    SparseSNN(int dataNo_ = 1, int nHidden_ = 20,
              const std::string& dataPath_ = "data")
        : dataNo(dataNo_), nHidden(nHidden_), dataPath(dataPath_) {}

    // Carga los datos, define M=2, D=total pesos, bounds [0,1], y construye el pool de simuladores.
    // Los pesos en [0,1] representan la fuerza sináptica (0 = sinapsis inactiva).
    void Setting() override {
        loadData();

        M = 2;
        D = (nFeatures + 1) * nHidden + nHidden * nOutputs;
        lower    = Vector::Constant(D, 0.0);
        upper    = Vector::Constant(D, 1.0);
        encoding.assign(D, 1);  // all real

        buildPool();
        nEvaluated = 0;
    }

    // Inicialización esparcida: cada peso es uniform(0,1) * Bernoulli(0.5) → ~50% ceros.
    // n: número de soluciones a generar (-1 usa prob.N).
    Population Initialization(int n = -1) override {
        if (n < 0) n = N;
        Matrix PopDec(n, D);
        for (int i = 0; i < n; i++)
            for (int j = 0; j < D; j++)
                PopDec(i, j) = rng::uniform(0.0, 1.0) * rng::randint(0, 1);
        return Evaluation(PopDec);
    }

    // Sin fine-tuning (la SNN no tiene gradiente analítico): solo clampea a [0,1].
    // dec: Matrix n x D con las decisiones propuestas.
    // Retorna: Matrix n x D clampeada a [0,1].
    Matrix CalDec(const Matrix& dec) override {
        Matrix d = dec;
        for (int j = 0; j < D; j++)
            d.col(j) = d.col(j).cwiseMax(0.0).cwiseMin(1.0);
        return d;
    }

    // Calcula los dos objetivos para cada solución simulando la SNN en paralelo con OpenMP.
    //   f1 (obj 0) = fracción de pesos activos (> 0) [complejidad].
    //   f2 (obj 1) = métrica de error configurable:
    //     - nOutputs > 1 (multiclase): 1 - accuracy  (WTA)
    //     - nOutputs == 1 (binario), fitnessMode==ACCURACY: 1 - accuracy(threshold=accuracyThreshold)
    //     - nOutputs == 1 (binario), fitnessMode==AUC:      1 - AUC
    // Cada thread usa su propio Simulator del pool para evitar condiciones de carrera.
    // dec: Matrix n x D con los pesos a evaluar.
    // Retorna: Matrix n x 2 con [complejidad, error] por fila.
    Matrix CalObj(const Matrix& dec) override {
        int n = dec.rows();
        Matrix obj(n, 2);

        // Pre-generate bootstrap indices serially to avoid RNG race conditions in OMP.
        // Each solution gets bootstrapN subsets of effBootstrapSize indices sampled with replacement.
        using BSIdx = std::vector<std::vector<std::vector<int>>>;
        BSIdx bsIdx;
        int effBootstrapSize = bootstrapSize;
        if (bootstrapEval) {
            int nTrain = static_cast<int>(trainDataset.size());
            if (bootstrapSizePct > 0.0)
                effBootstrapSize = std::max(1, static_cast<int>(std::round(bootstrapSizePct * nTrain)));
            bsIdx.resize(n);
            for (int i = 0; i < n; i++) {
                bsIdx[i].resize(bootstrapN);
                for (int b = 0; b < bootstrapN; b++) {
                    bsIdx[i][b].resize(effBootstrapSize);
                    for (int k = 0; k < effBootstrapSize; k++)
                        bsIdx[i][b][k] = rng::randint(0, nTrain - 1);
                }
            }
        }

        const std::uint64_t first = nEvaluated;
        nEvaluated += n;

        #pragma omp parallel for schedule(dynamic)
        for (int i = 0; i < n; i++) {
            int tid = omp_get_thread_num();

            std::vector<double> weights(D);
            int nzCount = 0;
            for (int j = 0; j < D; j++) {
                double raw = dec(i, j);
                if (raw > 0.0) nzCount++;
                weights[j] = raw * wScale;
            }
            obj(i, 0) = static_cast<double>(nzCount) / D;

            sim_pool[tid]->setWeights(weights);
            std::mt19937 decoderGen;
            seedEvaluation(enc_pool[tid], decoderGen, first + i);

            double f2;
            if (bootstrapEval) {
                double f2_sum = 0.0;
                std::vector<std::pair<std::vector<double>, int>> subset;
                subset.reserve(effBootstrapSize);
                for (int b = 0; b < bootstrapN; b++) {
                    subset.clear();
                    for (int k = 0; k < effBootstrapSize; k++)
                        subset.push_back(trainDataset[bsIdx[i][b][k]]);
                    double f2_b;
                    if (nOutputs == 1) {
                        if (fitnessMode == FitnessMode::AUC)
                            f2_b = 1.0 - sim_pool[tid]->evaluateAUC(subset);
                        else
                            f2_b = 1.0 - sim_pool[tid]->evaluateAccuracyWithThreshold(
                                     subset, accuracyThreshold);
                    } else {
                        f2_b = 1.0 - accuracy(*sim_pool[tid], subset, decoderGen);
                    }
                    f2_sum += f2_b;
                }
                f2 = f2_sum / bootstrapN;
            } else {
                if (nOutputs == 1) {
                    if (fitnessMode == FitnessMode::AUC)
                        f2 = 1.0 - sim_pool[tid]->evaluateAUC(trainDataset);
                    else
                        f2 = 1.0 - sim_pool[tid]->evaluateAccuracyWithThreshold(
                                 trainDataset, accuracyThreshold);
                } else {
                    f2 = 1.0 - accuracy(*sim_pool[tid], trainDataset, decoderGen);
                }
            }
            obj(i, 1) = f2;
        }
        return obj;
    }

    Matrix GetOptimum(int /*n*/) override {
        return Matrix::Ones(1, 2);  // ideal: (0 sparsity, 0 error) — unreachable in practice
    }

    // Evalúa configuraciones extremas de pesos y muestra accuracy + spikes por salida.
    // Útil para verificar que los pesos realmente afectan el comportamiento de la red.
    // Debe llamarse después de Setting() (init()).
    void runSanityCheck() {
        using namespace std;
        auto& sim = *sim_pool[0];

        // genera vector de pesos aleatorio denso
        auto makeRandom = [&](double density) {
            vector<double> w(D);
            for (int j = 0; j < D; j++)
                w[j] = (rng::uniform(0.0, 1.0) < density) ? rng::uniform(0.0, 1.0) : 0.0;
            return w;
        };

        // aplica escala a un vector de pesos
        auto scale = [&](vector<double> w, double s) {
            for (double& x : w) x *= s;
            return w;
        };

        struct Config { string name; vector<double> weights; };
        vector<Config> configs;
        configs.push_back({"all-zeros",              vector<double>(D, 0.0)});
        configs.push_back({"all-ones (×1)",          vector<double>(D, 1.0)});
        if (wScale != 1.0)
            configs.push_back({"all-ones (×wScale)", vector<double>(D, wScale)});
        configs.push_back({"random-dense (×1)",      makeRandom(1.0)});
        if (wScale != 1.0)
            configs.push_back({"random-dense (×ws)", scale(makeRandom(1.0), wScale)});
        configs.push_back({"random-sparse25 (×1)",   makeRandom(0.25)});
        if (wScale != 1.0)
            configs.push_back({"random-sp25 (×ws)",  scale(makeRandom(0.25), wScale)});

        cout << "\n=== Sanity Check (D=" << D << ", wScale=" << wScale
             << ", trainSamples=" << trainDataset.size() << ") ===\n";
        cout << left << setw(22) << "Config"
             << setw(10) << "Accuracy"
             << "  Output spikes (first sample) [per class]\n";
        cout << string(60, '-') << "\n";

        for (auto& cfg : configs) {
            sim.setWeights(cfg.weights);
            std::mt19937 decoderGen;
            seedEvaluation(enc_pool[0], decoderGen, 0);

            double acc = accuracy(sim, trainDataset, decoderGen);

            // spike diagnostic on first sample
            auto result = sim.simulateEncoded(trainDataset[0].first);
            cout << left << setw(22) << cfg.name
                 << setw(10) << fixed << setprecision(4) << acc
                 << "  [";
            for (size_t k = 0; k < result.output_spike_times.size(); k++) {
                if (k) cout << ", ";
                cout << result.output_spike_times[k].size();
            }
            cout << "]  total=" << (int)result.total_spikes << "\n";
        }
        cout << "========================================\n\n";
    }

private:
    // One Network+Simulator per OpenMP thread — built once in buildPool().
    std::vector<std::unique_ptr<Network>>   net_pool;
    std::vector<std::unique_ptr<Simulator>> sim_pool;
    std::vector<SeededPoissonEncoder*>      enc_pool;  // propiedad de cada Simulator (nullptr con TTFS)
    std::uint64_t nEvaluated = 0;                      // soluciones evaluadas desde Setting()

    // Siembra el codificador y el desempate para la evaluación número `index`.
    void seedEvaluation(SeededPoissonEncoder* enc, std::mt19937& decoderGen,
                        std::uint64_t index) const {
        if (enc) enc->seed(mixSeed(simSeed, 2 * index));
        decoderGen.seed(mixSeed(simSeed, 2 * index + 1));
    }

    // Igual que Simulator::evaluateAccuracy, con desempate reproducible.
    static double accuracy(Simulator& sim,
                           const std::vector<std::pair<std::vector<double>, int>>& data,
                           std::mt19937& decoderGen) {
        if (data.empty()) return 0.0;
        int correct = 0;
        for (const auto& [input, label] : data) {
            const auto result = sim.simulateEncoded(input);
            if (predictClassSeeded(result.output_spike_times, decoderGen) == label) correct++;
        }
        return static_cast<double>(correct) / static_cast<double>(data.size());
    }

    // Lee el CSV del dataset, normaliza con min-max a [0,1] (requerido por PoissonEncoder),
    // construye etiquetas 0-indexadas, divide 80% train / 20% test,
    // y agrega dos valores de bias (1.0) al final de cada vector de entrada
    // (uno para la capa oculta y otro para la de salida).
    void loadData() {
        static const char* filenames[] = {
            "Dataset_NN_1.csv",
            "Dataset_NN_2.csv",
            "Dataset_NN_3.csv",
            "Dataset_NN_4.csv",
            "Dataset_NN_5.csv",
            "Dataset_NN_6.csv",
            // ds7-ds11 se generan con tools/convert_datasets.py
            "Dataset_NN_7.csv",   // ecoli
            "Dataset_NN_8.csv",   // movement libras
            "Dataset_NN_9.csv",   // colon
            "Dataset_NN_10.csv",  // madelon
            "Dataset_NN_11.csv",  // BASEHOCK
            "Dataset_NN_12.csv",  // Hill Valley (sin ruido)
            "Dataset_NN_13.csv",  // LSVT
        };
        if (dataNo < 1 || dataNo > 13)
            throw std::runtime_error("SparseSNN: dataNo must be 1-13");

        std::string fname = dataPath + "/" + filenames[dataNo - 1];
        std::ifstream file(fname);
        if (!file.is_open())
            throw std::runtime_error("SparseSNN: cannot open dataset: " + fname);

        std::vector<std::vector<double>> rows;
        std::string line;
        while (std::getline(file, line)) {
            if (line.empty()) continue;
            std::stringstream ss(line);
            std::vector<double> row;
            std::string token;
            while (std::getline(ss, token, ','))
                row.push_back(std::stod(token));
            rows.push_back(row);
        }

        int totalSamples = static_cast<int>(rows.size());
        int totalCols    = static_cast<int>(rows[0].size());
        nFeatures = totalCols - 1;

        // Build raw matrices
        std::vector<std::vector<double>> inputs(totalSamples, std::vector<double>(nFeatures));
        std::vector<double> labelRaw(totalSamples);
        for (int i = 0; i < totalSamples; i++) {
            for (int j = 0; j < nFeatures; j++) inputs[i][j] = rows[i][j];
            labelRaw[i] = rows[i][nFeatures];
        }

        // Min-max normalization to [0,1] per feature (RateEncoder expects [0,1])
        std::vector<double> featureMin(nFeatures,  1e18);
        std::vector<double> featureMax(nFeatures, -1e18);
        for (int i = 0; i < totalSamples; i++)
            for (int j = 0; j < nFeatures; j++) {
                featureMin[j] = std::min(featureMin[j], inputs[i][j]);
                featureMax[j] = std::max(featureMax[j], inputs[i][j]);
            }
        for (int i = 0; i < totalSamples; i++)
            for (int j = 0; j < nFeatures; j++) {
                double range = featureMax[j] - featureMin[j];
                inputs[i][j] = (range < 1e-10) ? 0.5
                                                : (inputs[i][j] - featureMin[j]) / range;
            }

        // Build 0-indexed integer labels
        std::set<double> catSet(labelRaw.begin(), labelRaw.end());
        std::vector<double> cats(catSet.begin(), catSet.end());
        nClasses = static_cast<int>(cats.size());
        nOutputs = (nClasses == 2 && !twoOutputBinary) ? 1 : nClasses;

        std::vector<int> labels(totalSamples);
        for (int i = 0; i < totalSamples; i++)
            labels[i] = static_cast<int>(
                std::find(cats.begin(), cats.end(), labelRaw[i]) - cats.begin());

        // 80/20 train/test split
        int trainSize = static_cast<int>(std::ceil(totalSamples * 0.8));
        nSamples = trainSize;

        trainDataset.clear();
        trainDataset.reserve(trainSize);
        for (int i = 0; i < trainSize; i++) {
            auto inp = inputs[i];
            inp.push_back(1.0);  // bias for hidden layer (always active)
            trainDataset.emplace_back(std::move(inp), labels[i]);
        }

        testDataset.clear();
        testDataset.reserve(totalSamples - trainSize);
        for (int i = trainSize; i < totalSamples; i++) {
            auto inp = inputs[i];
            inp.push_back(1.0);
            testDataset.emplace_back(std::move(inp), labels[i]);
        }
    }

public:
    // Construye un par (Network, Simulator) con la topología de la SNN.
    // Topología: nFeatures neuronas de entrada + 1 bias (solo para capa oculta)
    //            → nHidden neuronas ocultas → nOutputs neuronas de salida.
    // No hay bias directo a la capa de salida para evitar el shortcut de clase mayoritaria.
    // Todas las sinapsis son excitatorias con peso inicial 0.0 (se asignan con setWeights()).
    // Configuración de simulación: dt=1ms, encoding_duration=50ms, evaluation_duration=100ms.
    // Encoder: PoissonEncoder con max 100 Hz.
    // Retorna: par (Network*, Simulator*) envueltos en unique_ptr.
    // encOut: si no es nulo, recibe el codificador Poisson creado (nullptr con TTFS).
    std::pair<std::unique_ptr<Network>, std::unique_ptr<Simulator>> makeNetSim(
        SeededPoissonEncoder** encOut = nullptr) {
        SimulationConfig cfg;
        cfg.dt                  = dt;
        cfg.encoding_duration   = encoding_duration;
        cfg.evaluation_duration = evaluation_duration;
        cfg.verbose             = false;

        auto n = std::make_unique<Network>(cfg.dt, /*allow_recurrent=*/false);

        for (int i = 0; i < nFeatures; i++)
            n->addInputNeuron(NeuronType::REGULAR_SPIKING);
        int bias_h_id = n->addInputNeuron(NeuronType::REGULAR_SPIKING);  // ID nFeatures

        for (int h = 0; h < nHidden; h++)
            n->addHiddenNeuron(NeuronType::REGULAR_SPIKING);
        for (int o = 0; o < nOutputs; o++)
            n->addOutputNeuron(NeuronType::REGULAR_SPIKING);

        int firstHidden = nFeatures + 1;
        int firstOutput = nFeatures + 1 + nHidden;

        // Layer 1: (nFeatures+1) inputs+bias → nHidden hidden
        for (int h = 0; h < nHidden; h++) {
            for (int i = 0; i < nFeatures; i++)
                n->addSynapse(i, firstHidden + h, true, 0.0);
            n->addSynapse(bias_h_id, firstHidden + h, true, 0.0);
        }
        // Layer 2: nHidden hidden → nOutputs output (sin bias directo a salida)
        for (int o = 0; o < nOutputs; o++) {
            for (int h = 0; h < nHidden; h++)
                n->addSynapse(firstHidden + h, firstOutput + o, true, 0.0);
        }

        auto s = std::make_unique<Simulator>(n.get(), cfg);
        if (encOut) *encOut = nullptr;
        if (encoderType == EncoderType::TTFS) {
            s->setEncoder(std::make_unique<TTFSEncoder>(TTFSEncoder::Mapping::LINEAR));
        } else {
            auto enc = std::make_unique<SeededPoissonEncoder>(max_rate, true, refractory_period);
            if (encOut) *encOut = enc.get();
            s->setEncoder(std::move(enc));
        }
        return {std::move(n), std::move(s)};
    }

    // Crea un Network+Simulator independiente por cada thread OpenMP disponible.
    // Necesario porque Simulator/Network no son thread-safe: cada thread debe tener su propia instancia.
    // Se llama una sola vez en Setting() antes de cualquier evaluación.
    void buildPool() {
        int nThreads = omp_get_max_threads();
        net_pool.resize(nThreads);
        sim_pool.resize(nThreads);
        enc_pool.assign(nThreads, nullptr);
        for (int t = 0; t < nThreads; t++) {
            auto [n, s] = makeNetSim(&enc_pool[t]);
            net_pool[t] = std::move(n);
            sim_pool[t] = std::move(s);
        }
    }
};
