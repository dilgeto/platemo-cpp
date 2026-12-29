#pragma once
#include "SparseNN.hpp"

#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#ifndef LIF_WORKER_PATH
#define LIF_WORKER_PATH "lif/lif_worker.py"
#endif

// Sparse_NN con neuronas LIF: mismos datos, pesos en [-1,1], inicialización y flujo que SparseNN, pero la red
// la calcula snnTorch en un proceso Python (lif/lif_worker.py, ahí está el protocolo). CalDec y CalObj envían
// la población completa por una tubería.
// Variables de entorno: LIF_PYTHON (intérprete con torch y snntorch, por defecto python3), LIF_WORKER (ruta del
// script), LIF_THREADS (hebras de torch, por defecto 1).
class SparseLIF : public SparseNN {
public:
    int         timeSteps = 25;
    double      beta      = 0.9;
    double      threshold = 1.0;
    double      slope     = 5.0;        // pendiente del gradiente subrogado fast_sigmoid
    std::string encoder   = "current";  // current | poisson | ttfs
    bool        float32   = false;
    std::int64_t simSeed  = 0;          // semilla de los spikes de entrada (solo poisson)

    using SparseNN::SparseNN;

    ~SparseLIF() override {
        if (toWorker >= 0) close(toWorker);
        if (fromWorker >= 0) close(fromWorker);
        if (pid > 0) waitpid(pid, nullptr, 0);
    }

    void Setting() override {
        SparseNN::Setting();
        std::int64_t code = encoder == "current" ? 0 : encoder == "poisson" ? 1 : encoder == "ttfs" ? 2 : -1;
        if (code < 0) throw std::runtime_error("SparseLIF: unknown encoder " + encoder);
        startWorker();

        const std::int64_t head[7] = {nSamples, nFeatures, nHidden, nOutputs, timeSteps, code, float32 ? 1 : 0};
        const double params[3] = {beta, threshold, slope};
        send(head, sizeof head);
        send(params, sizeof params);
        send(&simSeed, sizeof simSeed);
        sendMatrix(TrainIn);
        sendMatrix(TrainOut);
        // rango por característica sobre todos los datos, como SparseSNN (solo lo usan poisson y ttfs)
        sendMatrix(TrainIn.colwise().minCoeff().cwiseMin(TestIn.colwise().minCoeff()));
        sendMatrix(TrainIn.colwise().maxCoeff().cwiseMax(TestIn.colwise().maxCoeff()));

        std::int64_t workerD = 0;
        receive(&workerD, sizeof workerD);
        if (workerD != D) throw std::runtime_error("SparseLIF: worker and problem disagree on D");
    }

    // Igual que en SparseNN: 1 época de gradiente por solución (densifica; no cuenta como evaluación).
    Matrix CalDec(const Matrix& dec) override {
        if (!fineTune) return dec;
        return request('D', dec, D);
    }

    Matrix CalObj(const Matrix& dec) override { return request('O', dec, 2); }

private:
    using RowMatrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
    pid_t pid = -1;
    int toWorker = -1, fromWorker = -1;

    void startWorker() {
        const char* py = std::getenv("LIF_PYTHON");
        const char* script = std::getenv("LIF_WORKER");
        if (!py) py = "python3";
        if (!script) script = LIF_WORKER_PATH;
        std::signal(SIGPIPE, SIG_IGN);  // si el proceso muere, write() falla y se lanza una excepción
        int in[2], out[2];
        if (pipe(in) != 0 || pipe(out) != 0) throw std::runtime_error("SparseLIF: pipe failed");
        pid = fork();
        if (pid < 0) throw std::runtime_error("SparseLIF: fork failed");
        if (pid == 0) {
            dup2(in[0], STDIN_FILENO);
            dup2(out[1], STDOUT_FILENO);
            close(in[0]); close(in[1]); close(out[0]); close(out[1]);
            execlp(py, py, script, static_cast<char*>(nullptr));
            _exit(127);
        }
        close(in[0]);
        close(out[1]);
        toWorker = in[1];
        fromWorker = out[0];
    }

    void send(const void* data, size_t n) {
        const char* p = static_cast<const char*>(data);
        while (n > 0) {
            ssize_t k = write(toWorker, p, n);
            if (k <= 0) throw std::runtime_error("SparseLIF: the Python worker stopped (see its error above)");
            p += k; n -= k;
        }
    }

    void receive(void* data, size_t n) {
        char* p = static_cast<char*>(data);
        while (n > 0) {
            ssize_t k = read(fromWorker, p, n);
            if (k <= 0) throw std::runtime_error("SparseLIF: the Python worker stopped (see its error above)");
            p += k; n -= k;
        }
    }

    void sendMatrix(const RowMatrix& m) { send(m.data(), sizeof(double) * m.size()); }

    Matrix request(char op, const Matrix& dec, int cols) {
        const std::int64_t rows = dec.rows();
        send(&op, 1);
        send(&rows, sizeof rows);
        sendMatrix(dec);
        RowMatrix result(rows, cols);
        receive(result.data(), sizeof(double) * result.size());
        return result;
    }
};
