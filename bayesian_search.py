#!/usr/bin/env python3
"""
Bayesian hyperparameter optimization for SparseSNN using Optuna (TPE sampler).

Outer loop: Optuna proposes hyperparameter configs and maximizes the mean
            Hypervolume (HV) evaluated across multiple nHidden values.
Inner loop: one call to ./build/platemo_cpp per (trial × nhidden) combination.

Architecture IDs:
    1 — Accuracy + 2 output neurons + Poisson encoder + classification (WTA) decoder
    2 — Accuracy + 2 output neurons + TTFS encoder + classification (WTA) decoder

Usage:
    python bayesian_search.py [options]

    # Quick sanity test (3 trials, small FE budget):
    python bayesian_search.py --popsize 20 --maxfe 500 --trials 3

    # Real search (tune with a reasonable FE budget):
    python bayesian_search.py --popsize 50 --maxfe 2000 --trials 50

Dependencies: optuna  (pip install optuna)
"""

import argparse
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BINARY = Path(__file__).parent / "build" / "platemo_cpp"

# Architecture definitions: fitness_mode, binary_outputs, encoder
# AUC-based architectures (1 output neuron + threshold decoder) have been excluded
# from the search — only accuracy-based (WTA) architectures are explored.
ARCHITECTURES = {
    1: dict(fitness_mode="accuracy", binary_outputs=2, encoder="poisson",
            label="arch1_acc_poisson"),
    2: dict(fitness_mode="accuracy", binary_outputs=2, encoder="ttfs",
            label="arch2_acc_ttfs"),
}

# nHidden values evaluated per trial — hyperparameters are optimized for robustness
# across all these network sizes rather than any single size.
NHIDDENS_EVAL = [20, 40, 80]

# Dataset filenames in order (index = dataNo - 1)
_DATASET_FILENAMES = [
    "Dataset_NN_1.csv", "Dataset_NN_2.csv", "Dataset_NN_3.csv",
    "Dataset_NN_4.csv", "Dataset_NN_5.csv", "Dataset_NN_6.csv",
    "Dataset_NN_7.csv", "Dataset_NN_8.csv", "Dataset_NN_9.csv",
    "Dataset_NN_10.csv", "Dataset_NN_11.csv", "Dataset_NN_12.csv", "Dataset_NN_13.csv",
]


def infer_nfeatures(dataset: int, datapath: str) -> int:
    """Count features from the first row of the dataset CSV (last column is the label)."""
    path = Path(datapath) / _DATASET_FILENAMES[dataset - 1]
    with open(path) as f:
        first_line = f.readline()
    return len(first_line.strip().split(',')) - 1


# Grillas para modo discreto: valores candidatos por parámetro.
# Editá estas listas si querés ampliar o reducir el espacio de búsqueda.
#
# NOTA: dt, encoding_duration y eval_duration NO están acá — son parámetros de
# simulación (paso de integración del solver y ventanas temporales), no
# hiperparámetros de la red. Buscarlos con Optuna permite que el optimizador
# "explote" el error numérico del integrador (dt grueso = Euler impreciso)
# para inflar el HV en vez de encontrar redes genuinamente mejores. Por eso se
# fijan por CLI (--dt/--encoding-duration/--eval-duration) y quedan constantes
# para todos los trials, algoritmos y datasets. Ver discusión metodológica.
DISCRETE_GRIDS = {
    "disC":               [5, 10, 20, 50],
    "disM":               [5, 10, 20, 50],
    "disSM":              [5, 10, 20, 50],
    "proM":               [0.5, 1.0, 2.0],
    "proSM":              [0.5, 1.0, 2.0],
    "sLower":             [0.50, 0.60, 0.70, 0.75, 0.80, 0.90, 0.95],
    "sGap":               [0.10, 0.20, 0.30],
    "wScale":             [1.0, 2.0, 5.0, 10.0, 20.0, 30.0, 40.0, 50.0],
    # Poisson-only parameters
    "max_rate":           [20, 50, 100, 200, 300, 500],
    "refractory_period":  list(range(1, 6)),          # [1,2,...,15] ms — 15 valores
}


class RunFailed(Exception):
    """The binary did not produce an HV (timeout, crash or unparsable output)."""


def run_binary(params: dict, fixed: dict, nhidden: int, seed: int, timeout: int,
               maxfe: int) -> float:
    """Run the C++ binary for a specific nhidden and return HV.

    Raises RunFailed instead of returning a made-up HV, so that Optuna marks the
    trial as FAIL and the sampler does not learn from it. timeout <= 0 means no limit.
    """
    cmd = [str(BINARY)]
    for k, v in fixed.items():
        cmd += [f"--{k}"] if v is None else [f"--{k}", str(v)]
    cmd += ["--nhidden", str(nhidden)]
    cmd += ["--maxfe",   str(maxfe)]
    cmd += ["--seed",    str(seed)]

    # MOEA operator params
    cmd += ["--disC",   str(params["disC"])]
    cmd += ["--disM",   str(params["disM"])]
    cmd += ["--proM",   str(params["proM"])]
    cmd += ["--disSM",  str(params["disSM"])]
    cmd += ["--proSM",  str(params["proSM"])]
    cmd += ["--sLower", str(params["sLower"])]
    cmd += ["--sUpper", str(params["sUpper"])]
    if "wScale" in params:            # solo SNN: la ANN no escala los pesos
        cmd += ["--wscale", str(params["wScale"])]

    # dt/encoding-duration/eval-duration vienen de `fixed` (ya volcados arriba
    # por el loop genérico) — son constantes de simulación, no hiperparámetros.

    # Poisson-only params (omitted for TTFS)
    if "max_rate" in params:
        cmd += ["--max-rate",          str(params["max_rate"])]
    if "refractory_period" in params:
        cmd += ["--refractory-period", str(params["refractory_period"])]

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout if timeout > 0 else None,
            env={**os.environ, "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "1")},
        )
    except subprocess.TimeoutExpired:
        raise RunFailed(f"timeout after {timeout}s, nhidden={nhidden}")
    except OSError as e:
        raise RunFailed(f"could not launch binary: {e}")

    if result.returncode != 0:
        raise RunFailed(f"binary exit {result.returncode}, nhidden={nhidden}: "
                        f"{result.stderr[:200]}")

    m = re.search(r"HV\s*:\s*([\d.eE+\-]+)", result.stdout)
    if not m:
        raise RunFailed(f"could not parse HV from stdout, nhidden={nhidden}: "
                        f"{result.stdout[-400:]}")

    return float(m.group(1))


def run_binary_multi_nhidden(
    params: dict,
    fixed: dict,
    nhiddens: list,
    seed: int,
    timeout: int,
    maxfe: int,
) -> float:
    """Run the binary once per nhidden value and return the mean HV.

    Using the mean ensures the selected hyperparameters are robust across
    different network sizes rather than optimal for just one.
    """
    with ThreadPoolExecutor(max_workers=len(nhiddens)) as executor:
        futures = [executor.submit(run_binary, params, fixed, nh, seed, timeout, maxfe)
                   for nh in nhiddens]
        hvs = [f.result() for f in futures]
    if not hvs:
        return 0.0
    mean_hv = sum(hvs) / len(hvs)
    print(f"  nhiddens={nhiddens} → HVs={[f'{h:.4f}' for h in hvs]} mean={mean_hv:.4f}",
          file=sys.stderr)
    return mean_hv


def build_objective(fixed: dict, nhiddens: list, timeout: int,
                    maxfe: int, mode: str = "continuous", ann: bool = False):
    def objective(trial):
        params = {}

        if ann:
            # SparseNN (línea base): sin arquitectura de codificación, sin wScale y sin
            # parámetros Poisson; solo los hiperparámetros de los operadores evolutivos
            # (el mismo espacio que la SNN en modo "mixed").
            use_poisson = False
            trial_fixed = dict(fixed)
        else:
            # Architecture is a hyperparameter: selects encoder, decoder and output config.
            arch_id  = trial.suggest_categorical("architecture", list(ARCHITECTURES.keys()))
            arch     = ARCHITECTURES[arch_id]
            use_poisson = (arch["encoder"] == "poisson")

            # Merge arch-specific CLI flags into a per-trial fixed dict.
            trial_fixed = {
                **fixed,
                "fitness-mode":   arch["fitness_mode"],
                "binary-outputs": arch["binary_outputs"],
                "encoder":        arch["encoder"],
            }

        def cat(name):
            return trial.suggest_categorical(name, DISCRETE_GRIDS[name])

        if mode == "discrete":
            # MOEA operator hyperparameters — picked from fixed grids
            params["disC"]  = cat("disC")
            params["disM"]  = cat("disM")
            params["proM"]  = cat("proM")
            params["disSM"] = cat("disSM")
            params["proSM"] = cat("proSM")

            s_lower = cat("sLower")
            s_gap = cat("sGap")

            if not ann:
                params["wScale"] = cat("wScale")

            # Poisson-only hyperparameters (not used by TTFS encoder)
            if use_poisson:
                params["max_rate"]          = cat("max_rate")
                params["refractory_period"] = cat("refractory_period")
        elif mode == "mixed":
            # MOEA operator hyperparameters — continuous log (smooth multiplicative landscape)
            params["disC"]  = trial.suggest_float("disC",  5.0, 100.0, log=True)
            params["disM"]  = trial.suggest_float("disM",  5.0, 100.0, log=True)
            params["proM"]  = trial.suggest_float("proM",  0.3,   3.0)
            params["disSM"] = trial.suggest_float("disSM", 5.0, 100.0, log=True)
            params["proSM"] = trial.suggest_float("proSM", 0.3,   3.0)

            # Sparsity bounds — discrete (boundary values have clear physical meaning)
            s_lower = trial.suggest_float("sLower", 0.50, 0.95)
            s_gap   = trial.suggest_float("sGap",   0.05, 0.30)

            if not ann:
                params["wScale"] = trial.suggest_float("wScale", 1.0, 50.0, log=True)

            # Poisson-only hyperparameters
            if use_poisson:
                params["max_rate"]          = trial.suggest_float("max_rate", 20.0, 200.0, log=True)
                params["refractory_period"] = trial.suggest_int("refractory_period", 1, 5)
        else:
            # MOEA operator hyperparameters — continuous float search
            params["disC"]  = trial.suggest_float("disC",  5.0, 100.0, log=True)
            params["disM"]  = trial.suggest_float("disM",  5.0, 100.0, log=True)
            params["proM"]  = trial.suggest_float("proM",  0.3,   3.0)
            params["disSM"] = trial.suggest_float("disSM", 5.0, 100.0, log=True)
            params["proSM"] = trial.suggest_float("proSM", 0.3,   3.0)

            s_lower = trial.suggest_float("sLower", 0.30, 0.95)
            s_gap   = trial.suggest_float("sGap",   0.01, max(DISCRETE_GRIDS["sGap"]))

            if not ann:
                params["wScale"] = trial.suggest_float("wScale", 1, 20.0, log=True)

            # Poisson-only hyperparameters (not used by TTFS encoder)
            if use_poisson:
                params["max_rate"]          = trial.suggest_float("max_rate", 20.0, 500.0, log=True)
                params["refractory_period"] = trial.suggest_float("refractory_period", 0.5, 15.0)

        params["sLower"] = s_lower
        params["sUpper"] = min(s_lower + s_gap, 1.0)

        hv = run_binary_multi_nhidden(params, trial_fixed, nhiddens, seed=trial.number,
                                      timeout=timeout, maxfe=maxfe)
        return hv

    return objective


def main():
    parser = argparse.ArgumentParser(
        description="Bayesian hyperparameter search for SparseSNN (maximizes mean HV across nhiddens)"
    )
    # Fixed MOEA settings (not tuned by BO) — architecture is a trial hyperparameter
    parser.add_argument("--problem", choices=["SparseSNN", "SparseNN", "SparseLIF"], default="SparseSNN",
                        help="SparseSNN (default) or SparseNN (ANN baseline: only the evolutionary-"
                             "operator hyperparameters are searched; no architecture, wScale or "
                             "simulation/Poisson parameters). SparseLIF (Sparse_NN with LIF neurons) "
                             "searches the same space as SparseNN")
    parser.add_argument("--lif-encoder", choices=["current", "poisson", "ttfs"], default="current",
                        help="SparseLIF: input encoding, fixed for the study (default: current)")
    parser.add_argument("--lif-slope", type=float, default=5.0,
                        help="SparseLIF: surrogate gradient slope, fixed (default: 5)")
    parser.add_argument("--lif-float64", action="store_true",
                        help="SparseLIF: double precision (default: single)")
    parser.add_argument("--algo",    default="SNSGAII",
                        help="Algorithm: SNSGAII, MOEACKF, PMMOEA, SECSO, SLMEA, "
                             "TSSPARSEEA, DKCA or SPARSEEA2 (default: SNSGAII)")
    parser.add_argument("--dataset", type=int, default=1,
                        help="Dataset 1-13 (default: 1)")
    parser.add_argument("--popsize",    type=int, default=50,
                        help="Population size (default: 50)")
    parser.add_argument("--maxfe", type=int, default=2000,
                        help="Total function-evaluation budget passed directly to the C++ binary "
                             "(same value for all nhidden values, default: 2000)")
    parser.add_argument("--datapath",
                        default=str(Path(__file__).parent / "data"),
                        help="Absolute or relative path to dataset CSVs (default: data)")
    parser.add_argument("--nhiddens", type=int, nargs="+", default=NHIDDENS_EVAL,
                        help="Hidden layer sizes evaluated per trial; the objective is "
                             f"their mean HV (default: {NHIDDENS_EVAL})")
    # BO settings
    parser.add_argument("--trials",  type=int, default=50,
                        help="Total completed Optuna trials wanted in the study (default: 50)")
    parser.add_argument("--jobs",    type=int, default=1,
                        help="Parallel Optuna workers (default: 1; >1 requires SQLite storage)")
    parser.add_argument("--timeout", type=int, default=0,
                        help="Max seconds per inner MOEA run per nhidden, 0 = no limit. "
                             "A run that exceeds it marks the trial as failed "
                             "(default: 0)")
    parser.add_argument("--study",   default="snn_bo",
                        help="Optuna study name (default: snn_bo)")
    parser.add_argument("--storage", default="sqlite:///snn_hyperopt.db",
                        help="Optuna storage URI (default: sqlite:///snn_hyperopt.db)")
    parser.add_argument("--mode", choices=["continuous", "discrete", "mixed"], default="continuous",
                        help="Search space type: 'continuous' (float ranges), "
                             "'discrete' (categorical grids in DISCRETE_GRIDS), or "
                             "'mixed' (continuous log for MOEA operators/wScale, "
                             "discrete for sLower/sGap/refractory_period)")
    parser.add_argument("--dt", type=float, default=1.0,
                        help="FIXED integration timestep in ms (NOT searched — dt is a "
                             "numerical-solver parameter, not a network hyperparameter; "
                             "letting Optuna pick it lets coarse/inaccurate integration "
                             "masquerade as better fitness). Default matches "
                             "run_experiments.sh's DT. Validate with a convergence study "
                             "before changing it. (default: 1.0)")
    parser.add_argument("--encoding-duration", type=float, default=75.0,
                        help="FIXED Poisson encoding window in ms (NOT searched). "
                             "Default matches run_experiments.sh's ENCODING_DUR so BO "
                             "search and final comparison runs share the same simulation "
                             "window. (default: 75.0)")
    parser.add_argument("--eval-duration", type=float, default=150.0,
                        help="FIXED total simulation window in ms (NOT searched); "
                             "must be > --encoding-duration. Default matches "
                             "run_experiments.sh's EVAL_DUR. (default: 150.0)")
    args = parser.parse_args()

    if args.eval_duration <= args.encoding_duration:
        print(f"ERROR: --eval-duration ({args.eval_duration}) must be > "
              f"--encoding-duration ({args.encoding_duration})", file=sys.stderr)
        sys.exit(1)

    if not BINARY.exists():
        print(f"ERROR: binary not found at {BINARY}", file=sys.stderr)
        print("Build it first: cd build && cmake .. && make -j$(nproc)", file=sys.stderr)
        sys.exit(1)

    nfeatures = infer_nfeatures(args.dataset, args.datapath)

    ann = args.problem in ("SparseNN", "SparseLIF")   # solo hiperparámetros de los operadores
    lif = args.problem == "SparseLIF"
    fixed = {
        "problem":  args.problem,
        "algo":     args.algo,
        "dataset":  args.dataset,
        "popsize":  args.popsize,
        "runs":     1,
        "datapath": args.datapath,
    }
    if not ann:
        # Simulation constants — fixed by CLI, NOT part of the search space
        # (dt is the ODE solver's integration step, not a network hyperparameter;
        # see methodological discussion — must not be co-optimized with fitness).
        fixed.update({
            "dt":                 args.dt,
            "encoding-duration":  args.encoding_duration,
            "eval-duration":      args.eval_duration,
        })
    if lif:
        fixed.update({"lif-slope": args.lif_slope, "lif-encoder": args.lif_encoder})
        if not args.lif_float64:
            fixed["lif-float32"] = None
    # fitness-mode, binary-outputs and encoder are selected per-trial (architecture hyperparameter)

    print("=" * 60)
    print(f"Bayesian Hyperparameter Search — {args.problem}")
    print("=" * 60)
    print(f"  Algorithm    : {args.algo}")
    print(f"  Dataset      : {args.dataset}  ({nfeatures} features)")
    print(f"  Architecture : n.a. ({args.problem})" if ann else
          "  Architecture : hyperparameter (1=Acc/Poisson, 2=Acc/TTFS)")
    print(f"  nHidden eval : {args.nhiddens}")
    print(f"  PopSize      : {args.popsize}")
    print(f"  MaxFE        : {args.maxfe}")
    print(f"  BO trials    : {args.trials}")
    print(f"  Mode         : {args.mode}")
    print(f"  Storage      : {args.storage}")
    if not ann:
        print(f"  dt (fixed)               : {args.dt} ms  [NOT searched]")
        print(f"  encoding-duration (fixed): {args.encoding_duration} ms  [NOT searched]")
        print(f"  eval-duration (fixed)    : {args.eval_duration} ms  [NOT searched]")
    print("=" * 60)

    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    study = optuna.create_study(
        study_name=args.study,
        direction="maximize",
        storage=args.storage,
        load_if_exists=True,
    )
    # --trials is the total for the study: a resumed study only runs what is missing.
    previous = study.get_trials(deepcopy=False)
    n_done = sum(t.state == optuna.trial.TrialState.COMPLETE for t in previous)
    n_left = max(0, args.trials - n_done)
    # A new study uses seed 42; offsetting it on resume avoids repeating the
    # random startup proposals of the first launch.
    # With parallel trials, constant_liar keeps workers from proposing the same point.
    study.sampler = optuna.samplers.TPESampler(seed=42 + len(previous),
                                               constant_liar=args.jobs > 1)
    # A resumed study must keep the budget and network sizes it was started with.
    settings = {"maxfe": args.maxfe, "nhiddens": args.nhiddens}
    if ann:   # un estudio ANN o LIF no se puede reanudar como otro problema
        settings["problem"] = args.problem
    if lif:
        settings.update(lif_encoder=args.lif_encoder, lif_slope=args.lif_slope, lif_float64=args.lif_float64)
    for key, value in settings.items():
        if not previous:
            study.set_user_attr(key, value)
        elif key in study.user_attrs and study.user_attrs[key] != value:
            print(f"ERROR: this study was started with {key}={study.user_attrs[key]}, "
                  f"not {value}", file=sys.stderr)
            sys.exit(1)
    if previous:
        print(f"Resuming: {n_done} trials completed, {n_left} to go")

    objective = build_objective(fixed, args.nhiddens, args.timeout,
                               args.maxfe, args.mode, ann)

    study.optimize(objective, n_trials=n_left, n_jobs=args.jobs,
                   catch=(RunFailed,), show_progress_bar=True)

    states = [t.state for t in study.trials]
    n_complete = states.count(optuna.trial.TrialState.COMPLETE)
    n_failed = states.count(optuna.trial.TrialState.FAIL)

    print("\n" + "=" * 60)
    print(f"Trials: {n_complete} completed, {n_failed} failed")
    if n_complete == 0:
        print("ERROR: no trial completed; see the failure messages above.", file=sys.stderr)
        sys.exit(1)
    print("Best trial:")
    bt = study.best_trial
    print(f"  Mean HV = {bt.value:.6f}  (mean across nhiddens={args.nhiddens})")
    print("  Hyperparameters:")
    for k, v in bt.params.items():
        print(f"    {k:25s} = {v}")

    repr_nhidden = args.nhiddens[len(args.nhiddens) // 2]  # middle value
    sL = bt.params.get("sLower", 0.75)
    sG = bt.params.get("sGap", 0.25)
    if ann:
        print(f"\nTo reproduce the best run (nhidden={repr_nhidden}, {args.problem}):")
        cmd_parts = [
            "./build/platemo_cpp",
            f"--problem {args.problem}",
            f"--algo {args.algo}",
            f"--dataset {args.dataset}",
            f"--nhidden {repr_nhidden}",
            f"--popsize {args.popsize}",
            f"--maxfe {args.maxfe}",
            f"--disC {bt.params.get('disC', 20):.4f}",
            f"--disM {bt.params.get('disM', 20):.4f}",
            f"--proM {bt.params.get('proM', 1):.4f}",
            f"--disSM {bt.params.get('disSM', 20):.4f}",
            f"--proSM {bt.params.get('proSM', 1):.4f}",
            f"--sLower {sL:.4f}",
            f"--sUpper {min(sL + sG, 1.0):.4f}",
            f"--datapath {args.datapath}",
        ]
        if lif:
            cmd_parts += [f"--lif-slope {args.lif_slope}", f"--lif-encoder {args.lif_encoder}"]
            cmd_parts += [] if args.lif_float64 else ["--lif-float32"]
        print("  " + " \\\n    ".join(cmd_parts))
        return

    print(f"\n  Fixed simulation params (not searched): dt={args.dt} ms, "
          f"encoding-duration={args.encoding_duration} ms, "
          f"eval-duration={args.eval_duration} ms")

    # Reproduce command for one representative nhidden
    best_arch = ARCHITECTURES[bt.params.get("architecture", 1)]
    print(f"\nTo reproduce the best run (nhidden={repr_nhidden}, arch={best_arch['label']}):")
    cmd_parts = [
        f"./build/platemo_cpp",
        f"--problem SparseSNN",
        f"--algo {args.algo}",
        f"--dataset {args.dataset}",
        f"--nhidden {repr_nhidden}",
        f"--popsize {args.popsize}",
        f"--maxfe {args.maxfe}",
        f"--fitness-mode {best_arch['fitness_mode']}",
        f"--binary-outputs {best_arch['binary_outputs']}",
        f"--encoder {best_arch['encoder']}",
        f"--disC {bt.params.get('disC', 20):.4f}",
        f"--disM {bt.params.get('disM', 20):.4f}",
        f"--proM {bt.params.get('proM', 1):.4f}",
        f"--disSM {bt.params.get('disSM', 20):.4f}",
        f"--proSM {bt.params.get('proSM', 1):.4f}",
        f"--sLower {sL:.4f}",
        f"--sUpper {min(sL + sG, 1.0):.4f}",
        f"--wscale {bt.params.get('wScale', 1):.4f}",
        f"--dt {args.dt:.4f}",
        f"--encoding-duration {args.encoding_duration:.2f}",
        f"--eval-duration {args.eval_duration:.2f}",
    ]
    if best_arch["encoder"] == "poisson":
        cmd_parts += [
            f"--max-rate {bt.params.get('max_rate', 100):.2f}",
            f"--refractory-period {bt.params.get('refractory_period', 5):.4f}",
        ]
    cmd_parts.append(f"--datapath {args.datapath}")
    print("  " + " \\\n    ".join(cmd_parts))


if __name__ == "__main__":
    main()
