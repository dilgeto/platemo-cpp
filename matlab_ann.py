#!/usr/bin/env python3
"""
Linea base ANN en MATLAB con el PlatEMO ORIGINAL: busqueda de hiperparametros (Optuna) y 31 corridas.

Cada trial llama a MATLAB (`matlab -batch`, ver matlab/ann_trial.m): un proceso por (trial x nHidden), el
objetivo es el HV medio de las redes ocultas, como en bayesian_search.py (C++). Las finales llaman a
matlab/ann_final.m (un proceso MATLAB por algoritmo x dataset, reanudable).

Hiperparametros: solo los que el codigo original de PlatEMO acepta (ParameterSet de cada algoritmo) mas el
tamano de poblacion N, que platemo() acepta para todos. disC/disM/proM NO se buscan: el original los fija
dentro de los operadores y exponerlos exigiria modificar PlatEMO.

    MOEACKF, PMMOEA, SPARSEEA2   N
    SLMEA                        N          (useGPU no es hiperparametro; se fija con --gpu)
    SNSGAII                      N, sLower, sGap          ({@vssps, sLower, sUpper}, sUpper = sLower + sGap)
    SECSO                        N, LMax, LMinFrac        (ParameterSet(LMax, LMin), LMin = LMax * LMinFrac)
    TSSPARSEEA                   N, r_eva, nGroup
    DKCA                         N, t, k

Uso (desde platemo-cpp):
    python matlab_ann.py listar
    python matlab_ann.py verificar [--gpu]     # PRIMERO: prueba corta en MATLAB real (ann_selfcheck.m)
    python matlab_ann.py busqueda --jobs 8 --trial-jobs 3 [--gpu]
    python matlab_ann.py tablas
    python matlab_ann.py finales  --jobs 8 [--gpu]
Se reanuda repitiendo el comando. --algos/--datasets acotan; --dry-run imprime los comandos de MATLAB.
Requiere MATLAB R2019a o superior (`-batch`); no sirve en Octave. Variables: MATLAB_CMD (por defecto `matlab`), MATLAB_FLAGS (por defecto `-singleCompThread`), PLATEMO_DIR.
"""
import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ALGOS = ["MOEACKF", "SNSGAII", "TSSPARSEEA", "PMMOEA", "DKCA", "SECSO", "SPARSEEA2", "SLMEA"]
DATASETS = [1, 2, 3, 4, 7, 8]
# Presupuestos: los de la busqueda SNN (C++) y los de las corridas finales (run_experiments.sh).
SEARCH_MAXFE = {1: 9900, 2: 11500, 3: 13900, 4: 28300, 7: 10000, 8: 30000}
FINAL_MAXFE = {1: 20000, 2: 20000, 3: 40000, 4: 40000, 7: 10000, 8: 30000}
SEARCH_NHIDDENS = {8: [20, 40]}      # el resto: 20 40 80
SEARCH_NHIDDENS_DEFAULT = [20, 40, 80]
FINAL_NHIDDEN = 40
POPSIZE = 100                        # N cuando no se busca
STUDY_PREFIX = "matlab_bo"


class RunFailed(Exception):
    pass


def enabled_combos(algos, datasets):
    """Combinaciones habilitadas en algorithms.sh (fuente unica)."""
    out = []
    for a in algos:
        for d in datasets:
            r = subprocess.run(["bash", "-c", f"source {shlex.quote(str(ROOT / 'algorithms.sh'))}; algo_supports {a} {d}"])
            if r.returncode == 0:
                out.append((a, d))
            else:
                print(f"AVISO: {a} no esta habilitado para ds{d} (algorithms.sh); se omite.", file=sys.stderr)
    return out


def fix_n(algo, n):
    """Restricciones de N del original (se usa N+1 sin tocar PlatEMO): S-ECSO no admite N multiplo de 3
    (ECSO.m) y PM-MOEA exige N par (Operator.m)."""
    if (algo == "SECSO" and n % 3 == 0) or (algo == "PMMOEA" and n % 2 == 1):
        return n + 1
    return n


def suggest(trial, algo, tune_n):
    """Parametros del trial: (N, dict de parametros nativos)."""
    n = trial.suggest_int("N", 30, 200, log=True) if tune_n else POPSIZE
    n = fix_n(algo, n)
    p = {}
    if algo == "SNSGAII":
        p["sLower"] = trial.suggest_float("sLower", 0.50, 0.95)
        p["sUpper"] = min(p["sLower"] + trial.suggest_float("sGap", 0.05, 0.30), 1.0)
    elif algo == "SECSO":
        p["LMax"] = trial.suggest_float("LMax", 0.10, 0.90)
        p["LMin"] = p["LMax"] * trial.suggest_float("LMinFrac", 0.0, 0.5)
    elif algo == "TSSPARSEEA":
        p["r_eva"] = trial.suggest_float("r_eva", 0.05, 0.50)
        p["nGroup"] = trial.suggest_int("nGroup", 10, 100)
    elif algo == "DKCA":
        p["t"] = trial.suggest_float("t", 0.10, 0.90)
        p["k"] = trial.suggest_int("k", 2, 10)
    return n, p


def params_from_best(algo, best):
    """Mismo mapeo que suggest(), a partir de best_trial.params."""
    n = fix_n(algo, int(best.get("N", POPSIZE)))
    p = {}
    if algo == "SNSGAII":
        p = {"sLower": best["sLower"], "sUpper": min(best["sLower"] + best["sGap"], 1.0)}
    elif algo == "SECSO":
        p = {"LMax": best["LMax"], "LMin": best["LMax"] * best["LMinFrac"]}
    elif algo == "TSSPARSEEA":
        p = {"r_eva": best["r_eva"], "nGroup": best["nGroup"]}
    elif algo == "DKCA":
        p = {"t": best["t"], "k": best["k"]}
    return n, p


def has_native_params(algo):
    return algo in ("SNSGAII", "SECSO", "TSSPARSEEA", "DKCA")


def q(s):
    return "'" + str(s).replace("'", "''") + "'"


def matlab_cmd(statement):
    cmd = shlex.split(os.environ.get("MATLAB_CMD", "matlab"))
    cmd += shlex.split(os.environ.get("MATLAB_FLAGS", "-singleCompThread"))
    return cmd + ["-batch", f"addpath({q(ROOT / 'matlab')}); {statement}"]


def run_matlab(statement, timeout, dry_run):
    cmd = matlab_cmd(statement)
    if dry_run:
        print("+ " + " ".join(shlex.quote(c) for c in cmd))
        return
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout if timeout > 0 else None)
    except subprocess.TimeoutExpired:
        raise RunFailed(f"timeout {timeout}s")
    except OSError as e:
        raise RunFailed(f"no se pudo lanzar MATLAB: {e}")
    if r.returncode != 0:
        raise RunFailed(f"MATLAB salio con {r.returncode}: {(r.stderr or r.stdout)[-400:]}")
    return r


def one_trial_nh(algo, ds, nh, n, maxfe, seed, params, gpu, timeout, dry_run):
    with tempfile.TemporaryDirectory() as tmp:
        pf, of = Path(tmp) / "params.json", Path(tmp) / "out.json"
        pf.write_text(json.dumps(params))
        stmt = (f"ann_trial({q(algo)},{ds},{nh},{n},{maxfe},{seed},{q(pf)},{q(of)},{int(gpu)});")
        run_matlab(stmt, timeout, dry_run)
        if dry_run:
            return 0.0
        if not of.exists():
            raise RunFailed("ann_trial no escribio el resultado")
        hv = json.loads(of.read_text()).get("hv")
        if hv is None or hv != hv:      # jsonencode escribe null para NaN
            raise RunFailed("MATLAB devolvio un HV no finito")
        return float(hv)


def run_study(algo, ds, args, lock):
    outdir = Path(args.outdir)
    name = f"{STUDY_PREFIX}_{algo}_ds{ds}"
    nhs = SEARCH_NHIDDENS.get(ds, SEARCH_NHIDDENS_DEFAULT)
    maxfe = args.maxfe or SEARCH_MAXFE[ds]
    if not args.tune_n and not has_native_params(algo):
        print(f"SKIP  {name}: sin hiperparametros nativos y --no-tune-n (se usan los valores por defecto)")
        return
    if args.dry_run:
        n, p = POPSIZE, {}
        for nh in nhs:
            one_trial_nh(algo, ds, nh, n, maxfe, 0, p, args.gpu, args.timeout, True)
        return
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    outdir.mkdir(parents=True, exist_ok=True)
    study = optuna.create_study(study_name=name, direction="maximize",
                                storage=f"sqlite:///{outdir / (name + '.db')}", load_if_exists=True)
    previous = study.get_trials(deepcopy=False)
    done = sum(t.state == optuna.trial.TrialState.COMPLETE for t in previous)
    left = max(0, args.trials - done)
    study.sampler = optuna.samplers.TPESampler(seed=42 + len(previous), constant_liar=args.trial_jobs > 1)
    settings = {"maxfe": maxfe, "nhiddens": nhs, "problem": "MATLAB-SparseNN", "tune_n": bool(args.tune_n)}
    for k, v in settings.items():
        if not previous:
            study.set_user_attr(k, v)
        elif study.user_attrs.get(k) != v:
            print(f"ERROR {name}: se inicio con {k}={study.user_attrs.get(k)}, no {v}", file=sys.stderr)
            return

    def objective(trial):
        n, p = suggest(trial, algo, args.tune_n)
        with ThreadPoolExecutor(max_workers=len(nhs)) as ex:
            futs = [ex.submit(one_trial_nh, algo, ds, nh, n, maxfe, trial.number, p, args.gpu, args.timeout, False)
                    for nh in nhs]
            hvs = [f.result() for f in futs]
        mean = sum(hvs) / len(hvs)
        print(f"[{name}] trial {trial.number} N={n} {p} HVs={[round(h, 4) for h in hvs]} mean={mean:.4f}",
              file=sys.stderr, flush=True)
        return mean

    study.optimize(objective, n_trials=left, n_jobs=args.trial_jobs, catch=(RunFailed,))
    states = [t.state for t in study.trials]
    ok = states.count(optuna.trial.TrialState.COMPLETE)
    if ok == 0:
        print(f"FAIL  {name}: ningun trial termino")
    else:
        print(f"DONE  {name}  trials={ok} mean_HV={study.best_value:.6f}")


def best_for(algo, ds, args):
    name = f"{STUDY_PREFIX}_{algo}_ds{ds}"
    db = Path(args.outdir) / (name + ".db")
    if not db.exists():
        return None
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.load_study(study_name=name, storage=f"sqlite:///{db}")
    return study.best_trial if any(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials) else None


def run_final(algo, ds, args):
    maxfe = args.maxfe or FINAL_MAXFE[ds]
    bt = best_for(algo, ds, args)
    if bt is None:
        if (args.tune_n or has_native_params(algo)) and not args.dry_run:
            print(f"FALTA  {algo} ds{ds}: sin busqueda terminada en {args.outdir}; se omite", file=sys.stderr)
            return
        n, p = POPSIZE, {}          # sin hiperparametros y --no-tune-n: valores por defecto
    else:
        n, p = params_from_best(algo, bt.params)
    outdir = Path(args.final_dir) / f"ds{ds}_{algo.lower()}_matlab"
    outdir.mkdir(parents=True, exist_ok=True) if not args.dry_run else None
    pf = outdir / "params.json"
    if not args.dry_run:
        pf.write_text(json.dumps({"N": n, **p, "maxfe": maxfe}))
    stmt = (f"ann_final({q(algo)},{ds},{FINAL_NHIDDEN},{n},{maxfe},{args.seed},{args.runs},"
            f"{q(pf)},{q(outdir)},{int(args.gpu)});")
    try:
        run_matlab(stmt, 0, args.dry_run)
        print(f"DONE  {algo} ds{ds}  N={n} {p} -> {outdir}")
    except RunFailed as e:
        print(f"FAIL  {algo} ds{ds}: {e}", file=sys.stderr)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["listar", "verificar", "busqueda", "tablas", "finales"])
    ap.add_argument("--algos", nargs="+", default=ALGOS)
    ap.add_argument("--datasets", nargs="+", type=int, default=DATASETS)
    ap.add_argument("--trials", type=int, default=60, help="trials totales por estudio (default 60)")
    ap.add_argument("--jobs", type=int, default=1, help="estudios (busqueda) o combinaciones (finales) en paralelo")
    ap.add_argument("--trial-jobs", type=int, default=1, help="trials en paralelo dentro de un estudio")
    ap.add_argument("--timeout", type=int, default=0, help="segundos maximos por proceso MATLAB de la busqueda (0 = sin limite)")
    ap.add_argument("--maxfe", type=int, default=0, help="reemplaza los maxFE (pruebas cortas)")
    ap.add_argument("--runs", type=int, default=31)
    ap.add_argument("--seed", type=int, default=50, help="semilla de la primera corrida final (default 50: semillas 50-80)")
    ap.add_argument("--no-tune-n", dest="tune_n", action="store_false",
                    help="no buscar N (queda en 100): MOEACKF, PMMOEA, SPARSEEA2 y SLMEA no tendran busqueda")
    ap.add_argument("--gpu", action="store_true", help="SLMEA con useGPU=1 (unica rama GPU del codigo original)")
    ap.add_argument("--outdir", default=str(ROOT / "bo_results" / "cluster_matlab"))
    ap.add_argument("--final-dir", default=str(ROOT / "results_matlab"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    combos = enabled_combos(args.algos, args.datasets)
    if args.cmd == "listar":
        print(f"{len(combos)} combinaciones (algorithms.sh):")
        for a, d in combos:
            nhs = SEARCH_NHIDDENS.get(d, SEARCH_NHIDDENS_DEFAULT)
            nat = "N + nativos" if has_native_params(a) else "solo N"
            print(f"  {a:11s} ds{d}  busqueda maxFE={args.maxfe or SEARCH_MAXFE[d]} ocultas={nhs}  "
                  f"finales maxFE={args.maxfe or FINAL_MAXFE[d]} ({nat})")
        return
    if args.cmd == "verificar":
        # Prueba corta en MATLAB real (matlab/ann_selfcheck.m); hacerla antes de lanzar nada.
        run_matlab(f"ann_selfcheck({int(args.gpu)});", 0, args.dry_run)
        return
    if args.cmd == "tablas":
        table = {}
        for a, d in combos:
            bt = best_for(a, d, args)
            if bt is not None:
                n, p = params_from_best(a, bt.params)
                table[f"{a}_ds{d}"] = {"hv": bt.value, "N": n, **p}
        out = ROOT / "params_table_matlab.json"
        out.write_text(json.dumps(table, indent=2))
        print(f"{len(table)} estudios -> {out}")
        return
    lock = threading.Lock()
    with ThreadPoolExecutor(max_workers=args.jobs) as ex:
        if args.cmd == "busqueda":
            list(ex.map(lambda c: run_study(c[0], c[1], args, lock), combos))
        else:
            list(ex.map(lambda c: run_final(c[0], c[1], args), combos))


if __name__ == "__main__":
    main()
