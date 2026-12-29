#!/usr/bin/env python3
"""
extract_best_params.py

Reads Optuna SQLite DBs from a BO results directory and generates a bash
params_table.sh with a get_params(algo, ds, nh) function that returns
the optimal hyperparameter CLI flags for that combination.

Usage:
    python extract_best_params.py <bo_results_dir> [--out params_table.sh]

Then in run_experiments.sh:
    PARAMS_TABLE=./params_table.sh bash run_experiments.sh
"""

import argparse
import re
import sys
from pathlib import Path


# Debe coincidir con ARCHITECTURES de bayesian_search.py (únicas dos arquitecturas:
# ambas con precisión y 2 neuronas de salida; difieren solo en el encoder).
ARCHITECTURES = {
    1: dict(fitness_mode="accuracy", binary_outputs=2, encoder="poisson"),
    2: dict(fitness_mode="accuracy", binary_outputs=2, encoder="ttfs"),
}


def parse_study_name(name: str, prefix: str = "snn_bo"):
    """Parse '<prefix>_<ALGO>_ds<DS>' → (algo, ds) or None."""
    m = re.match(re.escape(prefix) + r"_(\w+)_ds(\d+)$", name)
    return (m.group(1), m.group(2)) if m else None


def params_to_flags(params: dict) -> str:
    """Convert Optuna best_trial.params dict to platemo_cpp CLI flags string.

    dt/encoding_duration/extra_eval are intentionally NOT emitted here: they are
    fixed simulation constants (not searched, see bayesian_search.py), applied
    uniformly by run_experiments.sh's global DT/ENCODING_DUR/EVAL_DUR — which
    override anything in this string, so a combination-specific dt can never
    sneak back in. params.get() (not params[]) keeps this working against older
    study DBs that still have those keys; they're simply ignored.
    """
    arch_id = params.get("architecture", 1)
    arch    = ARCHITECTURES[arch_id]

    s_lower = params["sLower"]
    s_gap   = params["sGap"]
    s_upper = min(s_lower + s_gap, 1.0)

    parts = [
        f"--fitness-mode {arch['fitness_mode']}",
        f"--binary-outputs {arch['binary_outputs']}",
        f"--encoder {arch['encoder']}",
        f"--disC {params['disC']}",
        f"--disM {params['disM']}",
        f"--proM {params['proM']}",
        f"--disSM {params['disSM']}",
        f"--proSM {params['proSM']}",
        f"--sLower {s_lower}",
        f"--sUpper {s_upper:.4f}",
        f"--wscale {params['wScale']}",
    ]
    if arch["encoder"] == "poisson":
        parts += [
            f"--max-rate {params['max_rate']}",
            f"--refractory-period {params['refractory_period']}",
        ]
    return " ".join(parts)


def params_to_flags_ann(params: dict) -> str:
    """Flags de SparseNN: solo los hiperparámetros de los operadores (no hay arquitectura,
    wScale ni parámetros de simulación/Poisson)."""
    s_lower = params["sLower"]
    s_upper = min(s_lower + params["sGap"], 1.0)
    return " ".join([
        f"--disC {params['disC']}",
        f"--disM {params['disM']}",
        f"--proM {params['proM']}",
        f"--disSM {params['disSM']}",
        f"--proSM {params['proSM']}",
        f"--sLower {s_lower}",
        f"--sUpper {s_upper:.4f}",
    ])


def main():
    parser = argparse.ArgumentParser(
        description="Generate params_table.sh from Optuna BO study databases"
    )
    parser.add_argument("bo_dirs", nargs="+",
                        help="Directories containing *.db Optuna study files. If the same study "
                             "(algorithm and dataset) appears in several, the last directory wins")
    parser.add_argument("--out", default="params_table.sh",
                        help="Output bash file (default: params_table.sh)")
    parser.add_argument("--problem", choices=["SparseSNN", "SparseNN", "SparseLIF"], default="SparseSNN",
                        help="SparseNN lee los estudios ann_bo_* y escribe solo los flags de los "
                             "operadores; SparseLIF igual, con los estudios lif_bo_* "
                             "(default: SparseSNN, estudios snn_bo_*)")
    args = parser.parse_args()
    ann = args.problem != "SparseSNN"   # solo flags de operadores
    prefix = {"SparseSNN": "snn_bo", "SparseNN": "ann_bo", "SparseLIF": "lif_bo"}[args.problem]

    bo_dirs = [Path(d) for d in args.bo_dirs]
    for bo_dir in bo_dirs:
        if not bo_dir.is_dir():
            print(f"ERROR: '{bo_dir}' is not a directory", file=sys.stderr)
            sys.exit(1)
    dbs = [db for bo_dir in bo_dirs for db in sorted(bo_dir.glob("*.db"))]
    if not dbs:
        print(f"ERROR: no .db files found in {', '.join(map(str, bo_dirs))}", file=sys.stderr)
        sys.exit(1)

    try:
        import optuna
    except ImportError:
        print("ERROR: optuna not installed — pip install optuna", file=sys.stderr)
        sys.exit(1)

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    entries = {}
    failed  = []

    for db in dbs:
        study_name = db.stem
        parsed = parse_study_name(study_name, prefix)
        if not parsed:
            print(f"  SKIP (unrecognised name): {study_name}", file=sys.stderr)
            continue

        algo, ds = parsed
        try:
            study = optuna.load_study(
                study_name=study_name,
                storage=f"sqlite:///{db}",
            )
            bt    = study.best_trial
            flags = params_to_flags_ann(bt.params) if ann else params_to_flags(bt.params)
            entries[(algo, ds)] = (flags, bt.value)
            print(f"  OK   {study_name:<40s}  HV={bt.value:.6f}")
        except Exception as exc:
            print(f"  FAIL {study_name}: {exc}", file=sys.stderr)
            failed.append(study_name)

    if not entries:
        print("ERROR: no studies could be loaded", file=sys.stderr)
        sys.exit(1)

    # Generate params_table.sh
    out_path = Path(args.out)
    lines = [
        "# params_table.sh — auto-generated by extract_best_params.py — do not edit by hand",
        "# Source directories: " + ", ".join(str(d.resolve()) for d in bo_dirs),
        f"# Studies loaded   : {len(entries)}   failed: {len(failed)}",
        "#",
        "# Usage (standalone):",
        "#   source params_table.sh",
        "#   flags=$(get_params SNSGAII 1 10)",
        "#",
        "# Usage (with run_experiments.sh):",
        "#   PARAMS_TABLE=./params_table.sh bash run_experiments.sh",
        "",
        "get_params() {",
        '    case "${1}_${2}" in',
    ]

    for (algo, ds), (flags, hv) in sorted(entries.items()):
        key = f"{algo}_{ds}"
        lines.append(f"        {key})  # HV={hv:.6f}")
        lines.append(f'            echo "{flags}" ;;')

    lines += [
        "        *)  echo '' ;;",
        "    esac",
        "}",
        "",
    ]

    out_path.write_text("\n".join(lines) + "\n")
    print(f"\nWrote {len(entries)} entries → {out_path}")
    if failed:
        print(f"WARNING: {len(failed)} studies failed: {', '.join(failed)}")


if __name__ == "__main__":
    main()
