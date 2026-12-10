#!/usr/bin/env bash
# run_bayesian_search_slurm.sh
# Envía un SLURM array job de 8 tareas: una por (algo × dataset).
# Cada tarea corre bayesian_search.py de forma independiente con su propia SQLite DB.
# La arquitectura es un hiperparámetro interno al trial (no una dimensión de estudio).
# Dentro de cada trial se evalúan múltiples nHidden (20, 100, 200) — HV medio.
#
# Uso:
#   sbatch run_bayesian_search_slurm.sh
#
# Seguimiento:
#   squeue -u $USER
#   cat bo_results/slurm_<JOBID>/*.log
#
# Para reanudar estudios interrumpidos, volver a ejecutar sbatch (load_if_exists=True).

#SBATCH --job-name=snn_bo
#SBATCH --array=0-7
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=24:00:00
#SBATCH --output=bo_results/slurm_%A/task_%a.log
#SBATCH --error=bo_results/slurm_%A/task_%a.err

set -euo pipefail

# ── Tabla de combinaciones ─────────────────────────────────────────────────
# Se arma con las combinaciones habilitadas en algorithms.sh para los algoritmos de
# ALGOS (por defecto los de la tesis: 2 algoritmos × ds1-4 = 8 tareas, índices 0-7).
# Para otros algoritmos hay que fijar ALGOS y el tamaño del arreglo al enviar:
#   ALGOS="SNSGAII MOEACKF TSSPARSEEA PMMOEA DKCA" sbatch --array=0-18 run_bayesian_search_slurm.sh
# (con esos cinco: 8 + 4 + 4 + 3 = 19 combinaciones; DKCA queda sin ds4).
# Para ver las combinaciones y el índice final:  ./list_combinations.sh [ALGOS...]
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=algorithms.sh
source "$SCRIPT_DIR/algorithms.sh"
ALGO_LIST=${ALGOS:-"SNSGAII MOEACKF"}
ALGOS=()
DATASETS=()
for a in $ALGO_LIST; do
    for d in 1 2 3 4 5 6; do
        # El orden de la tesis (ds1-4) se conserva; ds5/ds6 no se buscan.
        [[ $d -le 4 ]] && algo_supports "$a" "$d" && { ALGOS+=("$a"); DATASETS+=("$d"); }
    done
done

# ── Configuración del estudio ──────────────────────────────────────────────
POPSIZE=100    # debe coincidir con run_bayesian_search.sh
MAXFE=5000
TRIALS=50
MODE=discrete
TIMEOUT=7200

# ── Paths ──────────────────────────────────────────────────────────────────
OUTDIR="$SCRIPT_DIR/bo_results/slurm_${SLURM_ARRAY_JOB_ID:-local}"

mkdir -p "$OUTDIR"

# ── Selección de combinación según índice de tarea ─────────────────────────
TASK=${SLURM_ARRAY_TASK_ID:-0}
if [[ $TASK -ge ${#ALGOS[@]} ]]; then
    echo "Tarea $TASK fuera de rango: hay ${#ALGOS[@]} combinaciones (índices 0-$(( ${#ALGOS[@]} - 1 )))." >&2
    exit 1
fi
ALGO=${ALGOS[$TASK]}
DS=${DATASETS[$TASK]}

STUDY="snn_bo_${ALGO}_ds${DS}"
STORAGE="sqlite:///${OUTDIR}/${STUDY}.db"

echo "Task $TASK: $ALGO | dataset=$DS"
echo "Study   : $STUDY"
echo "Storage : $STORAGE"
echo "Output  : $OUTDIR"

# ── Ejecución del estudio ──────────────────────────────────────────────────
python "$SCRIPT_DIR/bayesian_search.py" \
    --algo      "$ALGO"     \
    --dataset   "$DS"       \
    --popsize   "$POPSIZE"  \
    --maxfe     "$MAXFE"    \
    --trials    "$TRIALS"   \
    --mode      "$MODE"     \
    --timeout   "$TIMEOUT"  \
    --study     "$STUDY"    \
    --storage   "$STORAGE"  \
    --jobs      1
