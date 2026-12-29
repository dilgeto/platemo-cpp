#!/usr/bin/env bash
# run_bayesian_search.sh
# Lanza un estudio Optuna independiente por cada combinación (algo × dataset × arquitectura)
# usando GNU parallel. Cada estudio tiene su propia SQLite DB → sin contención de escritura.
# Retomar estudios interrumpidos: volver a ejecutar con OUTDIR=<carpeta anterior>.
#
# Arquitecturas disponibles (solo accuracy — las variantes ROC/AUC fueron excluidas):
#   1 — Accuracy + 2 output neurons + Poisson encoder + classification (WTA) decoder
#   2 — Accuracy + 2 output neurons + TTFS encoder + classification (WTA) decoder
#
# PROBLEM=SparseNN lanza la búsqueda de la línea base ANN: estudios `ann_bo_<ALGO>_ds<DS>`, sin
# arquitectura ni wScale ni parámetros Poisson (solo los hiperparámetros de los operadores).
# Usar un OUTDIR propio (p. ej. bo_results/cluster_ann).
#
# PROBLEM=SparseLIF (Sparse_NN con neuronas LIF, snnTorch): estudios `lif_bo_<ALGO>_ds<DS>`, mismo espacio
# que la ANN. LIF_ENCODER (current) y LIF_SLOPE (5) quedan fijos por estudio; un proceso usa 1 hebra, así que
# hay JOBS × TRIAL_JOBS × (nº de tamaños de red) procesos a la vez. LIF_PYTHON: intérprete con torch y snntorch.
#
# Dentro de cada trial, el script Python evalúa el candidato con múltiples nHidden
# (20, 100, 200) y retorna el HV medio — los hiperparámetros elegidos son robustos
# a distintos tamaños de red oculta.
set -euo pipefail

# ── Combinatorias a explorar ───────────────────────────────────────────────
# Disponibles (ver algorithms.sh): SNSGAII MOEACKF TSSPARSEEA PMMOEA DKCA
# Se pueden fijar sin editar el script, p. ej.:
#   ALGOS_LIST="TSSPARSEEA PMMOEA DKCA" DATASETS_LIST="1 2 3 4" ./run_bayesian_search.sh
# Las combinaciones no habilitadas en algorithms.sh (p. ej. DKCA en ds4) se omiten.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=algorithms.sh
source "$SCRIPT_DIR/algorithms.sh"
read -ra ALGOS <<< "${ALGOS_LIST:-SNSGAII}"
read -ra DATASETS <<< "${DATASETS_LIST:-1}"
# La arquitectura es un hiperparámetro dentro de cada trial (no una dimensión de estudio).

# ── Configuración por estudio ──────────────────────────────────────────────
POPSIZE=${POPSIZE:-100}   # tamaño de población MOEA por trial interno
MAXFE=${MAXFE:-200}       # presupuesto total de evaluaciones de función (mismo valor para todos los nhidden)
TRIALS=${TRIALS:-1}       # trials Optuna por estudio            (pruebas: 10   | producción: 50)
MODE=${MODE:-mixed}       # continuous | discrete | mixed
TIMEOUT=${TIMEOUT:-0}     # segundos máx por corrida; 0 = sin límite
JOBS=${JOBS:-1}           # estudios en paralelo — 1 por combinación
TRIAL_JOBS=${TRIAL_JOBS:-1}  # trials en paralelo dentro de cada estudio
PROBLEM=${PROBLEM:-SparseSNN}   # SparseSNN | SparseNN (línea base ANN) | SparseLIF
case "$PROBLEM" in SparseSNN) STUDY_PREFIX=snn_bo ;; SparseNN) STUDY_PREFIX=ann_bo ;;
    SparseLIF) STUDY_PREFIX=lif_bo ;;
    *) echo "ERROR: PROBLEM debe ser SparseSNN, SparseNN o SparseLIF" >&2; exit 1 ;; esac
NHIDDENS_LIST="${NHIDDENS_LIST:-20 40 80}"  # redes por trial (ds9-ds11 con SLMEA: "20")
[[ "$PROBLEM" == SparseLIF ]] && OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-3} # threads OpenMP por proceso C++: 8 estudios × 25 = 200 threads totales
LIF_ENCODER=${LIF_ENCODER:-current}
LIF_SLOPE=${LIF_SLOPE:-5}

# ── Paths ──────────────────────────────────────────────────────────────────
VENV="${VENV:-$SCRIPT_DIR/../.venv/bin/python}"
# Para reanudar, volver a lanzar con el mismo OUTDIR: TRIALS es el total por estudio.
OUTDIR="${OUTDIR:-$SCRIPT_DIR/bo_results/$(date +%Y%m%d_%H%M%S)}"
if [[ "$PROBLEM" == SparseLIF ]]; then
    source "$SCRIPT_DIR/lif/entorno.sh"
fi

mkdir -p "$OUTDIR"

# ── Función por estudio ────────────────────────────────────────────────────
run_one_study() {
    local algo=$1 ds=$2
    local study_name="${STUDY_PREFIX}_${algo}_ds${ds}"
    local storage="sqlite:///${OUTDIR}/${study_name}.db"
    local logfile="${OUTDIR}/${study_name}.log"

    "$VENV" "$SCRIPT_DIR/bayesian_search.py" \
        --problem   "$PROBLEM"     \
        --algo      "$algo"        \
        --dataset   "$ds"          \
        --popsize   "$POPSIZE"     \
        --maxfe      "$MAXFE"      \
        --trials    "$TRIALS"      \
        --mode      "$MODE"        \
        --timeout   "$TIMEOUT"     \
        --study     "$study_name"  \
        --storage   "$storage"     \
        --jobs      "$TRIAL_JOBS"  \
        --nhiddens  $NHIDDENS_LIST \
        --lif-encoder "$LIF_ENCODER" --lif-slope "$LIF_SLOPE" \
        >> "$logfile" 2>&1

    local exit_code=$?
    if [[ $exit_code -eq 0 ]]; then
        local best_hv
        best_hv=$(grep -oP '^\s+Mean HV = \K[\d.eE+\-]+' "$logfile" | tail -1)
        echo "DONE  $study_name  mean_HV=${best_hv:-N/A}"
    else
        echo "FAIL  $study_name  (exit $exit_code) → see $logfile"
    fi
}
export -f run_one_study
export PROBLEM STUDY_PREFIX VENV SCRIPT_DIR POPSIZE MAXFE TRIALS MODE TIMEOUT OUTDIR TRIAL_JOBS NHIDDENS_LIST LIF_ENCODER LIF_SLOPE

# ── Lanzamiento ────────────────────────────────────────────────────────────
STUDIES_FILE="$OUTDIR/studies_$$.txt"   # por lanzamiento: OUTDIR puede compartirse
: > "$STUDIES_FILE"
for a in "${ALGOS[@]}"; do
    for d in "${DATASETS[@]}"; do
        if algo_supports "$a" "$d"; then echo "$a $d" >> "$STUDIES_FILE"
        else echo "AVISO: $a no está habilitado para ds$d (ver algorithms.sh); se omite." >&2; fi
    done
done
total=$(wc -l < "$STUDIES_FILE")
[[ "$total" -gt 0 ]] || { echo "ERROR: ninguna combinación habilitada." >&2; exit 1; }
echo "Output directory : $OUTDIR"
echo "Studies          : $total  (combinaciones habilitadas en algorithms.sh)"
echo "Parallel jobs    : $JOBS"
echo "Trials per study : $TRIALS  ($TRIAL_JOBS en paralelo, MAXFE=$MAXFE, POPSIZE=$POPSIZE, mode=$MODE)"
echo "Problema         : $PROBLEM"
if [[ "$PROBLEM" == SparseSNN ]]; then echo "Arquitectura     : hiperparámetro por trial (1=Acc/Poisson, 2=Acc/TTFS)"; fi
echo "nHidden por trial: $NHIDDENS_LIST (HV medio de los tamaños)"
echo ""

parallel --jobs "$JOBS" --bar --colsep ' ' \
    run_one_study {1} {2} :::: "$STUDIES_FILE"

# ── Resumen ────────────────────────────────────────────────────────────────
echo ""
echo "=== Summary ==="
for logfile in "$OUTDIR"/*.log; do
    study=$(basename "$logfile" .log)
    best_hv=$(grep -oP '^\s+Mean HV = \K[\d.eE+\-]+' "$logfile" | tail -1 || true)
    echo "  $study: HV=${best_hv:-N/A}"
done
echo ""
echo "Logs y DBs en $OUTDIR/"
