#!/usr/bin/env bash
# lanzar_faltantes.sh — completa combinaciones algoritmo × dataset que faltan.
#
# ALCANCE=reducido (por defecto): S-ECSO, S-NSGA-II, TS-SparseEA y PM-MOEA en ds1, ds2, ds3, ds4 y ds7.
#   Faltan 5 combinaciones: S-ECSO en ds1 y ds2; S-NSGA-II, TS-SparseEA y PM-MOEA en ds7.
# ALCANCE=ds1-4: S-ECSO en ds1 y ds2, y SparseEA2 en ds1, ds2, ds3 y ds4 (6 combinaciones).
# ALCANCE=todos: los 8 algoritmos en ds1-4, 7 y 8, con MOEA-CKF y SLMEA (lo que aún falta: SLMEA en ds1-4;
#   los demás algoritmos en ds7; ds8 con los 8, repitiendo S-ECSO). Equivale a completo + INCLUIR_CKF=1.
# ALCANCE=completo: los 8 algoritmos en ds1-4, 7 y 8 (sin ds5 ni ds6; DKCA no corre en ds4). Para ds8,
#   S-ECSO se repite porque su presupuesto anterior (10000) no alcanza para las sondas de los demás.
#   MOEA-CKF queda fuera salvo INCLUIR_CKF=1.
# Cada combinación necesita su búsqueda de hiperparámetros (60 trials) y sus 31 corridas finales.
#
# Uso (desde platemo-cpp, dentro de tmux):
#   ./lanzar_faltantes.sh listar      # qué falta y con qué presupuesto
#   ./lanzar_faltantes.sh busqueda    # búsqueda de todo lo que falta (con completo o todos: busqueda 1 y busqueda 2)
#   ./lanzar_faltantes.sh tablas      # genera params_table.sh (y params_table_ds8.sh si hay ds8)
#   ./lanzar_faltantes.sh finales     # 31 corridas de todo lo que falta, en una sola cola
#   DRY_RUN=1 ./lanzar_faltantes.sh busqueda     # imprime los comandos sin ejecutarlos
#
# Hebras: cada búsqueda ocupa JOBS × (nº de tamaños de red) × OMP_NUM_THREADS; se ajustan con
# T_DS1, T_DS2, T_DS7 (reducido). Se reanuda repitiendo el mismo comando (TRIALS es el total por estudio).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

DRY_RUN=${DRY_RUN:-0}
ALCANCE=${ALCANCE:-reducido}
INCLUIR_CKF=${INCLUIR_CKF:-0}
VENV=${VENV:-../.venv/bin/python}
BO_DIR=${BO_DIR:-$PWD/bo_results/cluster}
BO_DIR_DS8=${BO_DIR_DS8:-$PWD/bo_results/cluster_ds8}   # ds8 aparte: S-ECSO ya tiene un estudio de ds8 con otro presupuesto
FIN_DIR=${FIN_DIR:-$PWD/results_faltantes}

if [[ "$ALCANCE" == todos ]]; then ALCANCE=completo; INCLUIR_CKF=1; fi
case "$ALCANCE" in
reducido)
    FALTA_1="SECSO"; FALTA_2="SECSO"; FALTA_3=""; FALTA_4=""
    FALTA_7="SNSGAII TSSPARSEEA PMMOEA"; FALTA_8=""
    T_DS1=${T_DS1:-40}; T_DS2=${T_DS2:-40}; T_DS7=${T_DS7:-20}
    ;;
ds1-4)
    FALTA_1="SECSO SPARSEEA2"; FALTA_2="SECSO SPARSEEA2"; FALTA_3="SPARSEEA2"; FALTA_4="SPARSEEA2"
    FALTA_7=""; FALTA_8=""
    T_DS1=${T_DS1:-20}; T_DS2=${T_DS2:-20}; T_DS3=${T_DS3:-40}; T_DS4=${T_DS4:-28}
    ;;
completo)
    # Ya hechos (no se repiten): S-ECSO en ds1 y ds2, SparseEA2 en ds1-4.
    FALTA_1="SLMEA"; FALTA_2="SLMEA"; FALTA_3="SLMEA"; FALTA_4="SLMEA"
    FALTA_7="SNSGAII TSSPARSEEA PMMOEA DKCA SPARSEEA2 SLMEA"
    FALTA_8="SNSGAII TSSPARSEEA PMMOEA DKCA SECSO SPARSEEA2 SLMEA"
    if [[ "$INCLUIR_CKF" == 1 ]]; then
        FALTA_7="SNSGAII MOEACKF TSSPARSEEA PMMOEA DKCA SPARSEEA2 SLMEA"
        FALTA_8="SNSGAII MOEACKF TSSPARSEEA PMMOEA DKCA SECSO SPARSEEA2 SLMEA"
    fi
    T_DS1=${T_DS1:-20}; T_DS2=${T_DS2:-20}; T_DS3=${T_DS3:-40}; T_DS4=${T_DS4:-28}; T_DS7=${T_DS7:-6}
    ;;
*) echo "ALCANCE debe ser reducido, ds1-4, completo o todos" >&2; exit 1 ;;
esac

# Lanza una búsqueda en segundo plano: bo <ds> <maxFE> "<ocultas>" <hebras/proceso> "<algoritmos>" [trials en paralelo] [carpeta]
bo() {
    local ds=$1 fe=$2 nh=$3 t=$4 algos=$5 tj=${6:-1} out=${7:-$BO_DIR}
    [[ -n "$algos" ]] || return 0
    local n; n=$(wc -w <<< "$algos")
    local cmd=(env ALGOS_LIST="$algos" DATASETS_LIST="$ds" MAXFE="$fe" NHIDDENS_LIST="$nh" TRIALS=60 MODE=mixed
               JOBS="$n" TRIAL_JOBS="$tj" OMP_NUM_THREADS="$t" OMP_WAIT_POLICY=passive OUTDIR="$out" ./run_bayesian_search.sh)
    echo "+ ds$ds: ${cmd[*]}"
    if [[ "$DRY_RUN" != 1 ]]; then "${cmd[@]}" & fi
}

# Lanza las 31 corridas de una combinación y espera: fin <ds> "<algoritmos>" <tabla de parámetros>
fin() {
    local ds=$1 algos=$2 tabla=$3
    [[ -n "$algos" ]] || return 0
    local cmd=(env ALGOS_LIST="$algos" DATASETS_LIST="$ds" NHIDDENS_LIST=40 RUNS=31 JOBS=90 OMP_THREADS=5
               OMP_WAIT_POLICY=passive PARAMS_TABLE="$tabla" OUTDIR="$FIN_DIR" ./run_experiments.sh)
    echo "+ ds$ds: ${cmd[*]}"
    if [[ "$DRY_RUN" != 1 ]]; then "${cmd[@]}"; fi
}

case "${1:-}" in
listar)
    echo "ALCANCE=$ALCANCE"
    printf '%-4s %-8s %-11s %s\n' ds "maxFE" ocultas "algoritmos que faltan (búsqueda + 31 corridas)"
    for fila in "1 9900 20_40_80" "2 11500 20_40_80" "3 13900 20_40_80" "4 28300 20_40_80" "7 10000 20_40_80" "8 30000 20_40"; do
        set -- $fila; v=FALTA_$1
        if [[ -n "${!v}" ]]; then printf '%-4s %-8s %-11s %s\n' "$1" "$2" "${3//_/ }" "${!v}"; fi
    done
    echo "(las corridas finales usan 40 ocultas y los maxFE de run_experiments.sh)"
    ;;
busqueda)
    if [[ "$ALCANCE" != completo ]]; then
        # reducido: 1×3×T_DS1 + 1×3×T_DS2 + 3×3×T_DS7 = 420 hebras con los valores por defecto
        # ds1-4: 2×3×20 + 2×3×20 + 1×3×40 + 1×3×28 = 444 hebras
        bo 1 9900  "20 40 80" "$T_DS1" "$FALTA_1"
        bo 2 11500 "20 40 80" "$T_DS2" "$FALTA_2"
        bo 3 13900 "20 40 80" "${T_DS3:-40}" "$FALTA_3"
        bo 4 28300 "20 40 80" "${T_DS4:-28}" "$FALTA_4"
        bo 7 10000 "20 40 80" "${T_DS7:-20}" "$FALTA_7"
    else
        case "${2:-}" in
        1)  # SLMEA en ds1-4: 3×(20+20+40+28) = 324 hebras; ds7 con 7 estudios × 3 × 6 = 126: 450 en total
            bo 1 9900  "20 40 80" "$T_DS1" "$FALTA_1"
            bo 2 11500 "20 40 80" "$T_DS2" "$FALTA_2"
            bo 3 13900 "20 40 80" "$T_DS3" "$FALTA_3"
            bo 4 28300 "20 40 80" "$T_DS4" "$FALTA_4"
            bo 7 10000 "20 40 80" "$T_DS7" "$FALTA_7"
            ;;
        2)  # ds8, con 20 y 40 ocultas: 7×2×30 = 420 hebras. Con MOEA-CKF (INCLUIR_CKF=1) va aparte, con 4 trials
            # en paralelo (su SVD es serial y es lo más lento), y los demás bajan a 20 hebras (440 en total).
            if [[ "$INCLUIR_CKF" == 1 ]]; then
                bo 8 30000 "20 40" 20 "${FALTA_8/MOEACKF /}" 1 "$BO_DIR_DS8"
                bo 8 30000 "20 40" 20 "MOEACKF" 4 "$BO_DIR_DS8"
            else
                bo 8 30000 "20 40" 30 "$FALTA_8" 1 "$BO_DIR_DS8"
            fi
            ;;
        *)  echo "con ALCANCE=completo: $0 busqueda 1|2" >&2; exit 1 ;;
        esac
    fi
    wait
    ;;
tablas)
    # Una sola tabla: si hay ds8, su carpeta va al final para que prevalezca (S-ECSO ds8 tiene dos estudios).
    dirs=("$BO_DIR"); if [[ -n "$FALTA_8" ]]; then dirs+=("$BO_DIR_DS8"); fi
    cmd=("$VENV" extract_best_params.py "${dirs[@]}" --out params_table.sh)
    echo "+ ${cmd[*]}"; if [[ "$DRY_RUN" != 1 ]]; then "${cmd[@]}" | tail -3; fi
    ;;
finales)
    # Una sola cola con todas las combinaciones, de mayor a menor costo (carga constante: tiempos comparables).
    lineas=""
    for ds in 3 8 4 1 2 7; do
        v=FALTA_$ds; algos=${!v}
        [[ -n "$algos" ]] || continue
        if [[ "$ds" == 8 && "$algos" == *MOEACKF* ]]; then algos="MOEACKF ${algos/MOEACKF /}"; fi   # la más lenta, primero
        for a in $algos; do lineas+="$a $ds"$'\n'; done
    done
    COMBOS="$FIN_DIR/combos_$(date +%Y%m%d_%H%M%S).txt"
    echo "Cola de $(grep -c . <<< "$lineas") combinaciones, 31 corridas cada una:"; sed 's/^/  /' <<< "${lineas%$'\n'}"
    if [[ "$DRY_RUN" != 1 ]]; then mkdir -p "$FIN_DIR"; printf '%s' "$lineas" > "$COMBOS"; fi
    cmd=(env COMBOS_FILE="$COMBOS" NHIDDENS_LIST=40 RUNS=31 JOBS=90 OMP_THREADS=5 OMP_WAIT_POLICY=passive
         PARAMS_TABLE="$PWD/params_table.sh" OUTDIR="$FIN_DIR" ./run_experiments.sh)
    echo "+ ${cmd[*]}"
    if [[ "$DRY_RUN" != 1 ]]; then "${cmd[@]}"; fi
    echo "Para ordenarlas (una sola carpeta con fecha en $FIN_DIR):"
    if [[ -n "$FALTA_8" ]]; then
        echo "  python3 tools/organizar_resultados.py --agregar $FIN_DIR/<carpeta> --datasets 1 2 3 4 7"
        echo "  python3 tools/organizar_resultados.py --agregar $FIN_DIR/<carpeta> --datasets 8 --destino normal_results_ds8   # no pisa S-ECSO con 10000"
    else
        echo "  python3 tools/organizar_resultados.py --agregar $FIN_DIR/<carpeta>"
    fi
    ;;
*)
    sed -n '2,23p' "$0" | sed 's/^# \{0,1\}//'
    exit 1
    ;;
esac
