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
#   ./lanzar_faltantes.sh ann-busqueda # búsqueda de hiperparámetros ANN (SparseNN) de toda la matriz habilitada (47 estudios)
#   ./lanzar_faltantes.sh ann-tablas  # genera params_table_ann.sh con los mejores trials de la búsqueda ANN
#   ./lanzar_faltantes.sh ann         # 31 corridas ANN de toda la matriz habilitada en ds1-4, 7 y 8 (con params_table_ann.sh si existe)
#   ./lanzar_faltantes.sh ann-sin-grad # control: lo mismo que `ann` pero SIN la época de backprop (--no-finetune), con los
#                                      # parámetros por defecto de cada algoritmo; salida en results_ann_sin_gradiente/
#   ./lanzar_faltantes.sh lif-busqueda # SparseLIF (LIF + snnTorch): búsqueda de las 47 combinaciones, estudios lif_bo_*
#   ./lanzar_faltantes.sh lif-tablas  # genera params_table_lif.sh
#   ./lanzar_faltantes.sh lif         # 31 corridas LIF (con params_table_lif.sh; sin ella se detiene)
#   ./lanzar_faltantes.sh lif-sin-grad # control: LIF sin gradiente, con los MISMOS hiperparámetros que `lif`
#     LIF_JOBS (288) corridas simultáneas, LIF_TJ (4) trials en paralelo, LIF_ENCODER (current), ANN_DS/ANN_ALGOS acotan.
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
FIN_DIR=${FIN_DIR:-$PWD/results_tesis/origen/results_faltantes}
ANN_DIR=${ANN_DIR:-$PWD/results_ann}
ANN_BO_DIR=${ANN_BO_DIR:-$PWD/bo_results/cluster_ann}   # estudios ann_bo_<ALGO>_ds<DS>
ANN_TABLA=${ANN_TABLA:-$PWD/params_table_ann.sh}
export LIF_ENCODER=${LIF_ENCODER:-current}
lif_suf=""; [[ "$LIF_ENCODER" == current ]] || lif_suf="_$LIF_ENCODER"   # cada entrada en sus propias carpetas
LIF_DIR=${LIF_DIR:-$PWD/results_lif$lif_suf}
LIF_SG_DIR=${LIF_SG_DIR:-$PWD/results_lif_sin_gradiente$lif_suf}
LIF_BO_DIR=${LIF_BO_DIR:-$PWD/bo_results/cluster_lif$lif_suf}
LIF_TABLA=${LIF_TABLA:-$PWD/params_table_lif$lif_suf.sh}
LIF_JOBS=${LIF_JOBS:-288}
source ./algorithms.sh   # algo_supports: qué algoritmo está habilitado en qué dataset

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
    echo "  python3 tools/organizar_resultados.py --agregar $FIN_DIR/<carpeta>   # a results_tesis/principal (ds8 incluido)"
    ;;
ann-busqueda|lif-busqueda)
    # Búsqueda bayesiana de la línea base ANN (SparseNN), independiente de ALCANCE: mismo diseño que la SNN (60 trials,
    # modo mixed, mismos maxFE por dataset, HV medio de 20/40/80 ocultas; ds8 con 20 y 40), pero solo con los
    # hiperparámetros de los operadores (sin arquitectura, wScale ni parámetros Poisson). Estudios ann_bo_* en ANN_BO_DIR.
    # La ANN no escala con hebras: OMP_NUM_THREADS=1 y el paralelismo viene de los estudios, los tamaños de red y
    # ANN_TJ (trials en paralelo): con los valores por defecto ~400 procesos. MOEA-CKF en ds8 va aparte con más
    # trials en paralelo (su SVD es serial y es lo más lento). ANN_DS y ANN_ALGOS acotan el alcance.
    ANN_ALGOS=${ANN_ALGOS:-"MOEACKF SNSGAII TSSPARSEEA PMMOEA DKCA SECSO SPARSEEA2 SLMEA"}
    ANN_TJ=${ANN_TJ:-3}; problema=SparseNN; bo_dir=$ANN_BO_DIR
    # LIF: (39 estudios × 3 redes + 8 × 2 en ds8) × LIF_TJ = 532 procesos de 1 hebra con LIF_TJ=4
    if [[ "$1" == lif-busqueda ]]; then ANN_TJ=${LIF_TJ:-4}; problema=SparseLIF; bo_dir=$LIF_BO_DIR; export LIF_MAX_ELEMS=${LIF_MAX_ELEMS:-5e6}; fi
    bo_ann() {   # bo_ann <ds> <maxFE> "<ocultas>" <trials en paralelo> "<algoritmos>"
        local ds=$1 fe=$2 nh=$3 tj=$4 algos=$5 sel="" a
        for a in $algos; do if algo_supports "$a" "$ds"; then sel+="$a "; fi; done
        [[ -n "$sel" ]] || return 0
        local cmd=(env PROBLEM="$problema" ALGOS_LIST="${sel% }" DATASETS_LIST="$ds" MAXFE="$fe" NHIDDENS_LIST="$nh" TRIALS=60
                   MODE=mixed JOBS="$(wc -w <<< "$sel")" TRIAL_JOBS="$tj" OMP_NUM_THREADS=1 OUTDIR="$bo_dir" ./run_bayesian_search.sh)
        echo "+ ds$ds: ${cmd[*]}"
        if [[ "$DRY_RUN" != 1 ]]; then "${cmd[@]}" & fi
    }
    for fila in "1 9900" "2 11500" "3 13900" "4 28300" "7 10000"; do
        set -- $fila
        if [[ " ${ANN_DS:-1 2 3 4 7 8} " == *" $1 "* ]]; then bo_ann "$1" "$2" "20 40 80" "$ANN_TJ" "$ANN_ALGOS"; fi
    done
    if [[ " ${ANN_DS:-1 2 3 4 7 8} " == *" 8 "* ]]; then
        bo_ann 8 30000 "20 40" "$ANN_TJ" "${ANN_ALGOS/MOEACKF/}"
        if [[ " $ANN_ALGOS " == *" MOEACKF "* ]]; then bo_ann 8 30000 "20 40" 6 "MOEACKF"; fi
    fi
    wait
    ;;
lif-tablas)
    cmd=("$VENV" extract_best_params.py "$LIF_BO_DIR" --problem SparseLIF --out "$LIF_TABLA")
    echo "+ ${cmd[*]}"; if [[ "$DRY_RUN" != 1 ]]; then "${cmd[@]}" | tail -3; fi
    ;;
lif|lif-sin-grad)
    # 31 corridas de SparseLIF en una sola cola. El control sin gradiente usa la misma tabla (busco solo con gradiente):
    # así la única diferencia entre ambos es la época de gradiente.
    if [[ "$1" == lif-sin-grad ]]; then NO_FINETUNE=true; dir=$LIF_SG_DIR; dest=lif_sin_gradiente$lif_suf
    else NO_FINETUNE=false; dir=$LIF_DIR; dest=lif_results$lif_suf; fi
    if [[ ! -f "$LIF_TABLA" && "${LIF_SIN_TABLA:-0}" != 1 && "$DRY_RUN" != 1 ]]; then
        echo "ERROR: falta $LIF_TABLA (lif-busqueda y lif-tablas). Con LIF_SIN_TABLA=1 se usan los valores por defecto." >&2; exit 1
    fi
    lineas=""
    for ds in ${ANN_DS:-3 8 4 1 2 7}; do
        for a in ${ANN_ALGOS:-MOEACKF SNSGAII TSSPARSEEA PMMOEA DKCA SECSO SPARSEEA2 SLMEA}; do
            if algo_supports "$a" "$ds"; then lineas+="$a $ds"$'\n'; fi
        done
    done
    COMBOS="$dir/combos_$(date +%Y%m%d_%H%M%S).txt"
    echo "Cola LIF de $(grep -c . <<< "$lineas") combinaciones, 31 corridas cada una:"; sed 's/^/  /' <<< "${lineas%$'\n'}"
    if [[ "$DRY_RUN" != 1 ]]; then mkdir -p "$dir"; printf '%s' "$lineas" > "$COMBOS"; fi
    tabla=""; [[ -f "$LIF_TABLA" ]] && tabla="$LIF_TABLA"
    cmd=(env PROBLEM=SparseLIF NO_FINETUNE="$NO_FINETUNE" COMBOS_FILE="$COMBOS" NHIDDENS_LIST=40 RUNS=31 JOBS="$LIF_JOBS"
         OMP_THREADS=1 LIF_THREADS=1 LIF_MAX_ELEMS="${LIF_MAX_ELEMS:-5e6}" OMP_WAIT_POLICY=passive
         PARAMS_TABLE="$tabla" OUTDIR="$dir" ./run_experiments.sh)
    echo "+ ${cmd[*]}"
    if [[ "$DRY_RUN" != 1 ]]; then "${cmd[@]}"; fi
    echo "Para ordenarlas (con --destino: sin él irían a principal/, encima de la SNN):"
    echo "  python3 tools/organizar_resultados.py --agregar $dir/<carpeta> --datasets 1 2 3 4 7 --destino $dest"
    echo "  python3 tools/organizar_resultados.py --agregar $dir/<carpeta> --datasets 8 --destino ${dest}_ds8"
    ;;
ann-tablas)
    cmd=("$VENV" extract_best_params.py "$ANN_BO_DIR" --problem SparseNN --out "$ANN_TABLA")
    echo "+ ${cmd[*]}"; if [[ "$DRY_RUN" != 1 ]]; then "${cmd[@]}" | tail -3; fi
    ;;
ann|ann-sin-grad)
    # ann-sin-grad: control "ANN sin gradiente". Misma cola y presupuestos que `ann`, pero con NO_FINETUNE=true (la búsqueda
    # evolutiva sola, como en la SNN) y sin tabla de hiperparámetros: separa el efecto del backprop de la época por solución.
    if [[ "$1" == ann-sin-grad ]]; then
        NO_FINETUNE=true
        ANN_DIR=${ANN_SG_DIR:-$PWD/results_ann_sin_gradiente}
        ANN_TABLA=""
    else
        NO_FINETUNE=false
    fi
    # Versión ANN (SparseNN) de la matriz algoritmo × dataset, independiente de ALCANCE. Con la tabla de la búsqueda
    # ANN (ann-tablas → ANN_TABLA) cada combinación usa sus hiperparámetros; sin ella, los valores por defecto de cada
    # algoritmo (como PlatEMO/MATLAB). Mismos maxFE, 40 ocultas, semillas 50–80 y 31 corridas que la SNN. Una sola
    # cola, de mayor a menor costo. ANN_DS y ANN_ALGOS acotan el alcance (por defecto: ds1-4, 7 y 8; los 8 algoritmos
    # donde estén habilitados).
    ANN_DS=${ANN_DS:-"3 8 4 1 2 7"}
    ANN_ALGOS=${ANN_ALGOS:-"MOEACKF SNSGAII TSSPARSEEA PMMOEA DKCA SECSO SPARSEEA2 SLMEA"}
    lineas=""
    for ds in $ANN_DS; do
        for a in $ANN_ALGOS; do
            if algo_supports "$a" "$ds"; then lineas+="$a $ds"$'\n'; fi
        done
    done
    COMBOS="$ANN_DIR/combos_$(date +%Y%m%d_%H%M%S).txt"
    echo "Cola ANN de $(grep -c . <<< "$lineas") combinaciones, 31 corridas cada una:"; sed 's/^/  /' <<< "${lineas%$'\n'}"
    if [[ "$DRY_RUN" != 1 ]]; then mkdir -p "$ANN_DIR"; printf '%s' "$lineas" > "$COMBOS"; fi
    tabla_ann=""; [[ -f "$ANN_TABLA" ]] && tabla_ann="$ANN_TABLA"
    if [[ -n "$tabla_ann" ]]; then echo "Hiperparámetros: $tabla_ann"; else echo "Sin tabla de hiperparámetros ($([[ "$NO_FINETUNE" == true ]] && echo "control sin gradiente" || echo "falta $ANN_TABLA")): valores por defecto de cada algoritmo."; fi
    cmd=(env PROBLEM=SparseNN NO_FINETUNE="$NO_FINETUNE" COMBOS_FILE="$COMBOS" NHIDDENS_LIST=40 RUNS=31 JOBS=90 OMP_THREADS=5 OMP_WAIT_POLICY=passive
         PARAMS_TABLE="$tabla_ann" OUTDIR="$ANN_DIR" ./run_experiments.sh)
    echo "+ ${cmd[*]}"
    if [[ "$DRY_RUN" != 1 ]]; then "${cmd[@]}"; fi
    echo "Para ordenarlas (ds8 aparte por su maxFE, como en la SNN):"
    dest=ann_results; [[ "$NO_FINETUNE" == true ]] && dest=ann_sin_gradiente
    echo "  python3 tools/organizar_resultados.py --agregar $ANN_DIR/<carpeta> --datasets 1 2 3 4 7 --destino $dest"
    echo "  python3 tools/organizar_resultados.py --agregar $ANN_DIR/<carpeta> --datasets 8 --destino ${dest}_ds8"
    ;;
*)
    sed -n '2,31p' "$0" | sed 's/^# \{0,1\}//'
    exit 1
    ;;
esac
