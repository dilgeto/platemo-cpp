#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=algorithms.sh
source "$SCRIPT_DIR/algorithms.sh"

BUILD=./build
BIN=$BUILD/platemo_cpp
DATAPATH=./data
OUTDIR=${OUTDIR:-./results}
# RESUME_DIR=<carpeta de una tanda interrumpida> la continúa: se salta las corridas ya terminadas
# y repite solo las que faltan (las demás variables deben ser las mismas que en el lanzamiento original).
RESUME_DIR=${RESUME_DIR:-}
COMBOS_FILE=${COMBOS_FILE:-}
if [[ -n "$RESUME_DIR" && ! -d "$RESUME_DIR/tmp_runs" ]]; then
    echo "ERROR: RESUME_DIR=$RESUME_DIR no tiene tmp_runs/ (¿ya terminó y se fusionó?)." >&2; exit 1
fi
RUN_DIR=${RESUME_DIR:-$OUTDIR/$(date +%Y%m%d_%H%M%S)}
TMPDIR=$RUN_DIR/tmp_runs
CSVFILE=$RUN_DIR/results.csv
CONVFILE=$RUN_DIR/convergence.csv

# Disponibles (ver algorithms.sh): MOEACKF SNSGAII TSSPARSEEA PMMOEA DKCA
# Se pueden fijar sin editar el script, p. ej.:
#   ALGOS_LIST="TSSPARSEEA PMMOEA" DATASETS_LIST="1 2 3 4" RUNS=31 ./run_experiments.sh
# Las combinaciones algoritmo-dataset no habilitadas en algorithms.sh se omiten con un aviso.
read -ra ALGOS <<< "${ALGOS_LIST:-MOEACKF}"
read -ra DATASETS <<< "${DATASETS_LIST:-1}"
read -ra NHIDDENS <<< "${NHIDDENS_LIST:-40}"
POPSIZE=${POPSIZE:-100}
RUNS=${RUNS:-31}
# PROBLEM=SparseNN lanza la versión ANN (línea base): sin parámetros de simulación SNN; los
# hiperparámetros de los operadores salen de PARAMS_TABLE (params_table_ann.sh, de la búsqueda ANN) o,
# si no se da, son los valores por defecto de cada algoritmo. Mismos maxFE, ocultas y semillas que la SNN.
PROBLEM=${PROBLEM:-SparseSNN}
case "$PROBLEM" in SparseSNN|SparseNN|SparseLIF) ;; *) echo "ERROR: PROBLEM debe ser SparseSNN, SparseNN o SparseLIF" >&2; exit 1 ;; esac
# PROBLEM=SparseLIF: Sparse_NN con neuronas LIF (snnTorch, lif/). Hiperparámetros como en la ANN (PARAMS_TABLE
# de la búsqueda lif_bo_* o valores por defecto), 1 hebra por corrida y JOBS alto (medir con lif/escalado.sh).
LIF_ENCODER=${LIF_ENCODER:-current}   # current | poisson | ttfs
LIF_SLOPE=${LIF_SLOPE:-5}             # pendiente del gradiente subrogado
LIF_FLOAT32=${LIF_FLOAT32:-true}
if [[ "$PROBLEM" == SparseLIF ]]; then
    source "$SCRIPT_DIR/lif/entorno.sh"
    OMP_THREADS=${OMP_THREADS:-1}
fi
# NO_FINETUNE=true (SparseNN y SparseLIF): quita la época de backprop de cada solución (--no-finetune). Es el control
# "ANN sin gradiente": misma búsqueda sin gradiente que la SNN, para separar el efecto del backprop.
NO_FINETUNE=${NO_FINETUNE:-false}
# Si se define, reemplaza todos los MAXFE_<ALGO>_<DS> (para pruebas cortas).
MAXFE_OVERRIDE=${MAXFE_OVERRIDE:-}

# maxFE por combinación algoritmo × dataset.
# Convención de nombre: MAXFE_<ALGO>_<DS>
# Razón: cada algo consume FEs en inicialización y cada dataset tiene distinto D
# (número de features), lo que escala el tamaño del individuo y el costo por evaluación.
# Si no existe la entrada específica se usa MAXFE_DEFAULT como fallback.
MAXFE_DEFAULT=4000

MAXFE_MOEACKF_1=20000
MAXFE_MOEACKF_2=20000
MAXFE_MOEACKF_3=40000
MAXFE_MOEACKF_4=40000
MAXFE_MOEACKF_5=5000
MAXFE_MOEACKF_6=5000

MAXFE_SNSGAII_1=20000
MAXFE_SNSGAII_2=20000
MAXFE_SNSGAII_3=40000
MAXFE_SNSGAII_4=40000
MAXFE_SNSGAII_5=5000
MAXFE_SNSGAII_6=5000

MAXFE_PMMOEA_1=20000
MAXFE_PMMOEA_2=20000
MAXFE_PMMOEA_3=40000
MAXFE_PMMOEA_4=40000
MAXFE_PMMOEA_5=5000
MAXFE_PMMOEA_6=5000

MAXFE_SECSO_1=20000
MAXFE_SECSO_2=20000
MAXFE_SECSO_3=40000
MAXFE_SECSO_4=40000
MAXFE_SECSO_5=5000
MAXFE_SECSO_6=5000

MAXFE_SLMEA_1=20000
MAXFE_SLMEA_2=20000
MAXFE_SLMEA_3=40000
MAXFE_SLMEA_4=40000
MAXFE_SLMEA_5=5000
MAXFE_SLMEA_6=5000
MAXFE_SLMEA_9=10000
MAXFE_SLMEA_10=10000
MAXFE_SLMEA_11=10000

MAXFE_TSSPARSEEA_1=20000
MAXFE_TSSPARSEEA_2=20000
MAXFE_TSSPARSEEA_3=40000
MAXFE_TSSPARSEEA_4=40000
MAXFE_TSSPARSEEA_5=5000
MAXFE_TSSPARSEEA_6=5000

MAXFE_DKCA_1=20000
MAXFE_DKCA_2=20000
MAXFE_DKCA_3=40000
MAXFE_DKCA_4=40000
MAXFE_DKCA_5=5000
MAXFE_DKCA_6=5000

MAXFE_SPARSEEA2_1=20000
MAXFE_SPARSEEA2_2=20000
MAXFE_SPARSEEA2_3=40000
MAXFE_SPARSEEA2_4=40000
MAXFE_SPARSEEA2_5=5000
MAXFE_SPARSEEA2_6=5000
# ds12 y ds13: 5·D (sondas de una variable, con 40 ocultas) + 100 + 3000, la regla de la tesis
# aplicada a SparseEA2 (D=4120 y 12520); se mantienen ~30 generaciones tras las sondas.
MAXFE_SPARSEEA2_12=23700
MAXFE_SPARSEEA2_13=65700
# ds7 (ecoli) y ds8 (libras) para todos los algoritmos. ds8 usa 30000 con 20 y 40 ocultas: con 80,
# D=8480 y las sondas de una variable (5·D, DKCA 6·D) agotan cualquier presupuesto razonable; con 40,
# D=4240 -> 5·D=21200 y 6·D=25440, que caben en 30000. Los 10000 anteriores de S-ECSO no alcanzan.
MAXFE_MOEACKF_7=10000
MAXFE_MOEACKF_8=30000
MAXFE_SNSGAII_7=10000
MAXFE_SNSGAII_8=30000
MAXFE_PMMOEA_7=10000
MAXFE_PMMOEA_8=30000
MAXFE_SECSO_7=10000
MAXFE_SECSO_8=30000
MAXFE_SLMEA_7=10000
MAXFE_SLMEA_8=30000
MAXFE_TSSPARSEEA_7=10000
MAXFE_TSSPARSEEA_8=30000
MAXFE_DKCA_7=10000
MAXFE_DKCA_8=30000
MAXFE_SPARSEEA2_7=10000
MAXFE_SPARSEEA2_8=30000

SEED=${SEED:-50}
JOBS=${JOBS:-2}       # parallel processes — tune to number of physical cores
# JOBS=6      # parallel processes — tune to number of physical cores
OMP_THREADS=${OMP_THREADS:-25}       # OMP threads per process (inner parallelism);
                    # increase only when reducing JOBS to avoid oversubscription
                    # e.g. JOBS=4, OMP_THREADS=4 on a 16-core machine
WSCALE=15    # weight scale factor: pesos [0,1] × WSCALE antes de setWeights()
             # con el modelo Izhikevich se necesita WSCALE ≥ 10 para que las neuronas disparen

# ── Hiperparámetros optimizados por Bayesian search ──────────────────────────
# Reemplazá los valores con los de bayesian_search.py → "Best trial"
# MOEA operators
DISC=10.0     # SBX distribution index
DISM=10.0     # polynomial mutation distribution index
PROM=1.5      # polynomial mutation probability multiplier (tasa real = PROM/D por gen)
DISSM=20.0    # sparsity mutation distribution index
PROSM=1.0     # sparsity mutation probability multiplier
SLOWER=0.5   # VSSPS minimum sparsity (min fracción de ceros en inicialización)
SUPPER=1.0    # VSSPS maximum sparsity

# SNN simulation timing — FIJOS: dt es el paso de integración del solver
# (Euler explícito de las ecuaciones de Izhikevich), no un hiperparámetro de
# la red. Se fijan por igual para todos los algoritmos/datasets/combinaciones
# y NUNCA se sobreescriben desde params_table.sh (ver run_one(): se agregan
# al final del comando, después de $extra_params, para que ganen siempre).
# Justificar el valor con un estudio de convergencia numérica antes de tocarlo.
DT=1.0              # timestep (ms)
ENCODING_DUR=75.0   # ventana de codificación Poisson (ms)
EVAL_DUR=150.0      # ventana total de simulación (ms); debe ser > ENCODING_DUR
MAX_RATE=100.0      # PoissonEncoder max firing rate (Hz)
REFRAC=3.0          # PoissonEncoder refractory period (ms)

# Arquitectura SNN de salida — selector unificado.
# Únicas dos arquitecturas soportadas (deben coincidir con ARCHITECTURES en
# bayesian_search.py / extract_best_params.py): ambas en modo accuracy con
# 2 neuronas de salida (decoder WTA), difieren solo en el encoder.
#   1 → Accuracy + 2 neuronas de salida + encoder Poisson  (default)
#   2 → Accuracy + 2 neuronas de salida + encoder TTFS
# Dejar vacío ("") para controlar FITNESS_MODE / BINARY_OUTPUTS / ENCODER de forma manual.
ARCHITECTURE=1

# Valores manuales — se sobreescriben si ARCHITECTURE está seteada (1/2)
FITNESS_MODE=accuracy   # fijo: "accuracy" (WTA multiclase)
BINARY_OUTPUTS=2        # fijo: 2 neuronas de salida
ENCODER=poisson         # "poisson" o "ttfs"

case "$ARCHITECTURE" in
  1) FITNESS_MODE=accuracy; BINARY_OUTPUTS=2; ENCODER=poisson ;;
  2) FITNESS_MODE=accuracy; BINARY_OUTPUTS=2; ENCODER=ttfs    ;;
  "") ;;
  *) echo "ERROR: ARCHITECTURE inválida '$ARCHITECTURE' (solo 1 o 2, o vacío para modo manual)" >&2; exit 1 ;;
esac

ACCURACY_THRESHOLD=1    # umbral fijo de spikes usado cuando FITNESS_MODE=accuracy
SAVE_SPIKES=true        # true → guarda _spikes.csv con spike counts del test set

# Bootstrap resampling fitness evaluation (replica Loyola-Jara et al. 2026)
BOOTSTRAP_EVAL=${BOOTSTRAP_EVAL:-false}    # true → evaluar fitness sobre subconjuntos aleatorios con reemplazo
BOOTSTRAP_N=50          # número de subconjuntos bootstrap por evaluación
BOOTSTRAP_SIZE=50       # muestras por subconjunto, en número fijo (fallback manual)
BOOTSTRAP_SIZE_PCT=0.3  # muestras por subconjunto, como fracción del train set (0-1);
                        # tiene prioridad sobre BOOTSTRAP_SIZE cuando es > 0
                        # (así el tamaño del subconjunto escala con cada dataset en vez de ser fijo)
                        #        (necesario para graficar ROC/AUC con plot_roc.py)
                        #        (solo aplica cuando BINARY_OUTPUTS=1)
# ─────────────────────────────────────────────────────────────────────────────

SANITY_CHECK=false  # true: corre diagnóstico de configuraciones extremas antes de los jobs

# ── Hiperparámetros por combinación (generado por extract_best_params.py) ─────
# Si PARAMS_TABLE está seteada y apunta a un params_table.sh válido, se usan los
# hiperparámetros óptimos por combinación; si no, se usan los defaults globales.
PARAMS_TABLE="${PARAMS_TABLE:-}"

# Función por defecto (devuelve vacío → fallback a defaults globales)
get_params() { echo ''; }

if [[ -n "$PARAMS_TABLE" && -f "$PARAMS_TABLE" ]]; then
    # shellcheck source=/dev/null
    source "$PARAMS_TABLE"
    echo "Loaded per-combination params from: $PARAMS_TABLE"
fi
# ──────────────────────────────────────────────────────────────────────────────

mkdir -p "$RUN_DIR" "$TMPDIR"
# results.csv no guarda las opciones LIF: quedan anotadas junto a la tanda.
if [[ "$PROBLEM" == SparseLIF ]]; then
    echo "encoder=$LIF_ENCODER slope=$LIF_SLOPE float32=$LIF_FLOAT32 no_finetune=$NO_FINETUNE params=$PARAMS_TABLE" >> "$RUN_DIR/lif_config.txt"
fi
if [[ -z "$RESUME_DIR" ]]; then
    rm -f "$TMPDIR"/*.csv
else
    echo "Reanudando $RESUME_DIR: $(ls "$TMPDIR" | grep -cE '_run[0-9]+\.csv$') corridas ya terminadas."
fi

# Sanity check opcional: verifica que los pesos afectan la red antes de lanzar jobs.
if [[ "$SANITY_CHECK" == "true" ]]; then
    echo "=== Pre-flight sanity check (dataset=${DATASETS[0]}, nhidden=${NHIDDENS[0]}, wscale=$WSCALE) ==="
    OMP_NUM_THREADS=$OMP_THREADS "$BIN" \
        --problem  SparseSNN \
        --dataset  "${DATASETS[0]}" \
        --nhidden  "${NHIDDENS[0]}" \
        --datapath "$DATAPATH" \
        --wscale   "$WSCALE" \
        --sanity-check
    echo "Si 'all-zeros' y 'random-dense (×ws)' tienen la misma accuracy → aumentar WSCALE."
    echo ""
fi

# Each invocation handles one (algo, dataset, nhidden, run) combination.
# OMP_NUM_THREADS=1 disables the inner OpenMP pool since parallelism is
# now at process level; each process owns its own network and simulator.
run_one() {
    local algo=$1 ds=$2 nh=$3 run=$4
    local seed=$(( BASE_SEED + run ))
    local out="$TMPDIR/${algo}_ds${ds}_nh${nh}_run${run}.csv"
    local conv_out="$TMPDIR/${algo}_ds${ds}_nh${nh}_run${run}_conv.csv"
    local front_out="$TMPDIR/${algo}_ds${ds}_nh${nh}_run${run}_front.csv"
    local spikes_out="$TMPDIR/${algo}_ds${ds}_nh${nh}_run${run}_spikes.csv"
    # Al reanudar, una corrida con su CSV y su frente ya escritos terminó completa y se salta.
    # Los archivos de una corrida a medias (convergencia, frente) se descartan para no duplicarlos.
    local meta_out="$TMPDIR/${algo}_ds${ds}_nh${nh}_run${run}_meta.json"
    if [[ -s "$out" && -s "$front_out" && -s "$meta_out" ]]; then return 0; fi
    rm -f "$out" "$conv_out" "$front_out" "$spikes_out" "$meta_out"
    local varname="MAXFE_${algo}_${ds}"
    local maxfe="${MAXFE_OVERRIDE:-${!varname:-$MAXFE_DEFAULT}}"

    # Use per-combination params from params_table.sh if available; else use globals.
    local extra_params=""
    extra_params=$(get_params "$algo" "$ds" 2>/dev/null || true)
    if [[ "$PROBLEM" == SparseSNN && -z "$extra_params" ]]; then
        extra_params="--disC $DISC --disM $DISM --proM $PROM --disSM $DISSM --proSM $PROSM \
                      --sLower $SLOWER --sUpper $SUPPER --wscale $WSCALE \
                      --max-rate $MAX_RATE --refractory-period $REFRAC \
                      --binary-outputs $BINARY_OUTPUTS --encoder $ENCODER \
                      --fitness-mode $FITNESS_MODE --threshold $ACCURACY_THRESHOLD"
    fi
    # dt/encoding-duration/eval-duration NO se leen de params_table.sh — son
    # constantes de simulación fijadas arriba (DT/ENCODING_DUR/EVAL_DUR) y se
    # agregan siempre al final del comando (ver más abajo) para que ninguna
    # entrada vieja de params_table.sh (generada antes de este fix) pueda
    # reintroducir un dt distinto por algoritmo/dataset.

    # Spike counts para ROC/AUC (solo binario: nClasses==2, datasets 1-5)
    local spikes_flag="" sim_flags="--dt $DT --encoding-duration $ENCODING_DUR --eval-duration $EVAL_DUR"
    [[ "$SAVE_SPIKES" == "true" && "$PROBLEM" == SparseSNN ]] && spikes_flag="--spikes-out $spikes_out"
    [[ "$PROBLEM" == SparseNN ]] && sim_flags=""
    [[ "$PROBLEM" == SparseNN && "$NO_FINETUNE" == "true" ]] && sim_flags="--no-finetune"
    if [[ "$PROBLEM" == SparseLIF ]]; then
        sim_flags="--lif-encoder $LIF_ENCODER --lif-slope $LIF_SLOPE"
        [[ "$LIF_FLOAT32" == "true" ]] && sim_flags+=" --lif-float32"
        [[ "$NO_FINETUNE" == "true" ]] && sim_flags+=" --no-finetune"
    fi

    local bootstrap_flags=""
    [[ "$BOOTSTRAP_EVAL" == "true" && "$PROBLEM" == SparseSNN ]] && bootstrap_flags="--bootstrap-eval --bootstrap-n $BOOTSTRAP_N --bootstrap-size $BOOTSTRAP_SIZE --bootstrap-size-pct $BOOTSTRAP_SIZE_PCT"

    # shellcheck disable=SC2086  # intentional word splitting on $extra_params, $spikes_flag y $bootstrap_flags
    OMP_NUM_THREADS=$OMP_THREADS "$BIN" \
        --algo     "$algo"     \
        --problem  "$PROBLEM"  \
        --dataset  "$ds"       \
        --nhidden  "$nh"       \
        --popsize  "$POPSIZE"  \
        --maxfe    "$maxfe"    \
        --runs     1           \
        --seed     "$seed"     \
        --datapath "$DATAPATH" \
        $extra_params          \
        $sim_flags             \
        --csv-out  "$out"      \
        --conv-out "$conv_out" \
        --out      "$front_out" \
        $spikes_flag \
        $bootstrap_flags
}
export -f run_one get_params
export BIN DATAPATH TMPDIR POPSIZE MAXFE_DEFAULT WSCALE BASE_SEED=$SEED
export "${!MAXFE_@}"    # exporta MAXFE_DEFAULT + todas las entradas MAXFE_<ALGO>_<DS>
export DISC DISM PROM DISSM PROSM SLOWER SUPPER
export DT ENCODING_DUR EVAL_DUR MAX_RATE REFRAC PROBLEM NO_FINETUNE
export BINARY_OUTPUTS FITNESS_MODE ENCODER ACCURACY_THRESHOLD SAVE_SPIKES
export BOOTSTRAP_EVAL BOOTSTRAP_N BOOTSTRAP_SIZE BOOTSTRAP_SIZE_PCT
export OMP_THREADS MAXFE_OVERRIDE
export LIF_ENCODER LIF_SLOPE LIF_FLOAT32
export RUN_JOBS=$JOBS   # el binario lo anota en results.csv (columna jobs) junto con omp_threads

# Lista de trabajos: solo combinaciones habilitadas en algorithms.sh.
# Con COMBOS_FILE (líneas "ALGORITMO DATASET", # para comentarios) se lanza esa lista exacta de
# combinaciones en una sola cola, en el orden dado, en vez del producto ALGOS_LIST × DATASETS_LIST:
# la carga se mantiene constante (los tiempos de reloj son comparables entre combinaciones) y se
# evitan las colas ociosas de varios lanzamientos separados. Pon primero las más largas.
JOBS_FILE=$RUN_DIR/jobs.txt
: > "$JOBS_FILE"
add_jobs() {  # add_jobs <algoritmo> <dataset>
    local a=$1 d=$2
    if ! algo_supports "$a" "$d"; then
        echo "AVISO: $a no está habilitado para ds$d (ver algorithms.sh); se omite." >&2
        return 0
    fi
    for nh in "${NHIDDENS[@]}"; do
        for r in $(seq 0 $(( RUNS - 1 ))); do echo "$a $d $nh $r" >> "$JOBS_FILE"; done
    done
}
if [[ -n "$COMBOS_FILE" ]]; then
    [[ -f "$COMBOS_FILE" ]] || { echo "ERROR: no existe COMBOS_FILE=$COMBOS_FILE" >&2; exit 1; }
    cp "$COMBOS_FILE" "$RUN_DIR/combos.txt"
    while read -r a d _; do
        if [[ -n "$a" && "$a" != \#* ]]; then add_jobs "$a" "$d"; fi
    done < "$COMBOS_FILE"
else
    for a in "${ALGOS[@]}"; do
        for d in "${DATASETS[@]}"; do add_jobs "$a" "$d"; done
    done
fi
total=$(wc -l < "$JOBS_FILE")
echo "Output directory: $RUN_DIR"
echo "Launching $total jobs with --jobs $JOBS ..."
[[ "$total" -gt 0 ]] || { echo "ERROR: ninguna combinación habilitada." >&2; exit 1; }

parallel --jobs "$JOBS" --bar --colsep ' ' run_one {1} {2} {3} {4} :::: "$JOBS_FILE"

# Merge results
echo "Merging results..."
# Se evitan las tuberías con `head -1`: con muchos archivos, `head` cierra la tubería, `grep`/`ls` mueren
# por SIGPIPE y `set -e -o pipefail` aborta el script en silencio justo aquí (pasó con ~1000 archivos).
first=""
for f in "$TMPDIR"/*_run*.csv; do
    case "$f" in *_conv.csv|*_front.csv|*_spikes.csv) continue ;; esac
    first=$f; break
done
[[ -n "$first" ]] || { echo "ERROR: no hay corridas terminadas en $TMPDIR" >&2; exit 1; }
head -1 "$first" > "$CSVFILE"
for f in "$TMPDIR"/*.csv; do
    [[ "$f" == *_conv.csv || "$f" == *_front.csv || "$f" == *_spikes.csv ]] && continue
    tail -n +2 "$f"
done >> "$CSVFILE"

# Merge convergence history
first_conv=""
for f in "$TMPDIR"/*_conv.csv; do
    [[ -f "$f" ]] && { first_conv=$f; break; }
done
if [[ -n "$first_conv" ]]; then
    head -1 "$first_conv" > "$CONVFILE"
    for f in "$TMPDIR"/*_conv.csv; do
        tail -n +2 "$f"
    done >> "$CONVFILE"
    echo "Convergence history in $CONVFILE"
    echo "Conv rows written: $(( $(wc -l < "$CONVFILE") - 1 ))"
fi

# Archive per-run convergence files
CONVRUNSDIR=$RUN_DIR/convergence_runs
mkdir -p "$CONVRUNSDIR"
for f in "$TMPDIR"/*_conv.csv; do
    [[ -f "$f" ]] && mv "$f" "$CONVRUNSDIR/"
done

# Move Pareto front files, spike counts and metadata out before cleanup
FRONTSDIR=$RUN_DIR/fronts
mkdir -p "$FRONTSDIR"
for f in "$TMPDIR"/*_front.csv "$TMPDIR"/*_spikes.csv "$TMPDIR"/*_meta.json; do
    [[ -f "$f" ]] && mv "$f" "$FRONTSDIR/"
done

rm -rf "$TMPDIR" "$JOBS_FILE"

echo ""
echo "Done. Results in $CSVFILE"
echo "Pareto fronts in $FRONTSDIR/"
echo "Rows written: $(( $(wc -l < "$CSVFILE") - 1 ))"
