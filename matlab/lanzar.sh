#!/usr/bin/env bash
# lanzar.sh — lanza la linea base ANN en MATLAB (busqueda + 31 corridas) para las 47 combinaciones
# algoritmo x dataset, un proceso MATLAB por combinacion, JOBS a la vez. Solo necesita MATLAB y bash.
#
#   JOBS=10 ./matlab/lanzar.sh                    # todo (stage=all)
#   STAGE=search JOBS=10 ./matlab/lanzar.sh       # solo busquedas
#   STAGE=final  JOBS=10 ./matlab/lanzar.sh       # solo las 31 corridas (exige busquedas terminadas)
#   ALGOS_LIST="SLMEA DKCA" DATASETS_LIST="1 2" ./matlab/lanzar.sh
#   DRY_RUN=1 ./matlab/lanzar.sh                  # solo imprime las ordenes
# Se reanuda repitiendo el mismo comando (la busqueda continua por trials, las finales por corrida).
#
# Memoria: los algoritmos con sondas (SparseEA2, DKCA, y probablemente TS-SparseEA y MOEA-CKF) guardan en el
# original varias matrices D x D; con ds4/ds8 pueden llegar a varios GB por proceso. Por eso los combos "pesados"
# (HEAVY_ALGOS x HEAVY_DS) van en su propia cola con JOBS_HEAVY procesos, EN PARALELO con la cola normal (JOBS):
# en total hay JOBS + JOBS_HEAVY procesos. Ajuste con la RAM medida (ver LEEME).
# Variables: JOBS (5) procesos MATLAB simultaneos de la cola normal (cada uno ocupa una licencia/sesion y un nucleo),
#   JOBS_HEAVY (2), HEAVY_ALGOS ("SPARSEEA2 DKCA MOEACKF TSSPARSEEA"), HEAVY_DS ("4 8"),
#   STAGE (all), TRIALS (60), RUNS (31), SEED (50), TUNE_N (1; 0 = N fijo en 100), GPU (0),
#   WORKERS (0; >0 usa parfor sobre las redes ocultas de un trial, requiere Parallel Computing Toolbox),
#   MAXFE_OVERRIDE (vacio; reemplaza los maxFE para pruebas cortas), ALGOS_LIST, DATASETS_LIST,
#   MATLAB_CMD (matlab), MATLAB_FLAGS (-singleCompThread -nodisplay), PLATEMO_DIR, ANN_OUT_DIR (salidas),
#   LOGDIR (logs_matlab dentro de ANN_OUT_DIR).
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
JOBS="${JOBS:-5}"; JOBS_HEAVY="${JOBS_HEAVY:-2}"; HEAVY_ALGOS=" ${HEAVY_ALGOS:-SPARSEEA2 DKCA MOEACKF TSSPARSEEA} "; HEAVY_DS=" ${HEAVY_DS:-4 8} "; STAGE="${STAGE:-all}"; TRIALS="${TRIALS:-60}"; RUNS="${RUNS:-31}"; SEED="${SEED:-50}"
TUNE_N="${TUNE_N:-1}"; GPU="${GPU:-0}"; WORKERS="${WORKERS:-0}"; MAXFE_OVERRIDE="${MAXFE_OVERRIDE:-}"
MATLAB_CMD="${MATLAB_CMD:-matlab}"; MATLAB_FLAGS="${MATLAB_FLAGS:--singleCompThread -nodisplay}"
export ANN_OUT_DIR="${ANN_OUT_DIR:-$(dirname "$HERE")}"
LOGDIR="${LOGDIR:-$ANN_OUT_DIR/logs_matlab}"
[ "$GPU" != "0" ] && export ANN_GPU=1
mkdir -p "$LOGDIR"

declare -A DS=(
  [MOEACKF]="1 2 3 4 7 8" [SNSGAII]="1 2 3 4 7 8" [TSSPARSEEA]="1 2 3 4 7 8" [PMMOEA]="1 2 3 4 7 8"
  [DKCA]="1 2 3 7 8" [SECSO]="1 2 3 4 7 8" [SPARSEEA2]="1 2 3 4 7 8" [SLMEA]="1 2 3 4 7 8")
ALGOS_LIST="${ALGOS_LIST:-MOEACKF SNSGAII TSSPARSEEA PMMOEA DKCA SECSO SPARSEEA2 SLMEA}"
WANT_DS=" ${DATASETS_LIST:-1 2 3 4 7 8} "

# Colas: los datasets pesados primero (ds4, ds8). "Pesado" = HEAVY_ALGOS x HEAVY_DS (memoria); va a su propia cola.
tmp="$(mktemp)"; tmpH="$(mktemp)"; trap 'rm -f "$tmp" "$tmpH"' EXIT
for d in 4 8 3 2 1 7; do
  for a in $ALGOS_LIST; do
    A="${a^^}"
    [[ " ${DS[$A]:-} " == *" $d "* && "$WANT_DS" == *" $d "* ]] || continue
    if [[ "$HEAVY_ALGOS" == *" $A "* && "$HEAVY_DS" == *" $d "* && "$JOBS_HEAVY" -gt 0 ]]; then
      echo "$A $d" >> "$tmpH"
    else
      echo "$A $d" >> "$tmp"
    fi
  done
done
echo "$(wc -l < "$tmp") combinaciones normales (JOBS=$JOBS) + $(wc -l < "$tmpH") pesadas (JOBS_HEAVY=$JOBS_HEAVY), STAGE=$STAGE, salidas en $ANN_OUT_DIR, logs en $LOGDIR"

run_one() {
  local a="$1" d="$2"
  local opts="'stage','$STAGE','trials',$TRIALS,'runs',$RUNS,'seed',$SEED,'tuneN',$([ "$TUNE_N" = 0 ] && echo false || echo true),'workers',$WORKERS"
  [ -n "$MAXFE_OVERRIDE" ] && opts="$opts,'maxfe',$MAXFE_OVERRIDE"
  local stmt="addpath('$HERE'); ann_run('$a',$d,$opts);"
  local log="$LOGDIR/${a}_ds${d}.log"
  if [ -n "${DRY_RUN:-}" ]; then echo "+ $MATLAB_CMD $MATLAB_FLAGS -batch \"$stmt\"  > $log"; return; fi
  # shellcheck disable=SC2086
  if $MATLAB_CMD $MATLAB_FLAGS -batch "$stmt" >> "$log" 2>&1; then echo "OK    $a ds$d"; else echo "FALLO $a ds$d (ver $log)"; fi
}
export -f run_one
export HERE STAGE TRIALS RUNS SEED TUNE_N WORKERS MAXFE_OVERRIDE MATLAB_CMD MATLAB_FLAGS LOGDIR DRY_RUN
if [ -s "$tmpH" ]; then xargs -a "$tmpH" -P "$JOBS_HEAVY" -L 1 bash -c 'run_one "$0" "$1"' & fi
if [ -s "$tmp" ];  then xargs -a "$tmp"  -P "$JOBS"       -L 1 bash -c 'run_one "$0" "$1"' & fi
wait
