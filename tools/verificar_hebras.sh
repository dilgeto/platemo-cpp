#!/usr/bin/env bash
# verificar_hebras.sh — comprueba que el resultado no depende del número de hebras OpenMP.
#
# Corre el mismo algoritmo, dataset y semilla con distintas hebras y compara el HV y el frente
# final byte a byte (pesos incluidos). Importa sobre todo para MOEA-CKF, cuyo SVD y productos de
# matrices usan Eigen con OpenMP: el orden de las sumas podría cambiar los últimos decimales.
#
# Uso (en el clúster, desde platemo-cpp): ./tools/verificar_hebras.sh [ALGO] [DS] [OCULTAS] [MAXFE] ["hebras ..."]
# Por defecto: MOEACKF 1 40 4000 "1 4 16" (D=680: 5·D=3400 evaluaciones de sondas y algunas generaciones
# en que actúa el SVD). Deja los archivos de cada corrida en la carpeta temporal que imprime.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

ALGO=${1:-MOEACKF}; DS=${2:-1}; NH=${3:-40}; FE=${4:-4000}; HEBRAS=${5:-"1 4 16"}
BIN=${BIN:-./build/platemo_cpp}
TMP=$(mktemp -d)
echo "Algoritmo $ALGO, ds$DS, $NH ocultas, $FE evaluaciones, semilla 1; archivos en $TMP"

primero=""; todo_igual=1
printf '%-8s %-12s %-10s %s\n' hebras HV segundos "frente igual al de ${HEBRAS%% *} hebra(s)"
for t in $HEBRAS; do
    salida=$(OMP_NUM_THREADS=$t "$BIN" --problem SparseSNN --algo "$ALGO" --dataset "$DS" --nhidden "$NH" \
        --popsize 100 --maxfe "$FE" --runs 1 --seed 1 --datapath data --binary-outputs 2 --encoder ttfs \
        --wscale 20 --out "$TMP/h${t}_front.csv" 2>&1)
    hv=$(grep -E '^\s*HV\s*:' <<< "$salida" | head -1 | awk '{print $3}') || true
    seg=$(grep -E '^\s*Time\s*:' <<< "$salida" | head -1 | awk '{print $3}') || true
    if [[ -z "$primero" ]]; then primero=$t; igual="(referencia)"
    elif cmp -s "$TMP/h${primero}_front.csv" "$TMP/h${t}_front.csv"; then igual="sí"
    else igual="NO"; todo_igual=0; fi
    printf '%-8s %-12s %-10s %s\n' "$t" "${hv:-?}" "${seg:-?}" "$igual"
done
if [[ "$todo_igual" == 1 ]]; then echo "OK: el resultado no depende de las hebras."; else echo "FALLA: el resultado cambia con las hebras."; exit 1; fi
