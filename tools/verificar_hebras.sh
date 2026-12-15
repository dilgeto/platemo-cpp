#!/usr/bin/env bash
# verificar_hebras.sh — comprueba que el resultado no depende del número de hebras OpenMP.
#
# Corre el mismo algoritmo, dataset y semilla con distintas hebras y compara el HV y el frente
# final. Importa sobre todo para MOEA-CKF, cuyo SVD y productos de matrices usan Eigen con OpenMP:
# el orden de las sumas (el tamaño de los bloques de Eigen depende de las hebras) puede cambiar los
# últimos decimales de los pesos. Se distinguen tres casos:
#   idéntico            frente igual byte a byte
#   pesos ~1e-16        mismos objetivos (f1, f2) y mismo número de soluciones; los pesos difieren
#                       solo por redondeo (se informa la diferencia máxima)
#   DISTINTO            otros objetivos o distinto tamaño de frente: el resultado depende de las hebras
# Sale con error solo en el último caso.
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
    elif cmp -s "$TMP/h${primero}_front.csv" "$TMP/h${t}_front.csv"; then igual="idéntico"
    else
        igual=$(python3 - "$TMP/h${primero}_front.csv" "$TMP/h${t}_front.csv" <<'PY'
import csv, sys
a = list(csv.reader(open(sys.argv[1]))); b = list(csv.reader(open(sys.argv[2])))
ha, hb, a, b = a[0], b[0], a[1:], b[1:]
if ha != hb or len(a) != len(b):
    print(f"DISTINTO (frente de {len(a)} y {len(b)} soluciones)"); sys.exit(0)
obj = max((abs(float(x[0]) - float(y[0])) for x, y in zip(a, b)), default=0.0)
obj = max(obj, max((abs(float(x[1]) - float(y[1])) for x, y in zip(a, b)), default=0.0))
w = max((abs(float(u) - float(v)) for x, y in zip(a, b) for u, v in zip(x[2:], y[2:])), default=0.0)
nw = sum(1 for x, y in zip(a, b) if x[2:] != y[2:])
if obj > 1e-12: print(f"DISTINTO (objetivos difieren hasta {obj:.3g})")
else: print(f"pesos ~{w:.1e}: mismos objetivos, {nw} de {len(a)} soluciones con pesos distintos")
PY
)
        if [[ "$igual" == DISTINTO* ]]; then todo_igual=0; fi
    fi
    printf '%-8s %-12s %-10s %s\n' "$t" "${hv:-?}" "${seg:-?}" "$igual"
done
if [[ "$todo_igual" == 1 ]]; then echo "OK: los objetivos (y el HV) no dependen de las hebras."; else echo "FALLA: el resultado cambia con las hebras."; exit 1; fi
