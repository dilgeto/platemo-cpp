#!/usr/bin/env bash
# Cuántas corridas de SparseLIF conviene lanzar a la vez en esta máquina: para cada J lanza J corridas cortas
# simultáneas (1 hebra cada una) y mide el rendimiento TOTAL (evaluaciones por segundo) y la memoria usada.
# Uso (desde la raíz, con build/platemo_cpp compilado y el entorno con torch/snntorch):
#   JOBS_LIST="1 72 144 288 432 576" DATASET=3 ./lif/escalado.sh
# Se detiene si la memoria disponible no alcanza para el J siguiente. MAXFE (500) alarga o acorta la prueba.
set -euo pipefail
cd "$(dirname "$0")/.."
read -ra JOBS_LIST <<< "${JOBS_LIST:-1 72 144 288 432 576}"
DATASET=${DATASET:-3} NHIDDEN=${NHIDDEN:-40} MAXFE=${MAXFE:-500}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 LIF_THREADS=1 OMP_WAIT_POLICY=passive
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
disponible() { awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo; }  # MiB
por_proceso=0
printf '%6s %14s %14s %12s %14s\n' J "eval/s total" "eval/s por J" "GiB usados" "MiB por corrida"
for j in "${JOBS_LIST[@]}"; do
    libre=$(disponible)
    if (( por_proceso * j > libre * 9 / 10 )); then
        echo "J=$j no cabe: ~$(( por_proceso * j / 1024 )) GiB estimados, $(( libre / 1024 )) GiB disponibles."; break
    fi
    rm -f "$tmp"/*
    for ((i = 0; i < j; i++)); do
        ./build/platemo_cpp --problem SparseLIF --algo SNSGAII --dataset "$DATASET" --nhidden "$NHIDDEN" \
            --maxfe "$MAXFE" --seed $((50 + i)) --lif-float32 --csv-out "$tmp/$i.csv" > /dev/null 2> "$tmp/$i.err" &
    done
    minimo=$libre
    while (( $(jobs -rp | wc -l) > 0 )); do
        m=$(disponible); (( m < minimo )) && minimo=$m
        sleep 1
    done
    wait
    hechas=$(cat "$tmp"/*.csv 2>/dev/null | grep -c '^SNSGAII' || true)
    if (( hechas < j )); then echo "J=$j: fallaron $(( j - hechas )) corridas:"; cat "$tmp"/*.err | tail -5; break; fi
    por_proceso=$(( (libre - minimo) / j ))
    cat "$tmp"/*.csv | awk -F, -v j="$j" -v usado=$(( libre - minimo )) \
        '$1=="SNSGAII" {s += $12 / $10} END {printf "%6d %14.1f %14.2f %12.1f %14.0f\n", j, s, s/j, usado/1024, usado/j}'
done
