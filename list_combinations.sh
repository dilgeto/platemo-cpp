#!/usr/bin/env bash
# Lista las combinaciones algoritmo × dataset habilitadas (ds1-4) en el orden en que
# run_bayesian_search_slurm.sh les asigna índice de tarea, y el rango para --array.
#   ./list_combinations.sh                  # algoritmos de la tesis
#   ./list_combinations.sh SNSGAII MOEACKF TSSPARSEEA PMMOEA DKCA
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/algorithms.sh"
algos=("$@"); [[ ${#algos[@]} -gt 0 ]] || algos=(SNSGAII MOEACKF)
i=0
for a in "${algos[@]}"; do
    for d in 1 2 3 4; do
        if algo_supports "$a" "$d"; then printf '%3d  %-11s ds%d\n' "$i" "$a" "$d"; i=$((i+1)); fi
    done
done
echo "--array=0-$((i-1))   ($i combinaciones)"
