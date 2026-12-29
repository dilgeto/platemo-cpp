#!/usr/bin/env bash
# estado.sh — resumen de avance de la linea base ANN en MATLAB (solo lee; no toca nada).
#   ./matlab/estado.sh [raiz]        raiz = carpeta con bo_results/ y results_matlab/ (por defecto, la que contiene matlab/)
# Por combinacion: trials de la busqueda (de 60), tiempo medio por trial, mejor HV medio, corridas finales (de 31),
# HV mediano de las finales y si hay un proceso MATLAB trabajando en ella.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${1:-${ANN_OUT_DIR:-$(dirname "$HERE")}}"
TRIALS="${TRIALS:-60}"; RUNS="${RUNS:-31}"
BO="$ROOT/bo_results/cluster_matlab"; RES="$ROOT/results_matlab"
declare -A DS=([MOEACKF]="1 2 3 4 7 8" [SNSGAII]="1 2 3 4 7 8" [TSSPARSEEA]="1 2 3 4 7 8" [PMMOEA]="1 2 3 4 7 8"
  [DKCA]="1 2 3 7 8" [SECSO]="1 2 3 4 7 8" [SPARSEEA2]="1 2 3 4 7 8" [SLMEA]="1 2 3 4 7 8")
printf "%-11s %-3s | %-9s %-9s %-8s | %-8s %-8s | %s\n" ALGO DS "trials" "s/trial" "mejorHV" "finales" "HVmed" "estado"
tot=0; hechos=0; fallan=0
for a in MOEACKF SNSGAII TSSPARSEEA PMMOEA DKCA SECSO SPARSEEA2 SLMEA; do
  for d in ${DS[$a]}; do
    tot=$((tot+1))
    csv="$BO/matlab_bo_${a}_ds${d}.csv"; dir="$RES/ds${d}_${a,,}_matlab"
    n=0; st="-"; best="-"
    if [ -f "$csv" ]; then
      read -r n st best < <(awk -F, 'NR>1&&NF>3{n++;t+=$NF;if($(NF-1)>b||n==1)b=$(NF-1)}END{printf "%d %.0f %.4f\n",n,(n?t/n:0),b}' "$csv")
    fi
    nf=$(ls "$dir"/*_run*.json 2>/dev/null | wc -l); hv="-"
    if [ "$nf" -gt 0 ]; then
      hv=$(for f in "$dir"/*_run*.json; do grep -o '"hv":[0-9.eE+-]*' "$f" | cut -d: -f2; done | sort -g | awk '{v[NR]=$1}END{printf "%.4f",v[int((NR+1)/2)]}')
    fi
    nx=0; [ "$nf" -gt 0 ] && nx=$(grep -l '"failed":true' "$dir"/*_run*.json 2>/dev/null | wc -l)
    [ "$nx" -gt 0 ] && hv="$hv (${nx} fallidas)"
    run=""; pgrep -f "ann_run\('${a}',${d}," >/dev/null 2>&1 && run="CORRIENDO"
    if [ "$nf" -ge "$RUNS" ]; then est="LISTO"; hechos=$((hechos+1))
    elif [ -n "$run" ]; then est="$run"
    elif [ "$n" -ge "$TRIALS" ]; then est="busqueda lista, faltan finales"
    elif [ "$n" -gt 0 ] || [ "$nf" -gt 0 ]; then est="INCOMPLETO (sin proceso)"; fallan=$((fallan+1))
    else est="sin empezar"; fi
    # un estudio sin busqueda (N fijo) no aplica: no ocurre con TUNE_N=1
    printf "%-11s %-3s | %-9s %-9s %-8s | %-8s %-8s | %s\n" "$a" "$d" "$n/$TRIALS" "$st" "$best" "$nf/$RUNS" "$hv" "$est"
  done
done
echo "--- $hechos/$tot combinaciones LISTAS; $fallan incompletas sin proceso; procesos MATLAB: $(pgrep -f 'ann_run\(' 2>/dev/null | wc -l)"
echo "--- logs con errores:"; grep -lE "^Error|Error using|Error in" "$ROOT"/logs_matlab/*.log 2>/dev/null | sed 's|.*/||' | head -20
echo "--- estudios con trials fallidos (HV=0):"; ls "$ROOT"/bo_results/cluster_matlab/*_fallos.txt 2>/dev/null | while read -r f; do echo "$(basename "$f"): $(wc -l < "$f") fallos"; done
echo "--- memoria: $(free -h | awk 'NR==2{print "usada "$3" / "$2", disponible "$7}')  | $(uptime | sed 's/.*up/up/')"
