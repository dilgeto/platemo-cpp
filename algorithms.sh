# algorithms.sh — fuente única de qué algoritmos están habilitados en las pruebas del repo
# y en qué datasets de entrenamiento de redes (NN1-NN4 de PlatEMO = ds1-ds4 aquí).
# Lo leen run_experiments.sh, run_bayesian_search.sh y run_bayesian_search_slurm.sh.
#
# Para habilitar un algoritmo, o un dataset para él, edita solo este archivo.
# Un algoritmo con lista vacía está portado y funciona con --algo, pero queda
# fuera de los scripts de lanzamiento.
#
#   ds1 Statlog Australian | ds2 Climate | ds3 Statlog German | ds4 Sonar
#   ds5 Iris | ds6 Wine (solo los usan los algoritmos de la tesis)
#   ds7 ecoli | ds8 movement libras | ds9 colon | ds10 madelon | ds11 BASEHOCK
#   ds12 Hill Valley (sin ruido) | ds13 LSVT
#   (ds7-ds13 se generan con tools/convert_datasets.py)

declare -A ALGO_DATASETS=(
    [MOEACKF]="1 2 3 4 5 6 7 8"
    [SNSGAII]="1 2 3 4 5 6 7 8"
    [TSSPARSEEA]="1 2 3 4 7 8"
    [PMMOEA]="1 2 3 4 7 8"
    [DKCA]="1 2 3 7 8"            # sin ds4 (Sonar), decisión del usuario
    [SECSO]="1 2 3 4 7 8"         # los de su paper: German, Sonar, ecoli, libras (+ ds1, ds2 para completar)
    [SLMEA]="1 2 3 4 7 8 9 10 11" # los de su paper: colon, madelon, BASEHOCK (+ ds1-4, 7, 8 para completar)
    [SPARSEEA2]="1 2 3 4 7 8 12 13" # los de su paper: Sonar, Hill Valley, LSVT (+ ds1-3, 7, 8 para completar)
)

# algo_supports <ALGO> <dataset>: éxito si el algoritmo está habilitado para ese dataset.
algo_supports() {
    [[ " ${ALGO_DATASETS[$1]:-} " == *" $2 "* ]]
}
