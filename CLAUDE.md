# platemo-cpp

Ports en C++ de algoritmos multiobjetivo esparcidos de PlatEMO (MATLAB) para
entrenar redes neuronales: `SparseSNN` (spiking, el caso principal) y `SparseNN`
(ANN, línea base). Base de una tesis que se está convirtiendo en paper.

Algoritmos (`--algo`): `MOEACKF`, `SNSGAII` (los de la tesis), `PMMOEA`, `SECSO`,
`SLMEA`, `TSSPARSEEA`, `DKCA` (añadidos después).

## Compilar y ejecutar

```bash
cmake -S . -B build && cmake --build build -j
./build/platemo_cpp --problem SparseSNN --algo SLMEA --dataset 1 --nhidden 40 \
    --maxfe 20000 --binary-outputs 2 --wscale 15 --seed 1
./build/smop_bench SLMEA 1 100 1      # fidelidad: algoritmo, SMOP k, D, semilla
```

Requiere `../snn-simulator` junto a este directorio (rama `smoea-adaptation`; al
escribir esto tenía un cambio sin commit en `src/core/neuron.cpp`).

## Algoritmos en las pruebas del repo

`algorithms.sh` es la fuente única de qué algoritmo corre en qué dataset
(ds1–ds4 = NN1–NN4 de PlatEMO; ds7–ds11 abajo). Lo leen `run_experiments.sh`,
`run_bayesian_search.sh`, `run_bayesian_search_slurm.sh` y `list_combinations.sh`.

| Algoritmo | Datasets | Estado |
|---|---|---|
| MOEACKF, SNSGAII | 1–4 (y 5, 6) | los de la tesis |
| TSSPARSEEA, PMMOEA | 1–4 | habilitados |
| DKCA | 1–3 | habilitado, sin ds4 (decisión del usuario) |
| SECSO | 3, 4, 7, 8 | habilitado, los datasets de su paper |
| SLMEA | 9, 10, 11 | habilitado, los datasets de su paper |

ds7 ecoli, ds8 movement libras, ds9 colon, ds10 madelon, ds11 BASEHOCK. Se generan
con `python3 tools/convert_datasets.py` a partir de los originales en `data/`. Ese
script reordena las filas para que el primer 80 % sea estratificado (varios vienen
ordenados por clase); ds1–ds6 conservan el orden de PlatEMO. Su maxFE es 10000
(elegido por nosotros, no sale de los papers). El paper de SLMEA usa 20 neuronas
ocultas: lanzar ds9–ds11 con `NHIDDENS_LIST=20`.

La búsqueda se reanuda repitiendo el comando con el mismo `OUTDIR` (`TRIALS` es el
total por estudio). `TRIAL_JOBS` corre trials en paralelo dentro de un estudio.

Las combinaciones no habilitadas se omiten con un aviso. Para cambiar algo, editar
solo `algorithms.sh`. Con `ALGOS_LIST` y compañía se lanza sin editar los scripts:

```bash
ALGOS_LIST="TSSPARSEEA PMMOEA DKCA" DATASETS_LIST="1 2 3 4" RUNS=31 ./run_experiments.sh
ALGOS_LIST="TSSPARSEEA PMMOEA DKCA" DATASETS_LIST="1 2 3 4" ./run_bayesian_search.sh
ALGOS="SNSGAII MOEACKF TSSPARSEEA PMMOEA DKCA" sbatch --array=0-18 run_bayesian_search_slurm.sh
./list_combinations.sh SNSGAII MOEACKF TSSPARSEEA PMMOEA DKCA   # índices y --array
```

Otras variables de `run_experiments.sh`: `NHIDDENS_LIST`, `POPSIZE`, `JOBS`,
`OMP_THREADS`, `SEED`, `OUTDIR`, `BOOTSTRAP_EVAL`, `MAXFE_OVERRIDE` (pruebas cortas).
Los `MAXFE_<ALGO>_<DS>` de los nuevos copian los de la tesis (20000 en ds1–2, 40000
en ds3–4). La búsqueda bayesiana mantiene el espacio de la tesis para todos.

Análisis: `compare_algorithms.py`, `compare_fronts.py`, `compare_convergence.py`,
`compare_time.py` y `compare_bootstrap.py` aceptan `--algo-a` y `--algo-b` (por
defecto `moeackf` y `snsgaii`); `compare_platform.py` también, sin probar.
`analyze_connectivity.py` reconoce los nuevos algoritmos sin opciones. Ejemplo:
`python compare_algorithms.py --algo-a tssparseea --algo-b snsgaii --out comparison/hv_ts`.
Los datasets donde uno de los dos no corrió (DKCA en ds4) no aparecen.
`tools/moea_overhead_bench` acepta nombres de algoritmos tras `<D> <N> <maxFE>`.
Sobrecosto medido con D=2520 y 18000 evaluaciones (un hilo, sin simulador): SLMEA 6 s,
S-NSGA-II 9 s, TS-SparseEA 22 s, DKCA 26 s, PM-MOEA 62 s, S-ECSO 0,7 s. MOEA-CKF es el
más caro por su SVD: 102 s con D=680 y no terminó en ~13 min con D=2520.

Pendiente: `compare_platform.py` y `apply_corrections.py` no se probaron con los
nuevos; necesitan resultados ANN de MATLAB en el formato de `MATLAB_RESULTS`, que
solo existe para S-NSGA-II y MOEA-CKF.

## PENDIENTE: diferencias de MOEA-CKF con el original (NO corregir todavía)

Decisión del usuario: se deja como está por ahora. No modificar nada de
`include/algorithms/moeackf/` sin que lo pida, y tener presente que los resultados
de MOEA-CKF (incluidos los de la tesis) salen de este código.

Detectado leyendo el código contra `PlatEMO/.../MOEA-CKF/`.

1. `SparsityAnalysis.hpp` — los grupos SV/NSV se calculan solo en la primera
   generación y luego se reutilizan (`if (allSame || !NSV_prev.empty() ...)`).
   El original ejecuta k-means en **cada** generación.
2. `SparsityAnalysis.hpp` — k-means se aplica sobre el fitness **ya ajustado** por
   frecuencia; el original agrupa **antes** de ajustar.
3. `SparsityAnalysis.hpp` — se devuelve el fitness **sin** ajustar; el original
   devuelve el ajustado, así que el ajuste se acumula entre generaciones.
4. `BinaryMutation.hpp` — con una máscara (o subgrupo) vacía o llena muta con
   tasa basada en `r = 1/D`; en el original `r = 0` y no muta.

**Efecto medido** (SMOP, mediana de IGD contra el original, Mann-Whitney con Holm;
las correcciones se probaron en copias fuera del repositorio):

| Variante | Problemas con diferencia, de 8 (D=100, 15 semillas) |
|---|---|
| Código actual | 7 (peor que el original) |
| Corregidos solo 1–3 | 7 |
| Corregido solo 4 | 1 (SMOP6) |
| Corregidos 1–4 | 1 (SMOP6) |

El punto 4 explica casi todo en D=100. En D=500 (5 semillas, sin potencia para la
prueba) sigue habiendo una brecha clara en SMOP1, 2 y 7 aun con las correcciones:
queda al menos otra causa sin identificar. El efecto en `SparseSNN` no se ha medido.

Al corregirlo habrá que repetir las corridas de MOEA-CKF.

Aparte: S-NSGA-II en C++ también difiere del original en SMOP1 y SMOP7 (D=100),
a favor del C++. No se ha investigado la causa.

## Decisiones tomadas

- **Ports fieles al original**, también donde el original se comporta mal en SNN
  (ver sondas más abajo). No añadir "mejoras" sin pedirlo.
- **Hiperparámetros como en la tesis**: mismo espacio de búsqueda externa para
  todos. Los parámetros internos de cada algoritmo quedan en sus valores
  originales (constantes al inicio de cada archivo). De los operadores, los nuevos
  solo usan `disC`, `disM`, `proM` en la parte real; `SECSO` no usa ninguno.
  `disSM`, `proSM`, `sLower`, `sUpper` solo afectan a S-NSGA-II.
- **Reproducibilidad resuelta en este repo**, sin tocar `snn-simulator`:
  `include/problems/SeededSpiking.hpp` replica el `PoissonEncoder` y el desempate
  del `ClassificationDecoder` con semilla derivada de `--seed`. Si esas clases
  cambian en el simulador, hay que reflejarlo aquí. Las corridas anteriores a este
  cambio no eran reproducibles por semilla.

## Limitaciones que deben constar al reportar resultados

- **Las sondas de una variable no informan en `SparseSNN`.** MOEA-CKF,
  TS-SparseEA y DKCA evalúan redes con una sola sinapsis activa. Sin camino
  entrada→oculta→salida no hay spikes de salida (comprobado para las 4
  arquitecturas, Poisson y TTFS), y el desempate al azar convierte el error en
  ruido. Evaluaciones gastadas con 40 ocultas y 2 salidas:

  | ds | D | MOEA-CKF, TS-SparseEA (5·D) | DKCA (6·D+2) | maxFE |
  |---|---|---|---|---|
  | 1 | 680 | 3400 | 4082 | 20000 |
  | 2 | 840 | 4200 | 5042 | 20000 |
  | 3 | 1080 | 5400 | 6482 | 40000 |
  | 4 | 2520 | 12600 | 15122 | 40000 |

- **DKCA y el presupuesto de la búsqueda bayesiana.** La tesis usa entre 9900 y
  28300 evaluaciones con 20, 40 y 80 ocultas. Con 80, la inicialización de DKCA
  (≈ 6·D+4·d1+2+N) casi lo agota, y en ds4 (D=5040, > 30000) lo supera: no llega
  a evolucionar. Revisar antes de lanzar la búsqueda.
- **S-ECSO hace menos evaluaciones que `maxFE`.** El original fuerza
  `FE = maxFE` para detenerse. Los CSV traen `fe_used` y `evals` (reales).
- Los scripts `compare_*.py` y `comparison_lib.py` solo comparan MOEA-CKF con
  S-NSGA-II.

## Desviaciones deliberadas respecto de los originales

Solo donde el original se cae o no puede traducirse:

- **S-ECSO:** índices de subenjambres `[0, s, 2s]`; el original falla con N
  múltiplo de 3 (idéntico con N=100). Si un objetivo tiene rango 0 al truncar, se
  divide por 1.
- **SLMEA:** mínimo 1 grupo (el original se cae si `numGroup` llega a 0). Sin rama
  GPU.
- **DKCA:** si no se selecciona ninguna dimensión, sigue sin población reducida y
  avisa por stderr. Conserva solo las sondas con objetivos distintos (equivalente,
  menos memoria).
- **PM-MOEA:** patrones con objetivo 0/0 van al frente 1; se detiene tras 1000
  generaciones sin hijos nuevos.
- **TS-SparseEA:** las evaluaciones una a una se agrupan en lotes.

Rarezas del original que **sí** se conservan (no "arreglarlas" sin decidirlo):
DKCA indexa `Fitness` con posiciones de la población reducida; TS-SparseEA usa en
la primera iteración de la etapa 1 índices de la población deduplicada; S-ECSO
resamplea fuera de rango con `rand*(upper-lower)` sin sumar `lower`. Con los
presupuestos actuales la etapa 1 de TS-SparseEA no llega a iterar.

## Validación de los ports (datos en `tools/validacion/`)

- **SMOP1–8, D=100 (15 semillas):** PMMOEA, SECSO, SLMEA, TSSPARSEEA y DKCA sin
  diferencias significativas con el original (0 de 8). No demuestra equivalencia.
- **SMOP1–8, D=500 (5 semillas):** muestra demasiado pequeña para la prueba;
  medianas parecidas, salvo PMMOEA, cerca de un 20 % peor en SMOP1, 2 y 7.
- **SparseNN (ANN):** HV medio a ≤ 0.011 del original en las 5 nuevas × 4 datasets,
  salvo PMMOEA en ds4 (0.840 frente a 0.824).
- La referencia es Octave, no MATLAB.

## Estructura

- `include/algorithms/<nombre>/` — un directorio por algoritmo.
- `include/utils/` — piezas comunes de los nuevos: `GAhalf.hpp`,
  `MaskOperators.hpp`, `SparseEnvSelection.hpp`, `Truncation.hpp`,
  `MatrixUtils.hpp`. MOEA-CKF y S-NSGA-II mantienen sus propias copias.
- `include/problems/` — `SparseSNN`, `SparseNN`. La adaptación a SNN vive aquí:
  los algoritmos solo llaman a `prob.Evaluation(Dec ∘ Mask)` por lotes.
- `tools/smop_bench.cpp` — SMOP1–8 + IGD para verificar fidelidad.
