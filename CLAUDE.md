# platemo-cpp

Ports en C++ de algoritmos multiobjetivo esparcidos de PlatEMO (MATLAB) para
entrenar redes neuronales: `SparseSNN` (spiking, el caso principal) y `SparseNN`
(ANN, línea base). Base de una tesis que se está convirtiendo en paper.

Algoritmos (`--algo`): `MOEACKF`, `SNSGAII` (los de la tesis), `PMMOEA`, `SECSO`,
`SLMEA`, `TSSPARSEEA`, `DKCA` y `SPARSEEA2` (añadidos después).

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
| MOEACKF, SNSGAII | 1–4 (y 5, 6, 7, 8) | los de la tesis |
| TSSPARSEEA, PMMOEA | 1–4, 7, 8 | habilitados |
| DKCA | 1–3, 7, 8 | habilitado, sin ds4 (decisión del usuario) |
| SECSO | 1–4, 7, 8 | los de su paper son 3, 4, 7, 8; ds1 y ds2 para completar la matriz |
| SLMEA | 1–4, 7, 8, 9, 10, 11 | los de su paper son 9–11; el resto para completar la matriz |
| SPARSEEA2 | 1–4, 7, 8, 12, 13 | los de su paper son 4, 12, 13 (Sonar, Hill Valley, LSVT); el resto para completar |

Hecho (búsqueda y 31 corridas): ver la matriz de "Experimentos pendientes"; lo habilitado y no hecho
está ahí. `ds5` y `ds6` (Iris, Wine) no se usan salvo por los de la tesis, sin datos.

ds7 ecoli, ds8 movement libras, ds9 colon, ds10 madelon, ds11 BASEHOCK, ds12 Hill Valley
(versión sin ruido, archivos de entrenamiento y prueba de UCI unidos: 1212 muestras, 100
variables), ds13 LSVT (126 muestras, 310 variables; hojas `Data` y `Binary response` del xlsx;
es el de PlatEMO salvo su redondeo a 6 cifras significativas). Se generan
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

Análisis: `compare_multi.py` compara N algoritmos por dataset (HV, complejidad/error/tamaño
del frente de la mejor red, FE al 95 % del HV, tiempo; Friedman + Wilcoxon pareado con Holm +
Â12; figuras de HV, frente combinado, bandas de complejidad y convergencia). Los
`compare_algorithms.py`, `compare_fronts.py`, `compare_convergence.py`, `compare_time.py` y
`compare_bootstrap.py` comparan solo pares (`--algo-a`, `--algo-b`; por defecto `moeackf` y
`snsgaii`); `compare_platform.py` también, sin probar (con la ANN en MATLAB se usa `compare_ann_snn.py`, los 8 algoritmos). `plot_hv.py` dibuja HV de un par.
`analyze_connectivity.py` reconoce todos los algoritmos, pero solo sirve con redes de 2 salidas
(no ecoli ni libras). Ejemplo:
`python compare_multi.py --results-dir results_tesis/principal --algos snsgaii moeackf tssparseea pmmoea dkca secso --out comparison_6algos`.
Un dataset donde un algoritmo no corrió simplemente no lo incluye.
Comparación de los 8 algoritmos en ds1–4, 7 y 8 (16-dic): `comparison_8algos/` (`informe.md`, `friedman.csv`,
`pares_wilcoxon_holm.csv`, figuras); `--results-dir results_tesis/principal --algos snsgaii moeackf tssparseea pmmoea dkca
secso slmea sparseea2`. Friedman del HV significativo en los 6 datasets (p < 2e-10). Ojo: FE al 95 % en ds8 es 100 en todos
(degenerado, da χ²=inf) y ds4 tiene 7 algoritmos (sin DKCA), así que sus rangos no se promedian con los demás sin cuidado.
`tools/moea_overhead_bench` acepta nombres de algoritmos tras `<D> <N> <maxFE>`.
Sobrecosto medido con D=2520 y 18000 evaluaciones (un hilo, sin simulador): SLMEA 6 s,
S-NSGA-II 9 s, TS-SparseEA 22 s, DKCA 26 s, PM-MOEA 62 s, S-ECSO 0,7 s. MOEA-CKF es el
más caro por su SVD: 102 s con D=680 y no terminó en ~13 min con D=2520.

Pendiente: `compare_platform.py` y `apply_corrections.py` no se probaron con los
nuevos; necesitan resultados ANN de MATLAB en el formato de `MATLAB_RESULTS`, que
solo existe para S-NSGA-II y MOEA-CKF.

## PENDIENTE (hoja de ruta)

Decisiones del usuario aún abiertas:

1. **Empates en las salidas.** El decodificador sortea la clase cuando las salidas empatan (o
   ninguna dispara), y los algoritmos tienden a quedarse con redes a las que el sorteo
   favoreció: el HV de entrenamiento es optimista (re-evaluando el frente en ds1, 20 ocultas,
   6000 FE: S-NSGA-II −0,04, PM-MOEA −0,01 a −0,03, MOEA-CKF −0,004 a −0,017, TS-SparseEA y
   DKCA ≤ 0,014). Opciones: (a) dejar el problema y reportar el error de **prueba**
   re-evaluado; (b) contar los empates como error (cambia el problema: repetir todos los
   estudios y corridas). Paso previo hecho (23-dic): `tools/reevaluar_guardado.cpp` re-evalúa los
   `*_front.csv` guardados (3 semillas de desempate; HV guardado = `results.csv`, dif. 0) en las 47
   combinaciones de `results_tesis/principal/`, con el codificador y los parámetros del trial cuyo
   `wScale` coincide con el de los frentes (`comparison_reevaluacion/`: un TSV por combinación,
   `resumen.py`). Mediana de la caída del HV al re-evaluar el entrenamiento (de prueba): ds1 −0,010
   (−0,015), ds2 −0,007 (−0,003), ds3 −0,016 (−0,019), ds4 −0,058 (−0,089), ds7 −0,012 (−0,023), ds8
   −0,028 (−0,046); peores casos ds3 MOEA-CKF −0,090 y ds4 PM-MOEA −0,147 / TS-SparseEA −0,136 (hasta
   77 % de las muestras sin ganador único en la mejor red de PM-MOEA ds4). El orden de algoritmos casi
   no cambia en ds4 y ds7 (Spearman 0,96–0,98), pero sí en ds2 y ds3 (0,2–0,3 o negativo), donde los 8
   están a ≤ 0,02 de HV. En ds7/ds8 los ganadores TTFS dejan 3 % / 23 % de muestras sin spikes de salida
   y 16 % / 30 % empatadas. Falta decidir (a) o (b).
2. **Matriz algoritmo × dataset incompleta** (DKCA ds1–3, S-ECSO ds3/4/7/8, SLMEA ds9–11): no
   hay ranking global. (a) comparación central en ds1–ds4 y los datasets de cada paper como
   extensión, o (b) completar (S-ECSO ds1–2, SLMEA ds1–4).
3. **Cobertura de Poisson.** En 22 de 26 estudios Optuna dejó a Poisson solo 3 trials (los
   aleatorios iniciales; semilla 42 fija). Opciones: (A) declararlo, (B) 31 corridas también
   con el mejor trial Poisson de cada estudio, (C) búsqueda solo con Poisson (falta un flag
   en `bayesian_search.py`).
4. Qué búsqueda usar para S-NSGA-II y MOEA-CKF en el paper (agosto o diciembre); remuestreo
   para los nuevos; SNN contra ANN (aplazado); experimento de tiempo dedicado (B) o banco de
   sobrecosto (C), que se corre en el portátil.
5. Correcciones de MOEA-CKF (sección siguiente).

Experimentos pendientes:

- **SLMEA, 31 corridas con 50 000 evaluaciones y 20 ocultas.** Primero colon y madelon
  (500 hebras, ~9 h):
  `ALGOS_LIST=SLMEA DATASETS_LIST="10 9" NHIDDENS_LIST=20 RUNS=31 MAXFE_OVERRIDE=50000 JOBS=10 OMP_THREADS=50 OMP_WAIT_POLICY=passive PARAMS_TABLE=$PWD/params_table.sh OUTDIR=$PWD/results_slmea_50k ./run_experiments.sh`.
  BASEHOCK después (`DATASETS_LIST=11`, ~50 h con 500 hebras; reanudable con `RESUME_DIR`).
  Antes de gastar BASEHOCK mirar si colon y madelon aprenden: mejor error de entrenamiento
  (mínimo de `f2_train_error` del frente) frente a la clase mayoritaria (colon 0,36, madelon
  0,5). Colon ya mostró **no** aprender (re-evaluado: ~0,52 en entrenamiento); madelon y
  BASEHOCK sin verificar (`reeval_ds10.txt`, `reeval_ds11.txt`, del clúster, sin traer).
- **Matriz algoritmo × dataset (SNN): completa en ds1–4, 7 y 8** (60 trials y 31 corridas con semillas 50–80 en las
  47 combinaciones habilitadas; DKCA sin ds4), ya ordenada en `results_tesis/principal/`. Búsquedas en `bo_results/cluster/`
  (y `cluster_ds8/` para ds8: 30000 FE, 20 y 40 ocultas). Sin hacer: SLMEA ds9–11 (búsqueda lista, faltan finales),
  SparseEA2 ds12 y ds13. `lanzar_faltantes.sh` sigue sirviendo para rehacer algo.
- **ANN en MATLAB sin Python (17-dic, `matlab/LEEME.md`).** Camino alternativo a `matlab_ann.py`, para correr directamente en un
  equipo con MATLAB (Rocky Linux): `matlab/lanzar.sh` (un `matlab -batch` por combinación, `JOBS` a la vez) → `ann_run.m` →
  `ann_search.m` (60 trials, **TPE propio** `ann_tpe.m`, no Optuna; log CSV por estudio, reanudable) → `ann_final.m` (31 corridas).
  Mismo espacio, presupuestos y semillas que `matlab_ann.py` (`ann_config.m`, `ann_space.m`); salidas en `bo_results/cluster_matlab/`
  y `results_matlab/` con el mismo formato. Paquete portable: `tools/empaquetar_matlab.sh` → `ann_matlab.tar.gz` (trae la copia de
  PlatEMO usada, los .m y los CSV de ds7/ds8). Probado solo en Octave con un `ann_one` simulado (búsqueda, reanudación, lanzador);
  `ann_selfcheck` ya corrió en MATLAB R2023a (Rocky, 17-dic): `Sparse_NN_CSV` = `Sparse_NN` (dif. 0) y 7 de 8 algoritmos bien; S-ECSO original se cae con N múltiplo de 3 (ECSO.m) y PM-MOEA exige N par (Operator.m): se usa N+1 en esos casos (`ann_decode.m`, `fix_n` en `matlab_ann.py`). El selfcheck repetido con esa corrección pasó completo (21-dic, "TODO OK").
- **Versión ANN de la matriz, en MATLAB con el PlatEMO original** (decisión del usuario: la línea base ANN es el código
  original, no el port). `matlab_ann.py` (Optuna → 31 corridas) llama a `matlab -batch` sobre `matlab/`:
  `ann_one.m` (una ejecución con el algoritmo original sobre `Sparse_NN`; HV = métrica `HV` de PlatEMO con `Problem.optimum`,
  igual que `HV.hpp`; `rng(seed)`, a diferencia de `platemo()` que hace `rng('shuffle')`), `ann_trial.m` (un trial × una red
  oculta; el orquestador promedia 20/40/80, ds8 20/40) y `ann_final.m` (31 corridas, semillas 50–80, 40 ocultas, reanudable;
  deja `ds<N>_<algo>_matlab/ds<N>_<algo>_matlab.csv` con `accuracy,complexity,hv` —el formato de `MATLAB_RESULTS` que lee
  `compare_platform.py`— más seed, tiempo y `*_front.csv`). 47 combinaciones (`algorithms.sh`; DKCA sin ds4). Mismos maxFE que la SNN
  (búsqueda 9900/11500/13900/28300/10000/30000; finales 20000/20000/40000/40000/10000/30000).
  `python matlab_ann.py listar|busqueda|tablas|finales` (`--jobs`, `--trial-jobs`, `--algos`, `--datasets`, `--maxfe`, `--gpu`,
  `--dry-run`); estudios `matlab_bo_<ALGO>_ds<DS>` en `bo_results/cluster_matlab/`, finales en `results_matlab/`,
  `MATLAB_CMD`/`MATLAB_FLAGS`/`PLATEMO_DIR` configuran la llamada.
  **Hiperparámetros: solo los nativos del original + N.** PlatEMO fija `disC/disM/proM` dentro de los operadores y casi
  ningún algoritmo expone parámetros: MOEA-CKF, PM-MOEA y SparseEA2 no tienen ninguno, SLMEA solo `useGPU`. Se busca `N`
  (30–200) en todos más: S-NSGA-II `sLower`, `sGap` (`{@vssps,sLower,sUpper}`); S-ECSO `LMax`, `LMin`; TS-SparseEA `r_eva`,
  `nGroup`; DKCA `t`, `k`. Los rangos de los nativos son elección nuestra (el original no los da). **El espacio NO es el de
  la SNN** (allí se buscan disC, disM, proM, … y N queda en 100): la comparación SNN–ANN es entre configuraciones afinadas
  con espacios distintos. `--no-tune-n` deja N=100 y los 4 sin parámetros nativos corren con valores por defecto.
  **GPU:** el único código original con rama GPU es SLMEA (`useGPU`); `--gpu` lo activa. El resto (los otros 7 algoritmos y
  `Sparse_NN`) no usa GPU. **ds7/ds8:** el `Sparse_NN` original solo trae ds1–4; `matlab/Sparse_NN_CSV.m` es una copia con los
  datos de `data/Dataset_NN_<n>.csv` (mismo reparto que el C++; guarda de desviación cero y etiquetas 0..K−1), usada solo en ds7 y ds8.
  **Sin probar con MATLAB:** no hay MATLAB en el portátil. Verificado: el orquestador con un `matlab` simulado y la lógica de
  `ann_trial`/`ann_final` en Octave con un `ann_one` simulado; `ann_one.m` y `Sparse_NN_CSV.m` nunca se ejecutaron (el PlatEMO
  original no carga en Octave). Antes de lanzar: `verificar` en MATLAB real.
  Requiere MATLAB R2019a o superior (`-batch`), no Octave. **Primero** `python matlab_ann.py verificar [--gpu]` (`matlab/ann_selfcheck.m`: compara
  `Sparse_NN_CSV` con `Sparse_NN` en ds1, corre los 8 algoritmos en ds1 y ds7 con presupuesto minúsculo y prueba los parámetros nativos).
  Cada proceso MATLAB ocupa una licencia/sesión; `--jobs × --trial-jobs × nº de redes` son procesos simultáneos.
  Los resultados no son bit a bit comparables con el C++ (RNG distinto). Además, `lanzar_faltantes.sh ann-busqueda|ann-tablas|ann`
  (versión C++ del `SparseNN`, con el mismo espacio de operadores que la SNN, estudios `ann_bo_*`) sigue disponible como
  alternativa o validación del port; no es la línea base elegida. Probado solo con presupuestos minúsculos.
- **ANN en MATLAB: corrida real (18–22 dic) y cosas raras por revisar.** Se ejecutó en el servidor Rocky (12 hebras, 16 GB) con
  `matlab/lanzar.sh` (colas `JOBS` y `JOBS_HEAVY`; `matlab/estado.sh` resume el avance y `ann_search`/`ann_final` toleran fallos del
  original). Traído al portátil: `bo_results/cluster_matlab/` (CSV y JSON por estudio), `results_matlab/` (31 corridas por
  combinación) y `logs_matlab_servidor/`. **45 de 47 combinaciones completas** (búsqueda 60 trials + 31 corridas, 0 fallos, evals ≈ maxFE).
  Faltan **PM-MOEA ds4** (búsqueda 40/60 al traerlo; sin finales) y **DKCA ds2** (2/60: se cayó en el trial 2; relanzar con
  `STAGE=all ALGOS_LIST=DKCA DATASETS_LIST=2 JOBS=1 ./matlab/lanzar.sh` tras copiar `ann_search.m`/`ann_final.m` nuevos). Repetir el `rsync`
  (es incremental) al terminar. Comparación SNN–ANN: `python compare_ann_snn.py` → `comparison_ann_snn/` (`informe.md`, `summary.csv`,
  `ds*_ann_vs_snn.md`): las métricas de la tesis (HV, complejidad y accuracy de entrenamiento de la mejor red; Mann-Whitney, Â12 no
  pareado, Holm por dataset × algoritmo con m=3), extendidas a los 8 algoritmos. Resultado (45 combinaciones): la ANN gana en HV en 44
  (efecto grande en 44; única a favor de la SNN: PM-MOEA ds2); brecha enorme en ds7 y ds8 (ds8: SNN ≈ 0,24–0,29, ANN 0,44–0,68). Local no hay
  pandas/scipy: usar un venv aparte con `numpy pandas scipy matplotlib`.
  Figuras para publicación: `python plot_ann_snn.py [--width 7.16] [--lang es|en]` → `comparison_ann_snn/fig_diferencias.pdf/.png` (heatmap de la mediana
  ANN − SNN por algoritmo × dataset, 3 paneles; azul = ANN mejor, rojo = SNN mejor, rayado = no significativo tras Holm) y `fig_pruebas.pdf/.png`
  (Â12 orientado = P(ANN mejor) con estrellas de Mann-Whitney + Holm). Filas ordenadas por Â12 medio en HV.
  **Cosas raras (anotadas para revisar cuando haga falta; no se ha decidido nada):**
  1. *PM-MOEA ds2 colapsa:* las 31 corridas dan exactamente HV 0,9211 (mínimo = mediana), complejidad ~0,001 y accuracy 0,914: todas
     llegan al mismo frente trivial (¿red nula + clase mayoritaria?). TS-SparseEA ds2 tiene el mismo HV mínimo. Resultado real del
     original, pero hay que declararlo (y mirar el frente de una corrida).
  2. *Redes densas:* la red de mejor accuracy de S-ECSO tiene complejidad 1,000 (todos los pesos) en ds2, ds3, ds4, ds7 y ds8; S-NSGA-II
     también es muy densa en ds2 (0,85), ds7 (0,72) y ds8 (0,58). Su HV es alto pero con redes densas: relevante para un paper sobre esparcidad.
     Mirar el frente completo y no solo la mejor red.
  3. *Trials patológicos de PM-MOEA ds4:* trial 7 = 9,3 h y trial 20 = **66 h** (N=53 y 49); los demás, 5–40 min (la media de
     `estado.sh` engaña). El mismo riesgo puede haber en sus 31 corridas finales (`ann_final` las corre en serie en un solo proceso):
     medir una corrida antes de lanzar; si hace falta, repartir rangos de corridas entre procesos.
  4. *DKCA original se cae al azar:* `DimSelection` deja 0 dimensiones (`d1 = 0`) y `SOLUTION` falla ("Index in position 2 is invalid");
     pasa cuando ninguna sonda de una variable queda no dominada por la red nula (más probable con `t` bajo, rama `intersect`). En la
     búsqueda el trial fallido cuenta HV = 0 y queda en `<estudio>_fallos.txt`; en las finales una corrida caída se marca `failed:true`
     y no entra en la tabla (sin reintento: misma semilla, mismo fallo). Si ocurre, esa combinación queda con < 31 corridas válidas
     (declararlo; rompe el equilibrio de las pruebas). Hasta ahora 0 fallos en las 45 completas.
  5. *Comparación SNN–ANN:* espacios de búsqueda distintos, pesos de la ANN sin las restricciones de la SNN, RNG distinto, y el accuracy
     es de **entrenamiento** (en la SNN inflado por los empates de las salidas, ver el punto 1 de la hoja de ruta). Las medianas de tiempo
     de las corridas MATLAB no son comparables (cargas distintas) ni con las de C++.
  6. *Detalles del original:* S-ECSO sobrepasa maxFE hasta ~1 % (el port C++ hace menos); `pdist2` de TS-SparseEA imprime avisos de la
     métrica coseno (inocuos; los logs de TSSPARSEEA pesan decenas de MB).
- **ANN sin gradiente (control, 28-dic; decisión del usuario: opción 1, ds7 no se modifica).** Diagnóstico de ds7 con
  `tools/confusion_guardado.cpp` (matriz de confusión de la mejor red de cada frente guardado): 154 de 248 redes SNN predicen
  solo 2 clases (cp e im; recall de las demás 0,00–0,08), con 5–70 pesos de 640. `SparseNN` tiene `--no-finetune` (quita la época
  de backprop de `CalDec`, que el PlatEMO original hace por solución **sin contarla como evaluación**; por defecto sigue activa).
  Prueba pequeña (ds7, 40 ocultas, 10000 FE, 5 semillas, parámetros por defecto): S-NSGA-II sin backprop HV 0,672 = SNN (0,673),
  con backprop 0,824; SLMEA 0,779 (con 0,863; SNN 0,670); TS-SparseEA 0,780 (con 0,847; SNN 0,642). Es decir, el gradiente explica
  entre la mitad y toda la brecha SNN–ANN en ds7. **Declarar en el paper** que la ANN base lleva gradiente y la SNN no.
  Experimento completo (pendiente de correr en el clúster; una corrida tarda segundos, MOEA-CKF en ds4 > 5 min con 1 hilo):
  `./lanzar_faltantes.sh ann-sin-grad` (47 combinaciones × 31 corridas, `NO_FINETUNE=true` en `run_experiments.sh`, sin tabla de
  hiperparámetros, salida en `results_ann_sin_gradiente/`); ordenar con `tools/organizar_resultados.py --agregar <carpeta>
  --datasets 1 2 3 4 7 --destino ann_sin_gradiente` y `--datasets 8 --destino ann_sin_gradiente_ds8`; analizar con
  `python compare_ann_sin_gradiente.py` (SNN / ANN-sg / ANN-MATLAB por dataset × algoritmo, fracción de la brecha de HV debida al
  gradiente; salida en `comparison_ann_sin_gradiente/`). **El backprop de `CalDec` no conserva la esparcidad** (medido en el port, 200 soluciones al azar, 40 ocultas, densidad antes → después: ds7 0,01→0,10, 0,05→0,37, 0,20→0,87, 0,50→1,00; ds1 0,05→0,13, 0,20→0,40; ningún peso se anula; el error de entrenamiento baja, p. ej. ds7 0,84→0,50): la complejidad de la ANN se mide tras rellenar ceros (igual en el original). S-NSGA-II (`vssps`) evalúa `CalObj` sobre los pesos *antes* del backprop pero guarda los afinados, también en el original. Probado solo con una corrida de 3000 FE. Limitación: ANN-sg usa parámetros
  por defecto (la SNN está afinada), así que el control es conservador.
- **SparseEA2:** ds1–ds4 listos (búsqueda de 60 trials en `bo_results/cluster/` y 31 corridas en
  `results_tesis/principal/`). ds12 (4/60
  trials) y ds13 (2/60) quedaron interrumpidos: se reanudan con el mismo comando; trials de ~6,4 y
  ~7,7 min con 60 hebras por proceso (mejor que el estimado). Falta validarlo contra el original.
- **SparseEA2** (ds12, ds13): falta la búsqueda (60 trials) y las 31 corridas. Presupuestos (regla de la tesis: 5·D con D del tamaño mayor + 100 + 3000):
  búsqueda ds4 28300 (ya usado), ds12 **44300**, ds13 **128300**; finales (40 ocultas) ya en
  `run_experiments.sh`: ds4 40000, ds12 23700, ds13 65700. Costo estimado (de 8 evaluaciones,
  orden de magnitud): ~2000 horas-núcleo por estudio en ds12 y ds13, ~300 en ds4; con ~410
  hebras unas 16 h. Las sondas de una variable consumen ~93 % de ese presupuesto y no informan
  en `SparseSNN` (limitación ya documentada). Lanzamiento de la búsqueda:
  `for cfg in "4 28300 17" "12 44300 60" "13 128300 60"; do read -r ds fe t <<< "$cfg"; ALGOS_LIST=SPARSEEA2 DATASETS_LIST=$ds MAXFE=$fe TRIALS=60 MODE=mixed OMP_NUM_THREADS=$t OMP_WAIT_POLICY=passive OUTDIR=$PWD/bo_results/cluster ./run_bayesian_search.sh & done; wait`

- **Baseline de gradientes subrogados (idea, 16-dic; `sg/`).** Entrenar la SNN con snnTorch (LIF) y gradientes subrogados,
  con la misma búsqueda Optuna (60 trials, HV medio de 20/40/80 ocultas, TPE semilla 42) y 31 corridas (semillas 50–80) en ds1–4, 7, 8.
  Decisiones del usuario: neurona LIF de snnTorch (no Izhikevich), pesos **sin restringir** (con signo; ventaja de SG que se debe
  declarar), **cómputo igualado** (maxFE pasadas adelante ≈ maxFE/(época÷adelante) épocas), dispersión por **poda por magnitud
  iterativa** primero y **RigL/SET** después. La complejidad es el eje del frente (se barre la densidad), no un hiperparámetro a
  optimizar; el HV se calcula con la normalización de `HV.hpp`. Comparar con Mann-Whitney (semilla nominal). Hay que portar a Python el
  codificador de Poisson con periodo refractario y el decodificador con desempate. Fase 0 hecha: `sg/validar_hv.py` (HV de Python vs
  `results.csv`: 1457 corridas, diferencia máx. 5e-7 = el redondeo a 6 decimales; **pasa**) y `sg/medir_tiempo.py` (sin probar: no hay
  torch en el portátil; correr en el clúster con el `.venv`). `sg/comun.py` replica `loadData` (ds1 552/138, ds8 288/72).

- **`SparseLIF` (28-dic; `lif/`, fases 1–3 hechas, falta integrar y correr).** `Sparse_NN` con neuronas LIF y el mismo
  flujo del original (pesos [-1,1] con bias, inicialización, 1 época de gradiente por solución en `CalDec` que densifica y no
  cuenta como evaluación; `--no-finetune` la quita). Los algoritmos siguen en C++ (`include/problems/SparseLIF.hpp`) y la red la
  calcula snnTorch en un proceso Python (`lif/lif_worker.py`, por tubería; intérprete en `LIF_PYTHON`, hebras en `LIF_THREADS`).
  Z = spikes/T, error cuadrático como el original, empates → primera clase. Entrada `--lif-encoder current|poisson|ttfs`
  (current por defecto; los spikes se generan una vez por corrida). Decisiones del usuario: snnTorch (no un LIF propio en C++),
  corriente directa intercambiable, pesos [-1,1].
  `python3 lif/validar.py` (pasa): adelante, gradiente y objetivos = referencia de una sola red; bloque = una a una; el frente de
  C++ se recalcula igual y no cambia con las hebras; `SparseNN` da frentes idénticos a los de antes.
  Piloto (`lif/piloto.py` y corridas de 3000 FE, 40 ocultas, 3 semillas, `--lif-float32`, parámetros por defecto), HV mediano
  sin gradiente → pendiente 25 / pendiente 5: ds1 S-NSGA-II 0,866 → 0,886/0,900; ds1 SLMEA 0,865 → 0,885/0,873; ds7 S-NSGA-II
  0,610 → 0,739/0,851; ds7 SLMEA 0,761 → 0,747/0,778. ANN (sin → con): 0,867→0,891; 0,872→0,891; 0,672→0,781; 0,780→0,844.
  En redes al azar `current` aprende más que `poisson` y `ttfs`, y `float32` da los mismos errores que `float64` en 1,6–3 veces
  menos tiempo. Costo: 30–55 ms por evaluación (1 hebra, 6 procesos en el portátil), es decir ≥ 2500 horas-núcleo para las 47
  combinaciones (búsqueda + finales), extrapolado desde ds1 y ds7.
  **Fase 4 hecha** (pendiente del subrogado fijada en **5**, decisión del usuario; la columna "pendiente 5" del piloto):
  `PROBLEM=SparseLIF` en `run_experiments.sh` y `run_bayesian_search.sh` (estudios `lif_bo_*`, mismo espacio que la ANN, `lif/entorno.sh`
  elige `LIF_PYTHON` y fija 1 hebra), `extract_best_params.py --problem SparseLIF`, y en `lanzar_faltantes.sh`:
  `lif-busqueda` → `lif-tablas` → `lif` / `lif-sin-grad` (el control usa la **misma** tabla que `lif`, a diferencia de `ann-sin-grad`,
  que usa valores por defecto). `LIF_JOBS` (288), `LIF_TJ` (4), `LIF_ENCODER` (current; otra entrada usa carpetas y tabla propias,
  con sufijo). Ordenar siempre con `--destino` (sin él, `organizar_resultados.py` pisa `principal/`, la SNN). Probada la cadena con
  presupuestos mínimos en el portátil. Clúster: 576 hebras y > 700 GB de RAM; antes de lanzar, instalar torch, snntorch y optuna y
  medir `LIF_MAX_ELEMS=5e6 JOBS_LIST="144 288 432 576" DATASET=3 ./lif/escalado.sh` (~0,47 GiB por corrida; las hebras de torch
  casi no aceleran). **Falta:** el experimento y el análisis LIF contra SNN y ANN.

Análisis, figuras y texto pendientes:

- Regenerar las figuras de convergencia e importancia (fANOVA) de la búsqueda:
  `regen_hyperparam_figures.py` apunta a rutas de otra máquina (usar `bo_results/tesis_agosto`).
- Rehacer las familias de Holm de `apply_corrections.py` (eran 56 pruebas en 20 familias para
  2 algoritmos con ANN); diagrama de diferencia crítica; tablas de remuestreo y tiempo.
- Corregir `docs/metodologia_comparacion.md` (semillas 50–80; la tabla de tiempos de la tesis
  sale de las 31 corridas finales, no de `time_experiments`).
- Texto: tabla de datasets (ds7–ds11), narrativa de selección de algoritmos (la matriz C1–C3
  cubre 6 y ahora hay 8), espacio de búsqueda con "n.a." por algoritmo, figuras de la búsqueda
  resumidas (26 estudios son demasiadas).
- **Commit de todo** (nada está commiteado: ports nuevos, `SeededSpiking`, scripts, datasets
  `Dataset_NN_7..11.csv`, herramientas) y copiar el código al clúster tras cada cambio.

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
  solo usan `disC`, `disM`, `proM` en la parte real (`SPARSEEA2` solo `disC` y `disM`);
  `SECSO` no usa ninguno.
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
- SparseEA2 también hace 5·D evaluaciones de sondas de una variable (como TS-SparseEA y
  MOEA-CKF), que no informan en `SparseSNN`.
- Los `compare_*.py` (salvo `compare_multi.py`) comparan solo pares.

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
- **SparseEA2:** de las sondas solo conserva las de objetivos distintos (equivalente: la
  selección ambiental elimina el resto; evita guardar 5·D vectores de D pesos). `disC` y
  `disM` salen de `AlgoConfig` (el original fija 20, igual al valor por defecto); `proM` no
  se usa (el original muta con probabilidad 1 las variables del grupo elegido); la
  mutación se omite si una variable tiene rango 0 (el original daría NaN).

Rarezas del original que **sí** se conservan (no "arreglarlas" sin decidirlo):
DKCA indexa `Fitness` con posiciones de la población reducida; TS-SparseEA usa en
la primera iteración de la etapa 1 índices de la población deduplicada; S-ECSO
resamplea fuera de rango con `rand*(upper-lower)` sin sumar `lower`; SparseEA2 forma los
grupos del operador real con el hijo antes de acotarlo y usa un solo `mu` por solución.
Con los presupuestos actuales la etapa 1 de TS-SparseEA no llega a iterar.

El torneo de los ports (`TournamentSelection.hpp`) coincide con el de esta copia de PlatEMO:
los empates comparten rango y gana el primer candidato sorteado.

## Validación de los ports (datos en `tools/validacion/`)

- **SMOP1–8, D=100 (15 semillas):** PMMOEA, SECSO, SLMEA, TSSPARSEEA y DKCA sin
  diferencias significativas con el original (0 de 8). No demuestra equivalencia.
- **SMOP1–8, D=500 (5 semillas):** muestra demasiado pequeña para la prueba;
  medianas parecidas, salvo PMMOEA, cerca de un 20 % peor en SMOP1, 2 y 7.
- **SparseNN (ANN):** HV medio a ≤ 0.011 del original en las 5 nuevas × 4 datasets,
  salvo PMMOEA en ds4 (0.840 frente a 0.824).
- La referencia es Octave, no MATLAB. El arnés de Octave (copias adaptadas de PlatEMO) **no
  está en el repo**; solo quedaron los CSV.
- **SparseEA2:** sin comparar con el original. Solo verificación de cordura (SMOP1–8, D=100,
  15 semillas): IGD mediano 0,006–0,014 en SMOP1–7 y 0,147 en SMOP8, dentro del rango de los
  demás ports; fracción de ceros 0,891 (la de los demás, 0,89); corre en `SparseSNN` con
  Poisson, TTFS y multiclase. Pendiente: comparación estadística contra el original.

## Estructura

- `include/algorithms/<nombre>/` — un directorio por algoritmo.
- `include/utils/` — piezas comunes de los nuevos: `GAhalf.hpp`,
  `MaskOperators.hpp`, `SparseEnvSelection.hpp`, `Truncation.hpp`,
  `MatrixUtils.hpp`. MOEA-CKF y S-NSGA-II mantienen sus propias copias.
- `include/problems/` — `SparseSNN`, `SparseNN`. La adaptación a SNN vive aquí:
  los algoritmos solo llaman a `prob.Evaluation(Dec ∘ Mask)` por lotes.
- `tools/smop_bench.cpp` — SMOP1–8 + IGD para verificar fidelidad.
- `tools/convert_datasets.py` — genera `Dataset_NN_7..13.csv` (partición estratificada).
- `tools/organizar_resultados.py` — ordena resultados de `run_experiments.sh` en
  `results_tesis/` (`--agregar`, `--destino`, `--min-corridas`); recupera tandas
  interrumpidas desde `tmp_runs/`.
- `tools/verificar_hebras.sh` — comprueba que HV y frente no dependen del número de hebras.
- `tools/reevaluar_frente.cpp` — corre un algoritmo y re-evalúa su frente final con otras
  semillas y en prueba (sirve para medir el efecto de los empates).
- `tools/reevaluar_guardado.cpp` — lo mismo pero leyendo `*_front.csv` ya guardados (sin correr el
  algoritmo): HV guardado / re-evaluado en entrenamiento / en prueba, y de la mejor red su error de prueba
  y la fracción de muestras sin spikes, empatadas y con ganador único. Necesita `--wscale`, `--encoder` y,
  con Poisson, `--max-rate` y `--refractory-period` del trial de cada combinación (no están en el meta.json).
- `compare_multi.py`, `plot_hv.py`, `extract_best_params.py` (genera `params_table.sh` desde
  los `.db`; ya usa la numeración vigente de arquitecturas 1 = Poisson, 2 = TTFS).

## Datos y resultados (no versionados; `results*/`, `bo_results/` y `comparison*/`)

- `bo_results/tesis_agosto/` — las 8 búsquedas de la tesis (copias; originales en
  `bo_results/2026081*`); `bo_results/cluster/` — las 26 de diciembre (7 algoritmos);
  `params_table_tesis.sh` — sus hiperparámetros ganadores.
- **Todo está en `results_tesis/`** (ver su `LEEME.md` y `indice.csv`, con HV mediano, tiempos y tanda de origen de cada
  combinación): `principal/ds<N>_<algo>/` = las 47 combinaciones que se analizan (8 algoritmos × ds1–4, 7, 8; DKCA sin ds4;
  31 corridas, semillas 50–80, 40 ocultas, de diciembre; maxFE 20000/20000/40000/40000/10000/30000); `extras/` = lo de agosto
  de S-NSGA-II y MOEA-CKF ds1–4 (normal y bootstrap, **sin frentes**) y S-ECSO ds8 con 10000 FE (no comparable);
  `origen/` = las tandas crudas de `run_experiments.sh` (respaldo: `results_faltantes/`, `results_nuevos/`,
  `results_originales/`; no borrar sin otra copia). Nueva tanda: `tools/organizar_resultados.py --agregar <carpeta>`
  (va a `principal/`; copia solo los archivos de cada combinación). El usuario solo usa las corridas de diciembre.
  Análisis: `python compare_multi.py --results-dir results_tesis/principal ...` (ya es el valor por defecto).
  Un error mío en un script de limpieza (ya eliminado) borró los frentes el 16-dic; se recuperaron desde el clúster.
  Las corridas de agosto, de otra máquina, no se trajeron.
- Los tiempos solo son comparables si se lanzaron con la misma configuración (`JOBS=90`,
  `OMP_THREADS=5`) y sin otra carga; los de agosto son de otro equipo.

## Notas operativas

- **Los cálculos pesados van al clúster** (sin SLURM; `tmux` y `run_*.sh`). En el portátil
  solo compilar y pruebas mínimas; avisar antes de ocupar todos los núcleos.
- `run_experiments.sh`: `RESUME_DIR=<carpeta>` continúa una tanda interrumpida (mismos
  valores que el lanzamiento original). Una versión anterior abortaba en silencio al fusionar
  con ~1000 archivos (SIGPIPE con `set -o pipefail`); ya corregido y verificado en el clúster.
- `run_bayesian_search.sh`: `OUTDIR` fijo reanuda (`TRIALS` es el total por estudio),
  `TRIAL_JOBS`, `NHIDDENS_LIST`; `TIMEOUT=0` (sin límite) por defecto.
- `run_experiments.sh` con `COMBOS_FILE=<archivo>` (líneas `ALGORITMO DATASET`) lanza esa lista exacta
  en **una sola cola** (carga constante: los tiempos de reloj son comparables entre combinaciones y no
  quedan colas ociosas); `lanzar_faltantes.sh finales` lo usa. `results.csv` trae desde entonces las
  columnas `omp_threads` y `jobs` (las corridas anteriores no las tienen: no mezclar ambas en una
  misma carpeta al reanudar). Los tiempos solo se comparan entre corridas con las mismas `jobs` y
  `omp_threads` lanzadas en la misma cola; para los tiempos del paper conviene un experimento
  dedicado (configuración fija, carga constante).
- El resultado no depende de las hebras (comprobado con S-NSGA-II en ds1 con 1, 2, 4 y 8). En
  MOEA-CKF (Eigen con OpenMP), en el clúster (ds1, 40 ocultas, 4000 FE, 1/4/16 hebras): HV y
  objetivos idénticos (HV 0,680868); solo 1 de 5 soluciones del frente tiene pesos distintos, por
  ~1e-10 (redondeo de Eigen según las hebras). Es decir, MOEA-CKF no es reproducible bit a bit entre
  configuraciones de hebras, pero sí en los objetivos con 4000 FE; con presupuestos largos la
  diferencia podría amplificarse (no medido). `omp_threads` queda en
  `results.csv`. El verificador ya distingue ambos casos: `./tools/verificar_hebras.sh` (por
  defecto MOEACKF, ds1, 40 ocultas, 4000 evaluaciones, 1/4/16 hebras; compara HV y frente byte a
  byte). La prueba en Iris solo valida la mecánica: sus matrices son demasiado chicas para que
  Eigen use varias hebras.
- `extract_best_params.py` acepta varias carpetas (la última prevalece: `lanzar_faltantes.sh tablas`
  pone `cluster_ds8` al final por S-ECSO ds8) y `organizar_resultados.py --agregar` acepta
  `--datasets` (p. ej. separar ds8 con `--destino`).
- Las semillas de las corridas finales son 50–80 (`SEED=50` por defecto): para emparejar con
  los datos existentes no cambiarlas.
- Nada de lo anterior está commiteado (ver pendientes).
