# Línea base ANN con el PlatEMO original, solo en MATLAB

Ocho algoritmos del PlatEMO original (S-NSGA-II, MOEA-CKF, TS-SparseEA, PM-MOEA, DKCA, S-ECSO,
SparseEA2, SLMEA) sobre `Sparse_NN` (ANN esparcida), en ds1–4, 7 y 8 (47 combinaciones: DKCA sin ds4).
Por combinación: **búsqueda de hiperparámetros** (60 trials) y **31 corridas** con la mejor configuración.
No hace falta Python ni toolboxes: solo MATLAB R2019a o superior y bash.

## Preparar (una vez)

```bash
tar xzf ann_matlab.tar.gz && cd ann_matlab         # trae PlatEMO/, matlab/ y data/
module load matlab                                  # o lo que use el equipo; debe existir `matlab` en el PATH
export PLATEMO_DIR=$PWD/PlatEMO                     # opcional: ya lo encuentra en ./PlatEMO
matlab -batch "addpath('matlab'); ann_selfcheck"    # PRIMERO: debe terminar con "TODO OK"
```

`ann_selfcheck` compara `Sparse_NN_CSV` con el `Sparse_NN` original, corre los 8 algoritmos con presupuesto
mínimo en ds1 y ds7, prueba los parámetros nativos y el orquestador (incluida la reanudación). **Nada de este
código se ha ejecutado nunca con MATLAB real** (el PlatEMO original no carga en Octave): si el selfcheck falla,
el error dirá en qué línea.

## Lanzar

```bash
tmux new -s ann
JOBS=10 ./matlab/lanzar.sh                          # todo: búsqueda + 31 corridas, 10 procesos MATLAB a la vez
```

Cada proceso es un MATLAB de un hilo (`-singleCompThread`) que ocupa **una licencia/sesión**: `JOBS` no debe
superar licencias ni núcleos. Cola con ds4 y ds8 primero. Se reanuda repitiendo el mismo comando (la
búsqueda continúa por trials; las finales saltan las corridas hechas). Variables útiles:

| Variable | Efecto |
|---|---|
| `STAGE=search` / `final` / `all` | solo búsquedas / solo las 31 corridas (exige búsquedas terminadas) / ambas |
| `JOBS`, `JOBS_HEAVY` | procesos de la cola normal (5) y de la cola de combos pesados en memoria (2) |
| `ALGOS_LIST="SLMEA DKCA"`, `DATASETS_LIST="1 2"` | acotar |
| `TRIALS=60`, `RUNS=31`, `SEED=50` | trials por estudio, corridas, primera semilla (50–80) |
| `TUNE_N=0` | no buscar N (queda 100); MOEACKF, PMMOEA, SPARSEEA2 y SLMEA no tendrán búsqueda |
| `GPU=1` | SLMEA con `useGPU=1` (única rama GPU del original; puede ser **más lenta**, ver `ann_selfcheck(1)`) |
| `WORKERS=3` | evalúa las 3 redes ocultas de un trial con `parfor` (Parallel Computing Toolbox) |
| `MAXFE_OVERRIDE=500` | reemplaza los maxFE (pruebas cortas) |
| `ANN_OUT_DIR=/ruta` | dónde escribir (por defecto, la carpeta que contiene `matlab/`) |
| `MATLAB_CMD`, `MATLAB_FLAGS` | otra orden de MATLAB (`-singleCompThread -nodisplay` por defecto) |
| `DRY_RUN=1` | solo imprime las órdenes |

Prueba corta antes de lo grande: `MAXFE_OVERRIDE=300 TRIALS=3 RUNS=2 ALGOS_LIST=DKCA DATASETS_LIST=1 ANN_OUT_DIR=$PWD/prueba ./matlab/lanzar.sh`.
Sin el script: `matlab -batch "addpath('matlab'); ann_run('SLMEA',4)"` (opciones `'stage'`, `'trials'`, `'runs'`, …; `help ann_run`).

## Memoria (servidor de 16 GB, 12 hebras)

La RAM limita antes que los núcleos. Un MATLAB vacío ocupa ~1 GB, y los algoritmos con sondas (SparseEA2, DKCA y
probablemente TS-SparseEA y MOEA-CKF) guardan en el original varias matrices D×D: con ds4 (D=5040 con 80 ocultas)
y ds8 pueden ser varios GB por proceso (estimación leyendo el código, **medir**). `lanzar.sh` pone esos combos
(`HEAVY_ALGOS` × `HEAVY_DS`) en una cola aparte con `JOBS_HEAVY=2`, en paralelo con la cola normal (`JOBS=5`):
7 procesos en total por defecto. Vigile `free -h` las primeras horas; si el sistema mata un proceso (OOM), el
lanzador lo marca `FALLO` sin mensaje (`dmesg | grep -i kill`) y basta repetir el comando para reanudar.
Medir el pico de un caso pesado: `/usr/bin/time -v matlab -singleCompThread -batch "addpath('matlab'); ann_one('SPARSEEA2',4,80,100,25500,1,struct(),0)" 2>&1 | grep -E "Maximum resident|Elapsed"`.

## Qué se busca y cómo

- **Hiperparámetros: solo los nativos del original + N** (PlatEMO fija `disC/disM/proM` dentro de los
  operadores). N (30–200, log) en todos; además S-NSGA-II `sLower`, `sGap`; S-ECSO `LMax`, `LMinFrac`;
  TS-SparseEA `r_eva`, `nGroup`; DKCA `t`, `k`. Rangos: elección nuestra (el original no los da). Espacio en
  `ann_space.m`. **No es el espacio de la SNN en C++.**
- Cada trial: HV medio de redes de 20/40/80 ocultas (ds8: 20/40), semilla = número de trial; presupuesto
  de la búsqueda 9900/11500/13900/28300/10000/30000 (ds1/2/3/4/7/8). Finales: 40 ocultas, maxFE
  20000/20000/40000/40000/10000/30000 (`ann_config.m`).
- **Optimizador: TPE propio** (`ann_tpe.m`), sin toolboxes: 10 trials aleatorios y luego estimadores de Parzen
  como el TPE de Optuna de la tesis, **pero no es Optuna** (pesos uniformes, otra fuente de aleatorios;
  semilla de la propuesta 42 + nº de trial). Declararlo en la metodología. (`matlab_ann.py` usa Optuna de
  verdad, orquestando MATLAB desde Python; es la alternativa si el equipo tiene Python y `optuna`.)
- **Restricciones de N del original:** S-ECSO se cae con N múltiplo de 3 (`ECSO.m`) y PM-MOEA exige N par (`Operator.m`).
  Sin tocar PlatEMO, el orquestador usa N+1 en esos casos (`ann_decode.m`); declararlo en la metodología.
- HV = métrica `HV` de PlatEMO con `Problem.optimum` (punto de referencia 1), igual que `HV.hpp`.
- ds7 y ds8 no existen en el `Sparse_NN` original (solo trae ds1–4): `Sparse_NN_CSV.m` es una copia con los CSV de `data/`
  (mismo reparto 80/20 que el C++; ver su cabecera para las dos diferencias). ds1–4 usan el original sin tocar.
- No se modifica ningún archivo de PlatEMO.

## Salidas (bajo `ANN_OUT_DIR`)

- `bo_results/cluster_matlab/matlab_bo_<ALGO>_ds<N>.csv`: una fila por trial (parámetros, HV por red, media, tiempo); `.json` con su configuración.
- `results_matlab/ds<N>_<algo>_matlab/`: `ds<N>_<algo>_matlab.csv` (`accuracy,complexity,hv` + seed, tiempo, evals, popsize, maxfe, nhidden;
  el formato de `MATLAB_RESULTS` de `compare_platform.py`), `params.json`, y por corrida `*_run<k>.json` y `*_run<k>_front.csv`.
- `logs_matlab/<ALGO>_ds<N>.log`.
- De vuelta en el portátil: copiar `results_matlab/` y `bo_results/cluster_matlab/` a `platemo-cpp/`.

## Avisos

- Los resultados no son bit a bit comparables con el C++ (otro RNG) ni entre versiones de MATLAB.
- `Sparse_NN` original recorre las muestras de una en una; el tiempo por evaluación es el del original, no el del port.
- Los tiempos solo se comparan entre corridas con la misma carga (mismo `JOBS`).
- MOEA-CKF y PM-MOEA son los más lentos por sus SVD/minería de patrones; ds4 y ds8 son las colas largas.
