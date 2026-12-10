# Validación de los ports (diciembre 2026)

Referencia: los algoritmos originales de PlatEMO v4.17 ejecutados en GNU Octave
11.3 sobre copias adaptadas (no MATLAB). C++: `tools/smop_bench` y
`platemo_cpp --problem SparseNN`.

| Archivo | Columnas |
|---|---|
| `smop_octave.csv` | RES, algoritmo, SMOPk, D, semilla, IGD, fracción de ceros, FE tras la 1ª generación, FE final, segundos |
| `smop_cpp.csv` | RES, algoritmo, SMOPk, D, semilla, IGD, fracción de ceros, FE final, evaluaciones reales, segundos |
| `smop_octave_errores.csv` | caídas de SLMEA en el original (`numGroup` = 0) |
| `ann_octave.csv` | RES, algoritmo, dataset, semilla, HV **sin normalizar**, mejor exactitud, su complejidad, complejidad mínima, tamaño del frente, D, FE 1ª gen, FE final, segundos |
| `ann_cpp.csv` | algoritmo, dataset, semilla, HV, evaluaciones, segundos |

Configuración SMOP: M=2, N=100, maxFE=100·D; D=100 (15 semillas) y D=500 (5).
Configuración ANN: 40 ocultas, N=100, maxFE 20000 (ds1, ds2) y 40000 (ds3, ds4), 5 semillas.

Para comparar el HV de `ann_octave.csv` con el de C++ (normalización de PlatEMO):
`HV = (hv + 0.1·exactitud + 0.1·(1 − cmin) + 0.01) / 1.21`.
