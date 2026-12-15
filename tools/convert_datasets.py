#!/usr/bin/env python3
"""Convierte los datasets de SECSO, SLMEA y SparseEA2 al formato de SparseSNN (ds7-ds13).

Lee los archivos originales de data/ y escribe data/Dataset_NN_<k>.csv: sin cabecera,
etiqueta numérica en la última columna.

SparseSNN toma el primer 80 % de las filas como entrenamiento, sin barajar. Varios de
estos archivos vienen ordenados por clase, así que las filas se reordenan (semilla fija)
para que ese 80 % sea una muestra estratificada. ds1-ds6 no se tocan.

Uso: python3 tools/convert_datasets.py
"""

import collections
import csv
import math
import random
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
# ds12 Hill Valley (sin ruido; entrenamiento y prueba de UCI unidos, 1212 muestras) y ds13 LSVT
# (hojas "Data" y "Binary response" del xlsx; 126 muestras, 310 variables) son de SparseEA2.
SOURCES = {7: "ecoli.data", 8: "movement_libras.data", 9: "colon.csv",
           10: "madelon.csv", 11: "BASEHOCK.csv",
           12: "Hill_Valley_without_noise_Training.data+Hill_Valley_without_noise_Testing.data",
           13: "LSVT_voice_rehabilitation.xlsx"}
SEED = 1


def read_xlsx(path):
    """Lee un xlsx sin dependencias: devuelve {hoja: filas} con celdas de texto o número como str."""
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    z = zipfile.ZipFile(path)
    names = [sh.get("name") for sh in ET.fromstring(z.read("xl/workbook.xml")).find("m:sheets", ns)]
    shared = []
    if "xl/sharedStrings.xml" in z.namelist():
        shared = ["".join(t.text or "" for t in si.iter("{%s}t" % ns["m"]))
                  for si in ET.fromstring(z.read("xl/sharedStrings.xml"))]
    sheets = {}
    for i, name in enumerate(names, start=1):
        rows = []
        for row in ET.fromstring(z.read(f"xl/worksheets/sheet{i}.xml")).find("m:sheetData", ns):
            vals = []
            for c in row:
                v = c.find("m:v", ns)
                vals.append("" if v is None else (shared[int(v.text)] if c.get("t") == "s" else v.text))
            rows.append(vals)
        sheets[name] = rows
    return sheets


def read_rows(name):
    if name.endswith(".xlsx"):  # LSVT: variables en la hoja "Data", clase (1/2) en "Binary response"
        sh = read_xlsx(DATA / name)
        data, resp = sh["Data"][1:], sh["Binary response"][1:]
        assert len(data) == len(resp) == 126, (len(data), len(resp))
        return [d + [r[0]] for d, r in zip(data, resp)]
    if "+" in name:  # varios archivos con cabecera, se concatenan (Hill Valley)
        rows = []
        for part in name.split("+"):
            with open(DATA / part, newline="") as f:
                rows += [r for r in csv.reader(f) if r][1:]
        return rows
    path = DATA / name
    if name == "ecoli.data":  # separado por espacios; 1ª columna = nombre, última = clase
        rows = [line.split()[1:] for line in path.read_text().splitlines() if line.strip()]
        ids = {c: i for i, c in enumerate(sorted({r[-1] for r in rows}))}
        return [r[:-1] + [str(ids[r[-1]])] for r in rows]
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f) if r]
    return rows[1:] if rows[0][-1] == "class" else rows


def stratify(rows):
    """Intercala las clases en proporción constante a lo largo del archivo."""
    rng = random.Random(SEED)
    by_class = collections.defaultdict(list)
    for r in rows:
        by_class[r[-1]].append(r)
    keyed = []
    for label in sorted(by_class):
        group = by_class[label]
        rng.shuffle(group)
        keyed += [((i + rng.random()) / len(group), r) for i, r in enumerate(group)]
    return [r for _, r in sorted(keyed, key=lambda t: t[0])]


def main():
    for k, name in SOURCES.items():
        rows = stratify(read_rows(name))
        n_train = math.ceil(len(rows) * 0.8)
        with open(DATA / f"Dataset_NN_{k}.csv", "w", newline="") as f:
            csv.writer(f, lineterminator="\n").writerows(rows)
        train = {r[-1] for r in rows[:n_train]}
        test = {r[-1] for r in rows[n_train:]}
        print(f"ds{k:<3d}{name:22s} muestras={len(rows):5d} entradas={len(rows[0]) - 1:5d} "
              f"clases={len(train | test):3d} train={n_train} test={len(rows) - n_train} "
              f"clases_sin_train={len(test - train)} clases_sin_test={len(train - test)}")


if __name__ == "__main__":
    main()
