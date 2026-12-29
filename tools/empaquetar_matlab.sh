#!/usr/bin/env bash
# Empaqueta la linea base ANN en MATLAB para llevarla a otro equipo (p. ej. Rocky Linux con MATLAB):
# los .m de matlab/, la copia de PlatEMO usada aqui (misma version = mismos originales), los CSV de ds1 (solo para el selfcheck), ds7 y ds8
# y el LEEME. Uso: tools/empaquetar_matlab.sh [salida.tar.gz]
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${1:-$ROOT/ann_matlab.tar.gz}"
PLATEMO="${PLATEMO_DIR:-$ROOT/../PlatEMO/PlatEMO}"
[ -f "$PLATEMO/platemo.m" ] || { echo "No encuentro PlatEMO en $PLATEMO (defina PLATEMO_DIR)"; exit 1; }
STAGE="$(mktemp -d)"; trap 'rm -rf "$STAGE"' EXIT
D="$STAGE/ann_matlab"; mkdir -p "$D/matlab" "$D/data"
cp "$ROOT"/matlab/*.m "$ROOT"/matlab/lanzar.sh "$ROOT"/matlab/estado.sh "$D/matlab/"
cp "$ROOT"/matlab/LEEME.md "$D/LEEME.md"
cp "$ROOT"/data/Dataset_NN_1.csv "$ROOT"/data/Dataset_NN_7.csv "$ROOT"/data/Dataset_NN_8.csv "$D/data/"
cp -r "$PLATEMO" "$D/PlatEMO"
chmod +x "$D/matlab/lanzar.sh" "$D/matlab/estado.sh"
tar -C "$STAGE" -czf "$OUT" ann_matlab
echo "$OUT ($(du -h "$OUT" | cut -f1)); sha256: $(sha256sum "$OUT" | cut -d' ' -f1)"
