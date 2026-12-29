# Lo cargan (source) run_experiments.sh y run_bayesian_search.sh cuando PROBLEM=SparseLIF.
# Elige el intérprete con torch y snntorch (LIF_PYTHON; si no, el .venv de al lado o del repo, o python3),
# comprueba que los importa y fija 1 hebra por proceso.
_raiz="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -z "${LIF_PYTHON:-}" ]]; then
    LIF_PYTHON=python3
    for _p in "$_raiz/.venv/bin/python" "$_raiz/../.venv/bin/python"; do
        if [[ -x "$_p" ]] && "$_p" -W ignore -c 'import torch, snntorch' 2>/dev/null; then LIF_PYTHON=$_p; break; fi
    done
fi
"$LIF_PYTHON" -W ignore -c 'import torch, snntorch' 2>/dev/null || {
    echo "ERROR: $LIF_PYTHON no importa torch y snntorch; indica otro intérprete con LIF_PYTHON." >&2; exit 1; }
export LIF_PYTHON
export LIF_THREADS=${LIF_THREADS:-1} MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export LIF_MAX_ELEMS=${LIF_MAX_ELEMS:-5e6}
