#!/usr/bin/env bash
set -euo pipefail
base="$(cd "$(dirname "$0")" && pwd)"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}" OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
export PYTHONUNBUFFERED=1
# Prefer the project's local environment, then use Python from PATH.
python_bin=""
for py in "${NY_PYTHON:-}" "$base/.venv/bin/python3" "$(command -v python3 || true)"; do
    if [[ -x "$py" ]] && "$py" -c 'import numpy' >/dev/null 2>&1; then
        [[ -n "$python_bin" ]] || python_bin="$py"
        if "$py" -c 'import PIL.Image; PIL.Image.Resampling' >/dev/null 2>&1; then python_bin="$py"; break; fi
    fi
done
if [[ -z "$python_bin" ]]; then echo "Python 3 with NumPy is needed. See README.md in $base." >&2; exit 1; fi
exec "$python_bin" "$base/gpu.py" "$@"
