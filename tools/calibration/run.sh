#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
exec python3 "$root/stereo_calibrate.py" "$@"
