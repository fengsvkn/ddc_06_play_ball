#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_dir"
python_bin="${KENDAMA_PYTHON:-$project_dir/.venv/bin/python}"
"$python_bin" run.py check
exec "$python_bin" run.py shadow "$@"
