#!/usr/bin/env bash
# Creates .venv and installs everything. Run from the repo root:  bash setup_env.sh
set -euo pipefail

PY=${PYTHON:-python3}
"$PY" -c 'import sys; assert sys.version_info >= (3, 10), "Python >= 3.10 required"'

"$PY" -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m ipykernel install --user --name barista --display-name "Python (barista)" >/dev/null

python -c "import barista, numpy, torch; print('OK: barista importable, torch', torch.__version__, '| MPS:', torch.backends.mps.is_available())"
echo "Done. Activate with:  source .venv/bin/activate"
