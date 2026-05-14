#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${ROOT_DIR}/src:${PYTHONPATH:-}"

python3 -c "import sys; print(sys.executable)"
python3 -c "import torch; print('torch', torch.__version__)"
python3 -c "from kim_da.real_world import east_asia_025_spec; print(east_asia_025_spec())"

