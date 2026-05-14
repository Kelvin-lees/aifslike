#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

python3 -m pip install --user --upgrade pip
python3 -m pip install --user -r "${ROOT_DIR}/requirements-local.txt"
python3 -m pip install --user -e "${ROOT_DIR}"

echo
echo "Local install complete."
echo "If python cannot find kim_da in a new shell, run:"
echo "  export PYTHONPATH=\"${ROOT_DIR}/src:\${PYTHONPATH:-}\""

