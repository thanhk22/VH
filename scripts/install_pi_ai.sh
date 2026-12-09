#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python - <<'PY'
import platform,sys
if platform.machine()!='aarch64' or sys.version_info[:2]!=(3,11) or sys.prefix==sys.base_prefix:
    raise SystemExit('Dùng Raspberry Pi OS Bookworm 64-bit và venv Python 3.11.')
PY
python -m pip install -r requirements-pi.txt
python scripts/preflight.py --models
