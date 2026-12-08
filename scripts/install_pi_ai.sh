#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python - <<'PY'
import platform,sys
if platform.machine()!='aarch64' or sys.version_info[:2]!=(3,11) or sys.prefix==sys.base_prefix:
    raise SystemExit('Dùng Raspberry Pi OS Bookworm 64-bit và venv Python 3.11.')
PY
python -m pip install -r requirements-pi.txt
python -m pip install 'setuptools==75.8.0' wheel ninja cython 'torch==2.1.0' 'torchvision==0.16.0' 'mmengine==0.10.7'
# mmcv binary extensions include CPU NMS. Avoid Windows/CUDA wheels.
MMCV_WITH_OPS=1 MAX_JOBS="${MAX_JOBS:-1}" python -m pip install --no-build-isolation --no-binary=mmcv 'mmcv==2.1.0'
python -m pip install --no-build-isolation 'chumpy==0.70' 'xtcocotools==1.14.3'
python -m pip install 'mmdet==3.3.0' 'mmpose==1.3.2'
python -c 'from mmcv.ops import nms; import torch, torchvision; print(torch.__version__, torchvision.__version__)'
python scripts/preflight.py --models
