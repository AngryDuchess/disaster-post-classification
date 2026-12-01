#!/bin/bash
# Creates a Python environment at ./.venv-llm for the 8B experiments without touching
# system CUDA/ROCm/GCC. Usage, from the repository root:
#   bash llm/setup_env.sh cuda                        # NVIDIA GPU: installs torch 2.14.1
#   bash llm/setup_env.sh clone /path/to/rocm/venv    # AMD GPU: copy an existing ROCm torch env
# 'clone' only READS the source environment. Its torch build (e.g. AMD's ROCm wheels) is
# reused unchanged; the packages in llm/requirements-llm.txt are then installed into the copy.
set -euo pipefail
KIND=${1:?usage: setup_env.sh clone SOURCE_VENV | cuda}
ENV="$PWD/.venv-llm"
PY="$ENV/bin/python"
[ -e "$ENV" ] && { echo "$ENV already exists; remove it first to rebuild."; exit 1; }

case "$KIND" in
  clone)
    SRC=${2:?give the path of an existing venv with a working ROCm torch}
    "$SRC/bin/python" -c "import torch; assert torch.cuda.is_available(); print('source torch', torch.__version__)"
    cp -a "$SRC" "$ENV"
    # Point the copy's metadata at itself (console-script shebangs still name the source,
    # so always call  $PY -m pip  rather than  pip).
    sed -i "s#$SRC#$ENV#g" "$ENV/pyvenv.cfg" "$ENV/bin/activate" ;;
  cuda)
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
    "${PYTHON:-python3}" -m venv "$ENV"
    "$PY" -m pip install torch==2.14.1 ;;
  *) echo "unknown kind: $KIND"; exit 1 ;;
esac

TORCH_BEFORE=$("$PY" -c "import torch; print(torch.__version__)")
"$PY" -m pip install -r llm/requirements-llm.txt
TORCH_AFTER=$("$PY" -c "import torch; print(torch.__version__)")
[ "$TORCH_BEFORE" = "$TORCH_AFTER" ] || echo "WARNING: pip replaced torch $TORCH_BEFORE with $TORCH_AFTER"
"$PY" - <<'EOF'
import sys, torch
print('python', sys.version.split()[0], '| torch', torch.__version__, '| cuda build',
      torch.version.cuda, '| hip build', getattr(torch.version, 'hip', None))
print('GPU visible:', torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')
EOF
echo "Environment ready: $PY"
