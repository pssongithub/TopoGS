#!/usr/bin/env bash
set -euo pipefail

ENV_NAME="${1:-TopoGS}"
PYTHON_VERSION="3.11"
TORCH_INDEX_URL="https://download.pytorch.org/whl/cu121"

if ! command -v conda >/dev/null 2>&1; then
    echo "Conda was not found. Install Miniconda or Anaconda first." >&2
    exit 1
fi

eval "$(conda shell.bash hook)"

if ! conda env list | awk '{print $1}' | grep -Fxq "$ENV_NAME"; then
    conda create -n "$ENV_NAME" "python=$PYTHON_VERSION" -y
fi

conda activate "$ENV_NAME"

python -m pip install --upgrade pip setuptools wheel
python -m pip install \
    torch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1 \
    --index-url "$TORCH_INDEX_URL"
python -m pip install -r requirements.txt --no-build-isolation

echo
echo "Installation complete."
echo "Activate the environment with: conda activate $ENV_NAME"
echo "Ubuntu users may also need: sudo apt-get install libopengl0"
