#!/bin/bash
# Install vLLM and download Qwen3.8-27B (about 56 GB) on the HPC. Run once, on the login node:
#     bash qwen_setup.sh
# If it stops, run it again: finished downloads are kept.
set -euo pipefail
cd "$(dirname "$0")"
MODEL=Qwen/Qwen3.8-27B
REVISION=37561816e66b5b9153b1b64c10968c18c1e6f4a0
export HF_HOME="$PWD/hf" UV_CACHE_DIR="$PWD/uv_cache" UV_INSTALL_DIR="$PWD/bin" UV_NO_MODIFY_PATH=1
unset LD_LIBRARY_PATH PYTHONPATH

[ -x bin/uv ] || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -x venv/bin/python ] || bin/uv venv --python 3.12 venv
bin/uv pip install --python venv/bin/python "vllm>=0.17.0" "transformers>=5.8.0" "httpx==0.29.0"
venv/bin/python -c 'import importlib.metadata as m; print("Installed:", *(f"{p} {m.version(p)}" for p in ("vllm", "transformers", "torch", "httpx")))'
venv/bin/python - "$MODEL" "$REVISION" <<'PY'
import sys
from huggingface_hub import snapshot_download
print("Model saved in", snapshot_download(sys.argv[1], revision=sys.argv[2]))
PY
echo "SETUP DONE. Next: sbatch qwen_hpc.sh"
