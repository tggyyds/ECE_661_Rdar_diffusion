#!/bin/bash
# One-time per session: Python env + TPU env vars for the course ct6e-standard-1t VM (bare Ubuntu 22.04).
# Verified in J0 (J0_TPU_FEASIBILITY_REPORT.md §2). Idempotent.
set -euo pipefail
if [ ! -x ~/venv/bin/python ]; then
  python3 -m venv ~/venv || (sudo apt-get -qq update && sudo apt-get -qq install -y python3-venv && python3 -m venv ~/venv)
fi
~/venv/bin/pip -q install --upgrade pip
~/venv/bin/python -c "import torch_xla" 2>/dev/null || ~/venv/bin/pip -q install "torch_xla[tpu]==2.9.0" -f https://storage.googleapis.com/libtpu-releases/index.html
~/venv/bin/python -c "import torch; assert torch.__version__.startswith('2.9.0')" 2>/dev/null || \
  ~/venv/bin/pip -q install "torch==2.9.0" --index-url https://download.pytorch.org/whl/cpu
~/venv/bin/pip -q install numpy scipy
cat > ~/tpu_env.sh <<'EOF'
export PJRT_DEVICE=TPU
export TPU_SKIP_MDS_QUERY=1
export TPU_ACCELERATOR_TYPE=v6e-1
export TPU_PROCESS_BOUNDS=1,1,1
export TPU_CHIPS_PER_PROCESS_BOUNDS=1,1,1
export TPU_WORKER_ID=0
export CLOUD_TPU_TASK_ID=0
export TPU_WORKER_HOSTNAMES=localhost
EOF
source ~/tpu_env.sh
~/venv/bin/python -c "import torch, torch_xla, torch_xla.core.xla_model as xm; d=xm.xla_device(); print('OK', torch.__version__, torch_xla.__version__, xm.xla_device_hw(d))" 2>&1 | grep -E "^OK"
# SD2-Radar-Large (J3) needs diffusers; same versions as the local CPU-parity environment. Non-fatal for training jobs.
~/venv/bin/python -c "import diffusers" 2>/dev/null || ~/venv/bin/pip -q install "diffusers==0.32.2" "huggingface_hub==0.36.0" "safetensors==0.8.0" \
  || ~/venv/bin/pip -q install "diffusers==0.32.2" || echo "DIFFUSERS_INSTALL_FAILED"
~/venv/bin/python -c "import diffusers; print('DIFFUSERS', diffusers.__version__)" 2>&1 | tail -1
~/venv/bin/pip freeze > ~/pip_freeze.txt
