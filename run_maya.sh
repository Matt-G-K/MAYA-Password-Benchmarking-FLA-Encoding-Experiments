#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

RUN_ID="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="$SCRIPT_DIR/batch_logs/$RUN_ID"
OUT_DIR="$SCRIPT_DIR/maya_outputs_$RUN_ID"
mkdir -p "$LOG_DIR" "$OUT_DIR"

echo "=== [1/5] Hardware & Disk Check (B200 + AMD Zen 5 + 200GB quota) ==="
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi | tee "$LOG_DIR/nvidia_smi.txt"
else
    echo "ERROR: nvidia-smi not found. Confirm you selected a gpu-nvidia-b200 instance on UCloud." >&2
    exit 1
fi

df -h "$SCRIPT_DIR" | tee "$LOG_DIR/disk_usage_start.txt"
lscpu 2>/dev/null | head -n 25 | tee "$LOG_DIR/cpu_info.txt" || true

echo "=== [2/5] Setting up Python 3.13.17 & Blackwell-compatible PyTorch ==="
if ! command -v uv >/dev/null 2>&1; then
    if command -v curl >/dev/null 2>&1; then
        curl -LsSf https://astral.sh/uv/install.sh | sh
        export PATH="$HOME/.local/bin:$PATH"
    fi
fi

if command -v uv >/dev/null 2>&1; then
    uv python install 3.13.17
    uv venv --python 3.13.17 .venv-py313
    # shellcheck disable=SC1091
    source .venv-py313/bin/activate
    uv pip install --python python -r requirements_versioned.txt
    uv pip install --python python --upgrade --index-url https://download.pytorch.org/whl/cu128 \
        "torch>=2.7.0,<2.8.0" "torchvision>=0.22.0,<0.23.0" "torchaudio>=2.7.0,<2.8.0"
    uv cache clean || true
else
    echo "uv not available; falling back to python3 / pip"
    python3 -m pip install --upgrade pip
    python3 -m pip install -r requirements_versioned.txt
    python3 -m pip install --upgrade --index-url https://download.pytorch.org/whl/cu128 \
        "torch>=2.7.0,<2.8.0" "torchvision>=0.22.0,<0.23.0" "torchaudio>=2.7.0,<2.8.0"
    python3 -m pip cache purge || true
fi

PYTHON_BIN="$(command -v python)"
echo "Using Python: $($PYTHON_BIN --version) at $PYTHON_BIN"

"$PYTHON_BIN" - <<'EOF'
import os, yaml, torch

print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
assert torch.cuda.is_available(), "CUDA is not available! Aborting."
for i in range(torch.cuda.device_count()):
    cap = torch.cuda.get_device_capability(i)
    print(f"  GPU {i}: {torch.cuda.get_device_name(i)} (sm_{cap[0]}{cap[1]})")

settings_path = "config/model/model_settings.yaml"
assert os.path.exists(settings_path), f"Missing {settings_path}"
with open(settings_path, "r", encoding="utf-8") as f:
    settings = yaml.safe_load(f) or {}

target_models = ["fla", "flabp", "flatf", "flaus"]
for m in target_models:
    assert m in settings, f"Model '{m}' not registered in {settings_path}"
    cfg_path = settings[m].get("path_to_config")
    assert cfg_path and os.path.exists(cfg_path), f"Missing config file for '{m}': {cfg_path}"
    print(f"  Verified model '{m}' -> {cfg_path}")
EOF

export PYTHONPATH="."
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

echo "=== [3/5] Running RQ1 command ==="
"$PYTHON_BIN" main.py \
  --test_config config/test/rq1.yaml \
  --models fla flabp flatf flaus \
  --n_samples 1000000 2500000 5000000 7500000 \
  --max_length 8 \
  --display_logs 1 \
  --overwrite 1 \
  2>&1 | tee "$LOG_DIR/rq1.log"

df -h "$SCRIPT_DIR" | tee "$LOG_DIR/disk_usage_after_rq1.txt"

echo "=== [4/5] Running RQ5.1 command (after RQ1 completes) ==="
"$PYTHON_BIN" main.py \
  --test_config config/test/rq5.1.yaml \
  --models fla flabp flatf flaus \
  --n_samples 1000000 \
  --max_length 8 \
  --display_logs 1 \
  --overwrite 0 \
  2>&1 | tee "$LOG_DIR/rq5_1.log"

df -h "$SCRIPT_DIR" | tee "$LOG_DIR/disk_usage_end.txt"

echo "=== [5/5] Collecting output artifacts into $OUT_DIR ==="
cp -r "$LOG_DIR" "$OUT_DIR/logs"

for dir in figures logs results outputs checkpoints; do
    if [ -d "$SCRIPT_DIR/$dir" ]; then
        mkdir -p "$OUT_DIR/project_$dir"
        cp -rn "$SCRIPT_DIR/$dir/." "$OUT_DIR/project_$dir/" 2>/dev/null || true
    fi
done

ARCHIVE_PATH="$SCRIPT_DIR/maya_outputs_${RUN_ID}.tar.gz"
tar --exclude="maya_outputs_${RUN_ID}.tar.gz" -czf "$ARCHIVE_PATH" -C "$SCRIPT_DIR" "maya_outputs_${RUN_ID}"
echo "Done. Output folder: $OUT_DIR | Archive: $ARCHIVE_PATH"