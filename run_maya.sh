#!/usr/bin/env bash
set -euo pipefail

# Determine project root: check current/script directory first, then search /work
CANDIDATE_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK_DIR=""

if [ -f "$CANDIDATE_SCRIPT_DIR/main.py" ]; then
    WORK_DIR="$CANDIDATE_SCRIPT_DIR"
elif [ -f "$(pwd)/main.py" ]; then
    WORK_DIR="$(pwd)"
elif [ -d "/work" ]; then
    FOUND_MAIN="$(find /work -maxdepth 4 -name "main.py" -print -quit 2>/dev/null || true)"
    if [ -n "$FOUND_MAIN" ]; then
        WORK_DIR="$(dirname "$FOUND_MAIN")"
    fi
fi

if [ -z "$WORK_DIR" ]; then
    WORK_DIR="$CANDIDATE_SCRIPT_DIR"
fi

cd "$WORK_DIR"

RUN_ID="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="$WORK_DIR/batch_logs/$RUN_ID"
OUT_DIR="$WORK_DIR/maya_outputs_$RUN_ID"
mkdir -p "$LOG_DIR" "$OUT_DIR"

echo "=== [1/5] Hardware, Path & Disk Check (B200 + AMD Zen 5 + 200GB quota) ==="
echo "Initial PWD: $(pwd)"
echo "Script dir: $CANDIDATE_SCRIPT_DIR"
echo "Resolved project dir: $WORK_DIR"
ls -la "$WORK_DIR" | tee "$LOG_DIR/dir_listing.txt"

if [ -d "/work" ]; then
    echo "--- Searching /work for requirements*versioned* ---"
    find /work -maxdepth 4 -iname "*requirements*versioned*" 2>/dev/null | tee "$LOG_DIR/found_requirements.txt" || true
fi

if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi | tee "$LOG_DIR/nvidia_smi.txt"
else
    echo "ERROR: nvidia-smi not found. Confirm you selected a gpu-nvidia-b200 instance on UCloud." >&2
    exit 1
fi

df -h "$WORK_DIR" | tee "$LOG_DIR/disk_usage_start.txt"
lscpu 2>/dev/null | head -n 25 | tee "$LOG_DIR/cpu_info.txt" || true

# Locate requirements file (supports both hyphen and underscore naming, or anywhere under /work)
REQ_FILE=""
if [ -f "$WORK_DIR/requirements-versioned.txt" ]; then
    REQ_FILE="$WORK_DIR/requirements-versioned.txt"
elif [ -f "$WORK_DIR/requirements_versioned.txt" ]; then
    REQ_FILE="$WORK_DIR/requirements_versioned.txt"
elif [ -d "/work" ]; then
    REQ_FILE="$(find /work -maxdepth 4 \( -name "requirements-versioned.txt" -o -name "requirements_versioned.txt" \) -print -quit 2>/dev/null || true)"
fi

if [ -z "$REQ_FILE" ] || [ ! -f "$REQ_FILE" ]; then
    echo "ERROR: Could not find requirements-versioned.txt or requirements_versioned.txt in $WORK_DIR or /work." >&2
    exit 1
fi
echo "Using requirements file: $REQ_FILE"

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
    uv pip install --python python -r "$REQ_FILE"
    uv pip install --python python --upgrade --index-url https://download.pytorch.org/whl/cu128 \
        "torch>=2.7.0,<2.8.0" "torchvision>=0.22.0,<0.23.0" "torchaudio>=2.7.0,<2.8.0"
    uv cache clean || true
else
    echo "uv not available; falling back to python3 / pip"
    python3 -m pip install --upgrade pip
    python3 -m pip install -r "$REQ_FILE"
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

df -h "$WORK_DIR" | tee "$LOG_DIR/disk_usage_after_rq1.txt"

echo "=== [4/5] Running RQ5.1 command (after RQ1 completes) ==="
"$PYTHON_BIN" main.py \
  --test_config config/test/rq5.1.yaml \
  --models fla flabp flatf flaus \
  --n_samples 1000000 \
  --max_length 8 \
  --display_logs 1 \
  --overwrite 0 \
  2>&1 | tee "$LOG_DIR/rq5_1.log"

df -h "$WORK_DIR" | tee "$LOG_DIR/disk_usage_end.txt"

echo "=== [5/5] Collecting output artifacts into $OUT_DIR ==="
cp -r "$LOG_DIR" "$OUT_DIR/logs"

for dir in figures logs results outputs checkpoints; do
    if [ -d "$WORK_DIR/$dir" ]; then
        mkdir -p "$OUT_DIR/project_$dir"
        cp -rn "$WORK_DIR/$dir/." "$OUT_DIR/project_$dir/" 2>/dev/null || true
    fi
done

ARCHIVE_PATH="$WORK_DIR/maya_outputs_${RUN_ID}.tar.gz"
tar --exclude="maya_outputs_${RUN_ID}.tar.gz" -czf "$ARCHIVE_PATH" -C "$WORK_DIR" "maya_outputs_${RUN_ID}"
echo "Done. Output folder: $OUT_DIR | Archive: $ARCHIVE_PATH"