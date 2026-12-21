#!/usr/bin/env bash
set -eo pipefail

# ==============================================================================
# One-Click Zero-to-Finish Runner for `NVIDIA A800 80GB`
# Strictly Scoped to `Qwen3.5-27B` & `gemma-4-31B-it` (`CDMCR_Full` ONLY)
#
#   1. Auto-discovers the machine's CUDA PyTorch Python environment (even if
#      `nohup` ran without `conda activate`) and installs any missing packages
#      (`transformers>=5.27.0`, `modelscope`, `flash-linear-attention`, etc.,
#      compatible with conda, venv, Ubuntu 24.04 PEP-668, and non-root users).
#   2. Auto-detects the largest writable data disk (`/root/autodl-tmp`, `/hy-tmp`,
#      `/workspace`, `/data`, etc.) if `$REPO_DIR` is on a small `<80 GB` system
#      disk, preventing system-disk overflow when downloading 27B/31B weights.
#   3. Live-downloads ONLY `Qwen3.5-27B` and `gemma-4-31B-it` (`ModelScope` ->
#      `hf-mirror.com` -> `huggingface.co`, zero token needed), auto-cleans
#      finished weights when disk < 140 GB, scales across 1 / 2 / 4 GPUs, and
#      packs `cdmcr_a800_27b_31b_results.tar.gz` at completion.
# ==============================================================================

REPO_DIR="$(cd -P -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
cd "$REPO_DIR"

# 1. Auto-discover best Python interpreter (prefer one that already has CUDA PyTorch!)
PY_BIN="${PY_BIN:-}"
if [ -z "$PY_BIN" ]; then
  CAND_PYS=()
  command -v python3 >/dev/null 2>&1 && CAND_PYS+=("$(command -v python3)")
  command -v python  >/dev/null 2>&1 && CAND_PYS+=("$(command -v python)")
  for P in \
    /root/miniconda3/bin/python /opt/conda/bin/python "$HOME/miniconda3/bin/python" "$HOME/anaconda3/bin/python" \
    /root/miniconda3/envs/*/bin/python /opt/conda/envs/*/bin/python "$HOME"/miniconda3/envs/*/bin/python /usr/bin/python3; do
    [ -x "$P" ] && CAND_PYS+=("$P")
  done
  for P in "${CAND_PYS[@]}"; do
    if "$P" -c "import torch; assert torch.cuda.is_available()" >/dev/null 2>&1; then
      PY_BIN="$P"
      break
    fi
  done
  if [ -z "$PY_BIN" ] && [ "${#CAND_PYS[@]}" -gt 0 ]; then
    PY_BIN="${CAND_PYS[0]}"
  fi
fi

if [ -z "$PY_BIN" ] || [ ! -x "$(command -v "$PY_BIN" 2>/dev/null || echo "$PY_BIN")" ]; then
  echo "[FATAL] No Python 3 interpreter found on this machine!" >&2
  exit 2
fi
echo "[Init] Using Python interpreter: $PY_BIN"

# 2. Auto-select largest writable disk for `models/` & `hf_cache/` if `$REPO_DIR` has < 85 GB free
free_gb_of() {
  df -BG "$1" 2>/dev/null | awk 'NR==2 {gsub("G","",$4); print int($4)}'
}

if [ -z "${WORK_ROOT:-}" ]; then
  REPO_FREE=$(free_gb_of "$REPO_DIR")
  if [ "${REPO_FREE:-0}" -ge 85 ]; then
    WORK_ROOT="$REPO_DIR"
  else
    BEST_DIR="$REPO_DIR"
    BEST_FREE="${REPO_FREE:-0}"
    for D in /root/autodl-tmp /autodl-tmp /hy-tmp /featurize/data /workspace /data /mnt /tmp; do
      if [ -d "$D" ] && [ -w "$D" ]; then
        DF_G=$(free_gb_of "$D")
        if [ "${DF_G:-0}" -gt "$BEST_FREE" ]; then
          BEST_FREE="$DF_G"
          BEST_DIR="$D"
        fi
      fi
    done
    WORK_ROOT="$BEST_DIR/cdmcr_a800_cache"
    mkdir -p "$WORK_ROOT"
    echo "[Disk] Repo disk has ${REPO_FREE}GB free (<85GB); routing model downloads/cache to $WORK_ROOT (${BEST_FREE}GB free)."
  fi
fi

MODELS_DIR="${MODELS_DIR:-$WORK_ROOT/models}"
HF_CACHE_DIR="${HF_CACHE_DIR:-$WORK_ROOT/hf_cache}"
TMP_WORK="${TMP_WORK:-$WORK_ROOT/tmp}"

export TMPDIR="$TMP_WORK" TMP="$TMP_WORK" TEMP="$TMP_WORK"
export HF_HOME="$HF_CACHE_DIR"
export HF_HUB_CACHE="$HF_CACHE_DIR/hub"
export HUGGINGFACE_HUB_CACHE="$HF_CACHE_DIR/hub"
export MODELSCOPE_CACHE="$HF_CACHE_DIR/modelscope"
export TOKENIZERS_PARALLELISM="false"
export PYTHONUNBUFFERED="1"
export PYTHONUTF8="1"
export HF_DEACTIVATE_ASYNC_LOAD="1"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

mkdir -p "$MODELS_DIR" "$HF_HUB_CACHE" "$MODELSCOPE_CACHE" "$TMP_WORK" "$REPO_DIR/logs" "$REPO_DIR/.claims" "$REPO_DIR/.dl_locks"

echo "=== [1/4] Checking Python Environment & Auto-Installing Dependencies ==="
"$PY_BIN" - <<'PY_BOOT'
import importlib.util
import subprocess
import sys

def pip_install(pkgs, fatal=True):
    mirrors = [
        ["-i", "https://pypi.tuna.tsinghua.edu.cn/simple", "--trusted-host", "pypi.tuna.tsinghua.edu.cn"],
        [],
    ]
    extra_flags_list = [
        [],
        ["--break-system-packages"],
        ["--user", "--break-system-packages"],
        ["--user"],
    ]
    last_err = None
    for m in mirrors:
        for ef in extra_flags_list:
            try:
                subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-U"] + ef + m + pkgs)
                return True
            except Exception as e:
                last_err = e
    if fatal:
        raise RuntimeError(f"pip install failed for {pkgs}: {last_err}")
    print(f"[WARN] Optional package install skipped ({pkgs}): {last_err}", flush=True)
    return False

if importlib.util.find_spec("torch") is None:
    print("[Env] PyTorch not found in selected Python; installing PyTorch...", flush=True)
    pip_install(["torch"], fatal=True)

need_core = []
try:
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING
    if not (("qwen3_5" in CONFIG_MAPPING) and ("gemma4" in CONFIG_MAPPING)):
        need_core.append("transformers>=5.27.0")
except Exception:
    need_core.append("transformers>=5.27.0")

for mod_name, pkg_spec in [
    ("accelerate", "accelerate"),
    ("huggingface_hub", "huggingface-hub"),
    ("modelscope", "modelscope"),
    ("safetensors", "safetensors"),
    ("sentencepiece", "sentencepiece"),
    ("google.protobuf", "protobuf"),
    ("jinja2", "jinja2>=3.1.6"),
]:
    if importlib.util.find_spec(mod_name) is None:
        need_core.append(pkg_spec)

if need_core:
    print(f"[Env] Installing core dependencies: {need_core}", flush=True)
    pip_install(need_core, fatal=True)
else:
    print("[Env] Core transformers (Qwen3.5 + Gemma-4) & modelscope dependencies OK.", flush=True)

if importlib.util.find_spec("fla") is None:
    print("[Env] Installing flash-linear-attention (Triton fused kernels for Qwen3.5-27B)...", flush=True)
    pip_install(["flash-linear-attention"], fatal=False)
PY_BOOT

echo "=== [2/4] Verifying Bundled Datasets (4,750 Science + 9,344 CompCeleb/LogiQA) ==="
"$PY_BIN" - "$REPO_DIR" <<'PY_DATA'
import sys
repo_dir = sys.argv[1]
sys.path.insert(0, repo_dir)
import run_cdmcr_ablation as r
sci = r.load_suite_manifest("sci4750", None, repo_dir)
csrv = r.load_suite_manifest("comp9344_server", None, repo_dir)
print(f"[DATASETS-OK] sci4750={len(sci)} | comp9344_server={len(csrv)}", flush=True)
PY_DATA

nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv || true
NUM_GPUS=$("$PY_BIN" -c "import torch; n=torch.cuda.device_count(); assert n>=1, 'No CUDA GPU detected!'; print(n)")

ONLY_MODELS="${ONLY_MODELS:-}"
AUTO_CLEAN_MODELS="${AUTO_CLEAN_MODELS:-1}"
CLEAR_STALE_CLAIMS="${CLEAR_STALE_CLAIMS:-1}"

if [ "$CLEAR_STALE_CLAIMS" = "1" ]; then
  rm -rf "$REPO_DIR/.claims"/claim_* "$REPO_DIR/.load_sem_lock" "$REPO_DIR/.dl_locks"
fi
mkdir -p "$REPO_DIR/.claims" "$REPO_DIR/.dl_locks"

# Strictly 4 tasks: ONLY `Qwen3.5-27B` and `gemma-4-31B-it` (`CDMCR_Full` on `sci4750` + `comp9344_server`)
ALL_TASKS=(
  "cdmcr_sci4750_qwen35_27b|sci4750|Qwen3.5-27B|36|results_sci4750_qwen35_27b"
  "cdmcr_comp9344_qwen35_27b|comp9344_server|Qwen3.5-27B|24|results_comp9344_qwen35_27b"
  "cdmcr_sci4750_gemma4_31b_it|sci4750|gemma-4-31B-it|24|results_sci4750_gemma4_31b_it"
  "cdmcr_comp9344_gemma4_31b_it|comp9344_server|gemma-4-31B-it|20|results_comp9344_gemma4_31b_it"
)

WORK_FREE_GB=$(free_gb_of "$MODELS_DIR")
echo "=== [3/4] Launching A800-80GB 27B + 31B Evaluation | GPUs=$NUM_GPUS | FreeDisk=${WORK_FREE_GB}GB ==="

model_allowed() {
  local MK="$1"
  if [ -n "$ONLY_MODELS" ]; then
    case ",$ONLY_MODELS," in
      *,"$MK",*) ;;
      *) return 1 ;;
    esac
  fi
  return 0
}

is_task_done() {
  local SUITE_M="$1"
  local ODIR="$2"
  local EXP_N=4750
  [ "$SUITE_M" != "sci4750" ] && EXP_N=9344
  local PF="$ODIR/preds_CDMCR_Full.jsonl"
  local TF="$ODIR/time_CDMCR_Full.json"
  [ -f "$PF" ] && [ -f "$TF" ] && [ "$(wc -l < "$PF")" -eq "$EXP_N" ]
}

ensure_model_with_lock() {
  local MK="$1"
  local LCK="$REPO_DIR/.dl_locks/dl_${MK}.lock"
  (
    flock -x 200
    "$PY_BIN" "$REPO_DIR/download_model.py" \
      --model_key "$MK" \
      --models_root "$MODELS_DIR" \
      --hf_cache "$HF_HUB_CACHE"
  ) 200>"$LCK"
}

acquire_load_semaphore() {
  local SEM_DIR="$REPO_DIR/.load_sem_lock"
  local WAITED=0
  while ! mkdir "$SEM_DIR" 2>/dev/null; do
    sleep 3
    WAITED=$((WAITED + 3))
    if [ "$WAITED" -ge 900 ]; then
      rm -rf "$SEM_DIR" || true
      WAITED=0
    fi
  done
}

release_load_semaphore() {
  rm -rf "$REPO_DIR/.load_sem_lock" || true
}

maybe_clean_finished_model() {
  local MK="$1"
  [ "$AUTO_CLEAN_MODELS" = "1" ] || return 0
  local FREE_GB
  FREE_GB=$(free_gb_of "$MODELS_DIR")
  if [ "${FREE_GB:-500}" -ge 140 ]; then
    return 0
  fi
  local ENTRY TKEY TSUITE TMK TBS TOUT
  for ENTRY in "${ALL_TASKS[@]}"; do
    IFS='|' read -r TKEY TSUITE TMK TBS TOUT <<< "$ENTRY"
    if [ "$TMK" = "$MK" ] && model_allowed "$TMK"; then
      if ! is_task_done "$TSUITE" "$REPO_DIR/$TOUT"; then
        return 0
      fi
    fi
  done
  echo "[DISK-GUARD] Free disk=${FREE_GB}GB < 140GB and all tasks for $MK are complete; freeing $MODELS_DIR/$MK..."
  rm -rf "$MODELS_DIR/$MK" || true
}

run_task_list_on_gpu() {
  local GPU_IDX="$1"
  shift
  local SUB_TASKS=("$@")
  local N_T="${#SUB_TASKS[@]}"
  local STEP_I IDX

  for ((STEP_I=0; STEP_I<N_T; STEP_I++)); do
    IDX=$(((STEP_I + GPU_IDX) % N_T))
    IFS='|' read -r TKEY TSUITE TMODEL TBS TOUT <<< "${SUB_TASKS[$IDX]}"

    if ! model_allowed "$TMODEL"; then
      continue
    fi

    local ODIR="$REPO_DIR/$TOUT"
    mkdir -p "$ODIR"

    if is_task_done "$TSUITE" "$ODIR"; then
      echo "[GPU $GPU_IDX] [SKIP-DONE] $TKEY already complete."
      continue
    fi

    local CLAIM_DIR="$REPO_DIR/.claims/claim_${TKEY}"
    if ! mkdir "$CLAIM_DIR" 2>/dev/null; then
      continue
    fi
    echo "$$:$(hostname):$(date -u '+%Y-%m-%dT%H:%M:%SZ')" > "$CLAIM_DIR/owner.txt"

    echo "[GPU $GPU_IDX] [MODEL-CHECK] Downloading / verifying $TMODEL..."
    if ! ensure_model_with_lock "$TMODEL"; then
      rm -rf "$CLAIM_DIR" || true
      echo "[GPU $GPU_IDX] [FAIL] Model download failed for $TMODEL" >&2
      return 2
    fi
    local MDIR="$MODELS_DIR/$TMODEL"

    local READY_F="$ODIR/.loaded_${GPU_IDX}_$$"
    rm -f "$READY_F"
    acquire_load_semaphore

    echo "[GPU $GPU_IDX] [START] $TKEY (suite=$TSUITE, model=$TMODEL, bs=$TBS, method=CDMCR_Full)"
    (
      HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
      CUDA_VISIBLE_DEVICES="$GPU_IDX" "$PY_BIN" -u "$REPO_DIR/run_cdmcr_ablation.py" \
        --suite "$TSUITE" \
        --model_id "$MDIR" \
        --hf_cache "$HF_HUB_CACHE" \
        --out_dir "$ODIR" \
        --batch_size "$TBS" \
        --dtype_mode bf16 \
        --worker_ready_file "$READY_F" \
        --methods "CDMCR_Full"
    ) &
    local PY_PID=$!

    local W_LOAD=0
    while [ ! -f "$READY_F" ] && kill -0 "$PY_PID" 2>/dev/null && [ "$W_LOAD" -lt 900 ]; do
      sleep 2
      W_LOAD=$((W_LOAD + 2))
    done
    release_load_semaphore
    rm -f "$READY_F"

    local TASK_RC=0
    wait "$PY_PID" || TASK_RC=$?
    if [ "$TASK_RC" -ne 0 ]; then
      rm -rf "$CLAIM_DIR" || true
      echo "[GPU $GPU_IDX] [FAIL] $TKEY exited with code $TASK_RC" >&2
      return "$TASK_RC"
    fi

    "$PY_BIN" "$REPO_DIR/analyze_cdmcr_formal.py" --results_dir "$ODIR" || true
    echo "[GPU $GPU_IDX] [COMPLETE] $TKEY"
  done
}

run_stage_parallel() {
  local STAGE_NAME="$1"
  shift
  local STAGE_TASKS=("$@")
  local MAX_W="$NUM_GPUS"
  [ "$MAX_W" -gt "${#STAGE_TASKS[@]}" ] && MAX_W="${#STAGE_TASKS[@]}"

  echo ">>> Starting Stage [$STAGE_NAME] across $MAX_W GPU worker(s)..."
  local PIDS=()
  local G
  for ((G=0; G<MAX_W; G++)); do
    ( run_task_list_on_gpu "$G" "${STAGE_TASKS[@]}" ) 2>&1 | tee -a "$REPO_DIR/logs/worker_gpu${G}.log" &
    PIDS+=("$!")
    sleep 2
  done

  local STAGE_RC=0
  local P
  for P in "${PIDS[@]}"; do
    wait "$P" || STAGE_RC=$?
  done
  release_load_semaphore
  if [ "$STAGE_RC" -ne 0 ]; then
    echo "[FATAL] Stage [$STAGE_NAME] failed with exit code $STAGE_RC" >&2
    exit "$STAGE_RC"
  fi
}

# If free disk < 140 GB (or <=2 GPUs), stage 27B first -> clean 27B if <140GB -> stage 31B so disk NEVER overflows!
# If >= 3 GPUs AND >= 140 GB free disk, run all 4 tasks simultaneously across 4 GPUs!
if [ "$NUM_GPUS" -ge 3 ] && [ "${WORK_FREE_GB:-0}" -ge 140 ]; then
  run_stage_parallel "ALL_4_TASKS_27B_AND_31B" "${ALL_TASKS[@]}"
else
  run_stage_parallel "STAGE1_QWEN35_27B" "${ALL_TASKS[0]}" "${ALL_TASKS[1]}"
  maybe_clean_finished_model "Qwen3.5-27B"
  run_stage_parallel "STAGE2_GEMMA4_31B" "${ALL_TASKS[2]}" "${ALL_TASKS[3]}"
  maybe_clean_finished_model "gemma-4-31B-it"
fi

echo "=== [4/4] Packaging 27B + 31B Results into cdmcr_a800_27b_31b_results.tar.gz ==="
OUT_TAR="$REPO_DIR/cdmcr_a800_27b_31b_results.tar.gz"
RES_DIRS=()
for D in "$REPO_DIR"/results_*; do
  [ -d "$D" ] && RES_DIRS+=("$(basename "$D")")
done
tar -czf "$OUT_TAR" -C "$REPO_DIR" "${RES_DIRS[@]}" logs
ls -lh "$OUT_TAR"
echo "=== ALL 27B & 31B TASKS COMPLETE! Send back: $OUT_TAR ==="
