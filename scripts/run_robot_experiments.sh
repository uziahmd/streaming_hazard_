#!/usr/bin/env bash
# Robot prompt/label versioning experiment orchestrator (back-to-back).
#
# Phases (idempotent, gated by marker files in $STATE_DIR):
#   01  base_eval_v1_promptA
#   02  base_eval_v2_promptA
#   03  base_eval_v3_promptB
#   04  train_v1_promptA          (Stage 1 + Stage 2 via run_pipeline_lora.sh)
#   05  train_v2_promptA
#   06  train_v3_promptB
#   07  ft_eval_v1_promptA
#   08  ft_eval_v2_promptA
#   09  ft_eval_v3_promptB
#   10  compare
#
# Re-running this script skips completed phases. To force-rerun a phase,
# delete its marker under $STATE_DIR and re-launch.
#
# Usage:
#   export STREAMINGVLM_ROOT=$(realpath streaming-vlm)
#   nohup bash scripts/run_robot_experiments.sh > logs/robot_experiments/orchestrator.log 2>&1 &
#
# Optional env:
#   PREPARED_ROOT  default /data/uzair/streaming_vlm_data/prepared/robot_prompt_label_versioning
#   OUTPUT_DIR     checkpoint output root (forwarded to run_pipeline_lora.sh)
#   EVAL_ROOT      default ./eval_outputs/robot_prompt_label_versioning
#   MAX_RECORDS    optional cap for the eval (debug). 0 / unset = full split.
set -euo pipefail

: "${STREAMINGVLM_ROOT:?set STREAMINGVLM_ROOT to the local streaming-vlm clone}"

HERE="$(cd "$(dirname "$(realpath "$0")")" && pwd)"
REPO="$(dirname "$HERE")"

# Activate the conda env that has torch + livecc_utils + qwen_vl_utils. The
# stage launchers call `python` plain, so this env must be on PATH for the
# child shells too.
CONDA_ENV="${CONDA_ENV:-streamingvlm-sft}"
if [[ -n "${CONDA_PREFIX:-}" && "${CONDA_PREFIX##*/}" == "$CONDA_ENV" ]]; then
  echo "[orch] conda env already active: $CONDA_PREFIX"
else
  CONDA_BASE="$(/home/uzair/miniforge3/bin/conda info --base 2>/dev/null || echo /home/uzair/miniforge3)"
  # shellcheck disable=SC1091
  source "$CONDA_BASE/etc/profile.d/conda.sh"
  conda activate "$CONDA_ENV"
  echo "[orch] activated conda env: $CONDA_PREFIX"
fi

PREPARED_ROOT="${PREPARED_ROOT:-/data/uzair/streaming_vlm_data/prepared/robot_prompt_label_versioning}"
EVAL_ROOT="${EVAL_ROOT:-$REPO/eval_outputs/robot_prompt_label_versioning}"
LOG_DIR="${LOG_DIR:-$REPO/logs/robot_experiments}"
STATE_DIR="${STATE_DIR:-$LOG_DIR/state}"
MAX_RECORDS="${MAX_RECORDS:-0}"

mkdir -p "$LOG_DIR" "$STATE_DIR" "$EVAL_ROOT"

VARIANTS=(v1_promptA v2_promptA v3_promptB)
CHECKPOINT_ROOT_FOR_GLOB="${OUTPUT_DIR:-$REPO/checkpoints}"

export PYTHONPATH="$STREAMINGVLM_ROOT:$REPO:${PYTHONPATH:-}"
export VIDEO_MIN_PIXELS=78400
export VIDEO_MAX_PIXELS=2408448
export FPS_MAX_FRAMES=480
export TOKENIZERS_PARALLELISM=false

# ─── helpers ─────────────────────────────────────────────────────────────────
phase_done() { [[ -f "$STATE_DIR/$1.done" ]]; }
phase_mark() { date -Iseconds > "$STATE_DIR/$1.done"; }

run_phase() {
  local name="$1"; shift
  if phase_done "$name"; then
    echo "[orch] [$name] already done — skip"
    return 0
  fi
  local log="$LOG_DIR/${name}.log"
  echo "[orch] [$name] START $(date -Iseconds)"
  echo "[orch] [$name] log → $log"
  if ( "$@" ) 2>&1 | tee "$log"; then
    phase_mark "$name"
    echo "[orch] [$name] OK $(date -Iseconds)"
  else
    echo "[orch] [$name] FAILED $(date -Iseconds)"
    exit 1
  fi
}

# ─── eval helper ─────────────────────────────────────────────────────────────
do_eval() {
  # Args: variant adapter_path out_dir
  local variant="$1" adapter="$2" out_dir="$3"
  mkdir -p "$out_dir"
  local extra=()
  if [[ "$MAX_RECORDS" != "0" ]]; then
    extra+=(--max_records "$MAX_RECORDS")
  fi
  python "$REPO/hazard_vlm/inference/eval_robot_experiments.py" \
    --variant "$variant" \
    --dataset_root "$PREPARED_ROOT/$variant" \
    --adapter "$adapter" \
    --output_dir "$out_dir" \
    "${extra[@]}"
}

# ─── training helper ─────────────────────────────────────────────────────────
do_train() {
  # Args: variant
  # `--save_total_limit 50` keeps every save_steps=5 checkpoint across both
  # stages so the post-hoc progression eval can locate epoch-boundary ckpts.
  # Stage 1 produces ~38 saves at 192 total steps; Stage 2 v2 ~12 saves at
  # 62 steps. 50 covers both with headroom; HfArgumentParser is last-arg-wins
  # so this overrides the launchers' built-in `--save_total_limit 10`.
  # `--report_to none` disables the wandb callback (broken local API key);
  # losses still go to stdout (captured in $LOG_DIR/train_*.log) and to each
  # checkpoint's trainer_state.json log_history.
  local variant="$1"
  export DATASET_PATH="$PREPARED_ROOT/$variant"
  export RUN_NAME_SUFFIX="$variant"
  bash "$HERE/run_pipeline_lora.sh" --save_total_limit 50 --report_to none
}

# Locate latest Stage 2 final checkpoint for a variant.
locate_ft_adapter() {
  local variant="$1"
  local run
  run=$(ls -td "$CHECKPOINT_ROOT_FOR_GLOB"/StreamingVLM_Hazard_LoRA_stage_2_*"${variant}"_* 2>/dev/null | head -n1 || true)
  if [[ -z "${run:-}" ]]; then
    echo "" && return 0
  fi
  local ckpt
  ckpt=$(ls -d "$run"/checkpoint-* 2>/dev/null | sort -V | tail -n1 || true)
  echo "${ckpt:-}"
}

# Locate the checkpoint whose recorded epoch is closest to `target` for a
# given stage+variant. Reads each checkpoint-*/trainer_state.json and picks
# the save event with the smallest |epoch - target|. Falls back to "" if no
# matching run dir exists.
locate_ckpt_by_epoch() {
  # Args: stage(1|2) variant target_epoch
  local stage="$1" variant="$2" target="$3"
  local run
  run=$(ls -td "$CHECKPOINT_ROOT_FOR_GLOB"/StreamingVLM_Hazard_LoRA_stage_${stage}_*"${variant}"_* 2>/dev/null | head -n1 || true)
  if [[ -z "${run:-}" ]]; then echo ""; return 0; fi
  python3 - "$run" "$target" <<'PY'
import json, os, sys
run, target = sys.argv[1], float(sys.argv[2])
best_path, best_diff = "", float("inf")
for name in sorted(os.listdir(run)):
    if not name.startswith("checkpoint-"):
        continue
    p = os.path.join(run, name, "trainer_state.json")
    if not os.path.isfile(p):
        continue
    with open(p) as f:
        s = json.load(f)
    ep = float(s.get("epoch", -1.0))
    d = abs(ep - target)
    if d < best_diff:
        best_diff, best_path = d, os.path.join(run, name)
print(best_path)
PY
}

# ─── phases ──────────────────────────────────────────────────────────────────
nvidia-smi --query-gpu=name,memory.free --format=csv,noheader > "$LOG_DIR/gpu.txt" || true
echo "[orch] starting at $(date -Iseconds)"
echo "[orch] PREPARED_ROOT=$PREPARED_ROOT"
echo "[orch] EVAL_ROOT=$EVAL_ROOT"
echo "[orch] CHECKPOINT_ROOT=$CHECKPOINT_ROOT_FOR_GLOB"
echo "[orch] MAX_RECORDS=$MAX_RECORDS"

# Phases 01–03: base Qwen eval
for v in "${VARIANTS[@]}"; do
  run_phase "base_eval_${v}" do_eval "$v" "" "$EVAL_ROOT/base/$v"
done

# Phases 04–06: training pipeline (Stage 1 → Stage 2) per variant
for v in "${VARIANTS[@]}"; do
  run_phase "train_${v}" do_train "$v"
done

# Phases 07–09: fine-tuned eval (Stage 2 final ckpt per variant)
for v in "${VARIANTS[@]}"; do
  if phase_done "ft_eval_${v}"; then
    echo "[orch] [ft_eval_${v}] already done — skip"
    continue
  fi
  ADAPTER=$(locate_ft_adapter "$v")
  if [[ -z "$ADAPTER" ]]; then
    echo "[orch] [ft_eval_${v}] cannot locate Stage 2 adapter — looked under $CHECKPOINT_ROOT_FOR_GLOB"
    exit 1
  fi
  echo "[orch] [ft_eval_${v}] adapter=$ADAPTER"
  run_phase "ft_eval_${v}" do_eval "$v" "$ADAPTER" "$EVAL_ROOT/ft/$v"
done

# Progression eval — intermediate ckpts per variant so we can see the training
# trajectory. Stage 1 runs only 1 epoch, so its e1 final == Stage 2 starting
# point (informative as the post-Stage-1 / pre-Stage-2 anchor).
PROGRESSION=(
  "stage1_e1:1:1.0"
  "stage2_e1:2:1.0"
)
for v in "${VARIANTS[@]}"; do
  for spec in "${PROGRESSION[@]}"; do
    ph_name="${spec%%:*}"
    rest="${spec#*:}"
    stage="${rest%%:*}"
    target_epoch="${rest##*:}"
    phase_id="progression_${v}_${ph_name}"
    if phase_done "$phase_id"; then
      echo "[orch] [$phase_id] already done — skip"
      continue
    fi
    ADAPTER=$(locate_ckpt_by_epoch "$stage" "$v" "$target_epoch")
    if [[ -z "$ADAPTER" ]]; then
      echo "[orch] [$phase_id] cannot find ckpt for stage $stage epoch $target_epoch on $v"
      exit 1
    fi
    echo "[orch] [$phase_id] adapter=$ADAPTER"
    run_phase "$phase_id" do_eval "$v" "$ADAPTER" "$EVAL_ROOT/progression/$v/$ph_name"
  done
done

# Phase 19: comparison (covers base, ft, and progression)
run_phase "compare" python "$REPO/hazard_vlm/inference/compare_robot_experiments.py" --root "$EVAL_ROOT"

echo "[orch] all phases complete at $(date -Iseconds)"
echo "[orch] outputs under $EVAL_ROOT"
