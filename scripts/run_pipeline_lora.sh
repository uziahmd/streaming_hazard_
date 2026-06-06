#!/usr/bin/env bash
# Run Stage 1 → Stage 2 LoRA back-to-back, unattended.
#
# Usage:
#   export STREAMINGVLM_ROOT=$(realpath streaming-vlm)
#   export DATASET_PATH=$(realpath Hazard-Stream-Train-Robot)
#   bash scripts/run_pipeline_lora.sh [extra TrainingArguments flags ...]
#
# Any flags you pass here are forwarded to BOTH stage launchers via their
# "$@" pass-through, so e.g. `--num_train_epochs 1 --eval_steps 30
# --report_to none` applies to both Stage 1 and Stage 2.
#
# Stage 2 resume: after Stage 1 exits 0, we glob the newest
# checkpoints/StreamingVLM_Hazard_LoRA_stage_1_*/checkpoint-<N> dir and feed
# it to Stage 2 as --resume_adapter_path. Stage 2 loads those adapters with
# a FRESH optimizer so the annealing LR schedule starts from step 0.
set -euo pipefail

: "${STREAMINGVLM_ROOT:?set STREAMINGVLM_ROOT to the local streaming-vlm clone}"
: "${DATASET_PATH:?set DATASET_PATH to the Hazard-Stream-Train-Robot directory}"

HERE="$(cd "$(dirname "$(realpath "$0")")" && pwd)"
REPO="$(dirname "$HERE")"
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="$REPO/logs/pipeline_$STAMP"
mkdir -p "$LOG_DIR"

echo "[pipeline] logs → $LOG_DIR"
echo "[pipeline] forwarded args: $*"
nvidia-smi --query-gpu=name,memory.free --format=csv,noheader | tee "$LOG_DIR/gpu.txt"

# ── Stage 1 ───────────────────────────────────────────────────────────────
echo "[pipeline] Stage 1 starting $(date -Iseconds)" | tee -a "$LOG_DIR/pipeline.log"
bash "$HERE/sft_stage_1_lora.sh" "$@" 2>&1 | tee "$LOG_DIR/stage1.log"
echo "[pipeline] Stage 1 done $(date -Iseconds)"    | tee -a "$LOG_DIR/pipeline.log"

# Locate Stage 1's final checkpoint (newest run dir → highest-numbered step).
# Honors OUTPUT_DIR override so stage launchers and this resume-glob agree.
CKPT_ROOT="${OUTPUT_DIR:-$REPO/checkpoints}"
STAGE1_RUN=$(ls -td "$CKPT_ROOT"/StreamingVLM_Hazard_LoRA_stage_1_* 2>/dev/null | head -n1 || true)
[[ -n "${STAGE1_RUN:-}" ]] || { echo "[pipeline] no Stage 1 run dir"; exit 1; }
STAGE1_CKPT=$(ls -d "$STAGE1_RUN"/checkpoint-* 2>/dev/null | sort -V | tail -n1 || true)
[[ -n "${STAGE1_CKPT:-}" ]] || { echo "[pipeline] no Stage 1 checkpoint in $STAGE1_RUN"; exit 1; }
echo "[pipeline] Stage 1 final adapter: $STAGE1_CKPT" | tee -a "$LOG_DIR/pipeline.log"

# ── Stage 2 ───────────────────────────────────────────────────────────────
# `--num_train_epochs 2` is appended last so it overrides any earlier value
# passed via `"$@"` (HfArgumentParser is last-arg-wins). Stage 2 anneals on
# the smaller event corpus and benefits from 2 epochs even when Stage 1 is
# capped at 1 via CLI.
echo "[pipeline] Stage 2 starting $(date -Iseconds)" | tee -a "$LOG_DIR/pipeline.log"
bash "$HERE/sft_stage_2_lora.sh" "$@" --resume_adapter_path "$STAGE1_CKPT" --num_train_epochs 2 2>&1 | tee "$LOG_DIR/stage2.log"
echo "[pipeline] Stage 2 done $(date -Iseconds)"    | tee -a "$LOG_DIR/pipeline.log"

echo "[pipeline] all done at $(date -Iseconds) — logs in $LOG_DIR"
