#!/usr/bin/env bash
# LoRA SFT Stage 2 (hazard-event annealing) on a single V100 32 GB.
# See agent.md §8b.
set -euo pipefail

: "${STREAMINGVLM_ROOT:?set STREAMINGVLM_ROOT to the local streaming-vlm clone}"
: "${DATASET_PATH:?set DATASET_PATH to the Hazard-Stream-Train directory}"

HERE="$(cd "$(dirname "$(realpath "$0")")" && pwd)"
REPO="$(dirname "$HERE")"

export VIDEO_MIN_PIXELS=78400
# Kept aligned with Stage 1 — Stage 2's OOM was driven by response sequence
# length (one ~30-tok JSON per 0.5s decision), not vision pixels. The fix is
# in prepare_hazard_dataset.py: stage2_chunks now clamps spans to [16, 32]s
# and splits long hazard runs into 2 overlapping 32s chunks.
export VIDEO_MAX_PIXELS=786432
export FPS_MAX_FRAMES=480
export FPS=1.5

text_sink=512
TEXT_SLIDING_WINDOW=512

epoch_num=2
gradient_accumulation_steps=8       # smaller corpus → smaller effective BS
learning_rate=1e-4                  # annealing: ~half of stage-1 LoRA LR
model_name="Qwen/Qwen2.5-VL-7B-Instruct"

WANDB_API_KEY=${WANDB_API_KEY:-your-wandb-api-key}
WANDB_ENTITY=${WANDB_ENTITY:-your-wandb-entity}
WANDB_PROJECT_NAME=StreamingVLM_Hazard_LoRA_stage_2
RUN_NAME_SUFFIX="${RUN_NAME_SUFFIX:-strict}"
RUN_NAME="${WANDB_PROJECT_NAME}_e${epoch_num}_lr${learning_rate}_r32_balanced_${RUN_NAME_SUFFIX}"
# Override by exporting OUTPUT_DIR before invocation. Defaults to ./checkpoints
# for backward compat; set to /data/streaming_hazard_checkpoints when / has tight
# headroom (Stage 2 v2 ENOSPC, §13 2026-04-28).
OUTPUT_DIR="${OUTPUT_DIR:-./checkpoints}"
timestamp="$(date +%Y%m%d_%H%M%S)"

TRAIN_FILES=( "$DATASET_PATH/train_hazard_events_with_seeks.jsonl" )
VALID_FILES=( "$DATASET_PATH/valid_hazard_events_with_seeks.jsonl" )

export PYTHONPATH="$STREAMINGVLM_ROOT:$REPO:${PYTHONPATH:-}"
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=1800
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
export WANDB_API_KEY WANDB_ENTITY
export WANDB_PROJECT="$WANDB_PROJECT_NAME"

python "$REPO/hazard_vlm/training/train_lora.py" \
  --output_dir "${OUTPUT_DIR}/${RUN_NAME}_${timestamp}" \
  --overwrite_output_dir True \
  --run_name "$RUN_NAME" \
  --do_train True \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps $gradient_accumulation_steps \
  --learning_rate $learning_rate \
  --warmup_ratio 0.03 \
  --optim adamw_torch \
  --lr_scheduler_type cosine \
  --num_train_epochs $epoch_num \
  --logging_steps 1 \
  --fp16 True \
  --gradient_checkpointing True \
  --pretrained_model_name_or_path "$model_name" \
  --train_annotation_paths "${TRAIN_FILES[@]}" \
  --dataloader_num_workers 8 \
  --report_to wandb \
  --ignore_data_skip False \
  --save_strategy steps \
  --save_steps 5 \
  --save_total_limit 10 \
  --load_best_model_at_end False \
  --greater_is_better False \
  --prediction_loss_only True \
  --eval_steps 10 \
  --metric_for_best_model eval_loss \
  --eval_strategy steps \
  --per_device_eval_batch_size 1 \
  --eval_annotation_paths "${VALID_FILES[@]}" \
  --text_sink $text_sink \
  --text_sliding_window $TEXT_SLIDING_WINDOW \
  --initial_fps_frames 3 \
  --streaming_fps_frames 3 \
  --lora_r 32 \
  --lora_alpha 64 \
  --lora_dropout 0.05 \
  --lora_target_modules "" \
  --lora_target_modules_regex '^model\.layers\.\d+\.(self_attn\.[qkvo]_proj|mlp\.(gate|up|down)_proj)$' \
  --balanced_sampling True \
  --vision_lora False \
  "$@"
