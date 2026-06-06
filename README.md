# Infinite Streaming Hazard Detection

A real-time industrial-safety vision-language system that watches a **continuous,
never-ending camera stream** and emits one compact, schema-constrained hazard
decision per step. It is built on top of
[StreamingVLM](https://arxiv.org/abs/2510.09608) (MIT-HAN-Lab), which handles
infinite video with **bounded memory** via an attention-sink plus sliding-window
KV cache and contiguous 3D RoPE. Instead of free-form commentary, the model is
adapted to output a small JSON safety decision that can drive a downstream alarm
system.

The core property is that memory and per-step latency stay **constant regardless
of how long the stream has been running** — the system can monitor a camera for
hours or days without unbounded KV growth or drift.

## What it does

A single model handles two industrial hazard tasks via prompt switching:

1. **Forklift Entry Hazard** — is a forklift moving *towards* the camera while
   *inside* a protected entry zone?
2. **Robot Zone Intrusion** — is a worker *inside* an active robot/machine
   workspace?

At every decision step the model emits exactly one JSON object with short keys,
for example:

```json
{"hl": "unsafe_forklift_approach", "hp": "yes", "zr": "inside", "os": "moving", "od": "towards"}
```

| Key  | Meaning          |
|------|------------------|
| `hl` | hazard_label     |
| `hp` | hazard_present   |
| `zr` | zone_relation    |
| `os` | object_state     |
| `od` | object_direction (forklift task only) |

Decisions are derived end-to-end by the VLM — there is no separate object
detector, bounding-box head, or segmentation stage.

## Overlays

The decision stream is rendered back onto the source video as a live banner so a
human operator can audit the model in real time.

### Forklift Entry Hazard

![Forklift hazard overlay](assets/forklift_overlay.png)

### Robot Zone Intrusion

![Robot zone-intrusion overlay](assets/robot_overlay.png)

## How it works

- **Backbone:** Qwen2.5-VL-7B-Instruct adapted with StreamingVLM's streaming
  attention so the stream is processed incrementally with bounded state.
- **Bounded memory:** a fixed text sink (512 tokens) plus a 512-token recent-text
  sliding window and a short vision window — steady-state KV stays at roughly a
  few thousand tokens, independent of stream length.
- **Output:** one compact JSON decision per decision step; the schema is fixed so
  outputs can be FSM-constrained at inference for guaranteed validity.
- **Adaptation:** LoRA adapters on the LLM linear projections; the vision tower
  stays frozen. This is the single-GPU (V100 32 GB) training track.

## Repository layout

```
hazard_vlm/
  constants.py                       # task prompts + JSON schemas (single source of truth)
  data/
    prepare_hazard_dataset.py        # build streaming training trees from raw video + labels
    verify_dataset.py                # schema / integrity checks on the prepared dataset
  training/
    train_lora.py                    # LoRA SFT entrypoint (single-GPU, fp16, sdpa)
  inference/
    sanity_check.py                  # single-clip JSON-validity probe
    sanity_check_multiturn.py        # multi-turn streaming probe
    eval_forklift_experiments.py     # forklift evaluation harness
    eval_robot_experiments.py        # robot evaluation harness
    compare_robot_experiments.py     # side-by-side run comparison
scripts/
  sft_stage_1_lora.sh                # Stage 1: broad SFT
  sft_stage_2_lora.sh                # Stage 2: hazard-event annealing
  run_pipeline_lora.sh               # Stage 1 -> Stage 2 chained, auto-resume
  run_robot_experiments.sh           # robot experiment launcher
Decision_rules/
  fork.txt                           # human-written forklift task definition
  robot.txt                          # human-written robot task definition
requirements-lora.txt
```

## Pipeline

The system is trained and run as a streaming pipeline:

1. **Prepare** — `hazard_vlm/data/prepare_hazard_dataset.py` turns raw CCTV clips
   and per-frame label JSON into StreamingVLM training trees. Labels are aligned
   to video by true probed frame index (not filename timestamps) and aggregated
   into per-step decisions. Validation holds out entire cameras, not random clips.
2. **Train** — two-stage LoRA SFT: Stage 1 broad supervised fine-tuning over fixed
   windows, then Stage 2 event-centered annealing on hazard transitions.
   ```bash
   export STREAMINGVLM_ROOT=$(realpath streaming-vlm)
   export DATASET_PATH=$(realpath Hazard-Stream-Train-Robot)
   bash scripts/sft_stage_1_lora.sh
   bash scripts/sft_stage_2_lora.sh
   # or end-to-end with auto-resume:
   bash scripts/run_pipeline_lora.sh
   ```
3. **Run / evaluate** — stream a clip (or live source) through the trained adapter
   and emit the 2 Hz JSON decision stream, optionally rendered as the overlays
   above.
   ```bash
   python hazard_vlm/inference/sanity_check.py
   python hazard_vlm/inference/eval_robot_experiments.py
   ```

## Design notes

- **Bounded memory is the headline:** KV cache and per-step latency do not grow
  with stream length, which is what makes indefinite monitoring practical.
- **Schema-constrained output:** every step is one valid JSON object; constrained
  decoding at inference makes 100% schema validity a deployment guarantee.
- **Safety-biased labels:** per-step ground truth uses conservative aggregation so
  the model is trained to err toward flagging, and the hazard label is always
  re-derived from the atomic fields to stay internally consistent.
- **Camera-held-out evaluation:** generalization is measured on cameras never seen
  in training, not on random clips from training cameras.

## Hardware

The training track in this repository targets a single **NVIDIA V100 32 GB**
(Volta): fp16, SDPA attention, no FlashAttention-2 or liger kernel, with LoRA
adapters keeping the trainable parameter count to a fraction of the 7B base model.
