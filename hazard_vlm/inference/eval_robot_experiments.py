"""Batch evaluator for the relabeled robot prompt/label versioning track.

Runs **multi-turn streaming-style** inference matching how
`lmm_dataset.py::preprocess_conversation_stream` reshapes training data:
24 user/assistant turns × 1 s chunks per 24 s window, each assistant
turn emitting ~2 JSONs (one per 0.5 s @ 2 Hz). Single-shot generate
breaks the conditioning (the model never saw a single-turn 24 s prompt
during training and only emits 1–2 JSONs before EOS), so we replay the
training format faithfully. Per `sanity_check_multiturn.py`, the full
conversation is rebuilt and re-encoded each turn (O(N²) compute) — fine
for one-time eval, not a streaming-throughput design.

    raw_predictions.jsonl   one line per record  {idx, video, ws, we, raw, parsed, valid}
    step_predictions.jsonl  one line per step    {idx, t_start, t_end, gt, pred}
    summary.json            variant-level metrics (counts, rates, F1, per-field)
"""
import argparse
import json
import os
import re
import sys
import time
from collections import Counter
from datetime import datetime

import torch
from peft import PeftModel
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

# qwen_vl_utils env vars (VIDEO_MAX_PIXELS, FPS_MAX_FRAMES) are read at import
# time. Callers must export them before launching this script for the spatial
# resize to match training resolution.
from livecc_utils import _read_video_decord_plus, _spatial_resize_video  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from hazard_vlm.constants import ROBOT_PROMPT_LABEL_EXPERIMENTS  # noqa: E402

# Streaming inference shape (matches lmm_dataset.preprocess_conversation_stream
# with streaming_fps_frames=3 at FPS=1.5 → 2 s chunks, 3 frames each, one JSON
# per turn). Coarser cadence than the original 0.5 s recipe, matching the
# step2s training data.
TURN_DURATION_SEC = 2.0
FRAMES_PER_TURN = 3
WINDOW_SEC = 24.0
N_TURNS = int(WINDOW_SEC / TURN_DURATION_SEC)

JSON_OBJ = re.compile(r"\{[^{}]*\}")
ROBOT_WORKER_KEYS = ("hazard_label", "hazard_present", "worker_in_workspace", "object_state")
ALLOWED_OS = {
    "v1": {"stationary", "moving"},
    "v2": {"stationary", "moving"},
    "v3": {"active", "inactive"},
}
ACTIVE_STATES = {"v1": "moving", "v2": "moving", "v3": "active"}

VARIANTS = {
    "v1_promptA": "v1",
    "v2_promptA": "v2",
    "v3_promptB": "v3",
}


def parse_jsons(text: str) -> list[dict]:
    out: list[dict] = []
    for m in JSON_OBJ.finditer(text):
        try:
            out.append(json.loads(m.group(0)))
        except json.JSONDecodeError:
            pass
    return out


def schema_ok(j: dict, label_version: str) -> bool:
    if set(j.keys()) != set(ROBOT_WORKER_KEYS):
        return False
    return (
        j["hazard_present"] in {"yes", "no"}
        and j["worker_in_workspace"] in {"yes", "no"}
        and j["object_state"] in ALLOWED_OS[label_version]
        and j["hazard_label"] in {"unsafe_machine_proximity", "no_hazard"}
    )


def f1_binary(tp: int, fp: int, fn: int) -> float:
    if tp == 0 and (fp + fn) == 0:
        return 1.0
    if tp == 0:
        return 0.0
    p = tp / (tp + fp)
    r = tp / (tp + fn)
    return 2 * p * r / (p + r) if (p + r) else 0.0


def macro_f1(per_class: dict[str, dict[str, int]]) -> float:
    f1s = []
    for cls, cm in per_class.items():
        f1s.append(f1_binary(cm["tp"], cm["fp"], cm["fn"]))
    return sum(f1s) / len(f1s) if f1s else 0.0


def update_class_cm(per_class: dict, classes: set, gt: str, pred: str) -> None:
    for c in classes:
        cm = per_class.setdefault(c, {"tp": 0, "fp": 0, "fn": 0, "tn": 0})
        if gt == c and pred == c:
            cm["tp"] += 1
        elif gt != c and pred == c:
            cm["fp"] += 1
        elif gt == c and pred != c:
            cm["fn"] += 1
        else:
            cm["tn"] += 1


def readlastline(path: str) -> bytes:
    with open(path, "rb") as f:
        f.seek(-2, 2)
        while f.read(1) != b"\n":
            f.seek(-2, 1)
        return f.readline()


def load_records(jsonl_path: str, max_records: int | None) -> list[list]:
    seeks = json.loads(readlastline(jsonl_path))
    out = []
    with open(jsonl_path) as f:
        for off in seeks:
            if max_records is not None and len(out) >= max_records:
                break
            f.seek(off)
            out.append(json.loads(f.readline()))
    return out


def load_clip(video_abs: str, ws: float, we: float) -> torch.Tensor:
    """Read clip via livecc_utils path that training uses, then spatial-resize."""
    video_dict = {"video": video_abs, "video_start": ws, "video_end": we}
    clip, _, _ = _read_video_decord_plus(video_dict, return_pts=True, strict_fps=True)
    return _spatial_resize_video(clip)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=tuple(VARIANTS.keys()))
    ap.add_argument("--dataset_root", required=True,
                    help="Prepared variant root containing valid_s12w24_with_seeks.jsonl + videos/")
    ap.add_argument("--adapter", default="",
                    help="PEFT adapter dir. Empty = base Qwen probe.")
    ap.add_argument("--base_model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--max_records", type=int, default=0,
                    help="Cap records evaluated (debug). 0 = all.")
    ap.add_argument("--max_new_tokens", type=int, default=128,
                    help="Per-turn budget. ~30 tokens/JSON × 2 JSONs + ' ...' ~= 70.")
    args = ap.parse_args()

    label_version = VARIANTS[args.variant]
    expected_prompt_letter, prompt = ROBOT_PROMPT_LABEL_EXPERIMENTS[label_version]
    os.makedirs(args.output_dir, exist_ok=True)

    valid_jsonl = os.path.join(args.dataset_root, "valid_s12w24_with_seeks.jsonl")
    assert os.path.isfile(valid_jsonl), f"missing {valid_jsonl}"

    max_records = args.max_records if args.max_records > 0 else None
    records = load_records(valid_jsonl, max_records)
    print(f"[eval] variant={args.variant} label={label_version} prompt={expected_prompt_letter} "
          f"n_records={len(records)} adapter={'base' if not args.adapter else args.adapter}")

    print(f"[{datetime.now().isoformat(timespec='seconds')}] Loading base model {args.base_model}")
    processor = AutoProcessor.from_pretrained(args.base_model, padding_side="right")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.base_model, torch_dtype=torch.float16, attn_implementation="sdpa", device_map="cuda"
    )
    if args.adapter:
        print(f"[{datetime.now().isoformat(timespec='seconds')}] Loading + merging adapter {args.adapter}")
        peft_model = PeftModel.from_pretrained(model, args.adapter, is_trainable=False)
        vision_dir = os.path.join(args.adapter, "vision")
        if os.path.isdir(vision_dir):
            print(f"[adapter] Loading second adapter 'vision' from {vision_dir}")
            peft_model.load_adapter(vision_dir, adapter_name="vision", is_trainable=False)
            peft_model.base_model.set_adapter(["default", "vision"])
        model = peft_model.merge_and_unload()
    model.eval()

    eot_token = processor.tokenizer.convert_tokens_to_ids("<|im_end|>")

    # Aggregators
    n_records = len(records)
    n_steps_total = 0
    n_steps_aligned = 0
    n_candidates = 0
    n_parsed = 0
    n_valid = 0

    field_correct = {k: 0 for k in ROBOT_WORKER_KEYS}
    field_total = {k: 0 for k in ROBOT_WORKER_KEYS}
    field_class_cm: dict[str, dict[str, dict[str, int]]] = {k: {} for k in ROBOT_WORKER_KEYS}
    field_classes = {
        "hazard_label": {"unsafe_machine_proximity", "no_hazard"},
        "hazard_present": {"yes", "no"},
        "worker_in_workspace": {"yes", "no"},
        "object_state": ALLOWED_OS[label_version],
    }
    # hazard_present binary (positive = "yes")
    hp_tp = hp_fp = hp_tn = hp_fn = 0

    raw_path = os.path.join(args.output_dir, "raw_predictions.jsonl")
    step_path = os.path.join(args.output_dir, "step_predictions.jsonl")
    raw_f = open(raw_path, "w")
    step_f = open(step_path, "w")

    t_start = time.time()
    for idx, rec in enumerate(records):
        user = rec[0]
        video_rel = user["content"][0]["video"]
        ws = float(user["content"][0]["video_start"])
        we = float(user["content"][0]["video_end"])
        # Resolve relative video path against dataset_root
        video_abs = os.path.join(args.dataset_root, video_rel)
        # GT text_stream: list of [t0, t1, json_string]
        gt_stream = rec[1]["content"][0]["text_stream"]
        gt_steps = [(float(t0), float(t1), json.loads(s)) for (t0, t1, s) in gt_stream]

        # Load full clip the way training does, then chunk into 1 s pieces.
        clip = load_clip(video_abs, ws, we)
        if clip.shape[0] != N_TURNS * FRAMES_PER_TURN:
            print(f"[WARN] rec {idx} clip has {clip.shape[0]} frames, "
                  f"expected {N_TURNS*FRAMES_PER_TURN}; truncating/padding")
            clip = clip[: N_TURNS * FRAMES_PER_TURN]
        n_turns_eff = clip.shape[0] // FRAMES_PER_TURN

        # Multi-turn streaming replay: rebuild and re-encode the full
        # conversation each turn (sanity_check_multiturn pattern).
        conversation: list[dict] = [{"role": "previous text", "content": prompt}]
        all_videos: list[torch.Tensor] = []
        per_turn_raws: list[str] = []
        t0 = time.time()
        for ti in range(n_turns_eff):
            t_a = ws + ti * TURN_DURATION_SEC
            t_b = ws + (ti + 1) * TURN_DURATION_SEC
            chunk = clip[ti * FRAMES_PER_TURN : (ti + 1) * FRAMES_PER_TURN]
            user_content = [
                {"type": "text", "text": f"Time={t_a:.1f}-{t_b:.1f}s "},
                {"type": "video", "video": chunk},
            ]
            conversation.append({"role": "user", "content": user_content})
            all_videos.append(chunk)
            text = processor.apply_chat_template(
                conversation, tokenize=False, add_generation_prompt=True
            )
            inputs = processor(
                text=[text], videos=all_videos, return_tensors="pt", padding=True
            ).to("cuda")
            with torch.no_grad():
                out = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    pad_token_id=eot_token,
                    eos_token_id=eot_token,
                )
            gen = out[0, inputs.input_ids.shape[1]:]
            turn_raw = processor.decode(gen, skip_special_tokens=True)
            per_turn_raws.append(turn_raw)
            conversation.append({
                "role": "assistant",
                "content": [{"type": "text", "text": turn_raw}],
            })
        raw = " ".join(per_turn_raws)
        gen_secs = time.time() - t0

        candidates = JSON_OBJ.findall(raw)
        parsed = parse_jsons(raw)
        valid = [j for j in parsed if schema_ok(j, label_version)]

        n_candidates += len(candidates)
        n_parsed += len(parsed)
        n_valid += len(valid)
        n_steps_total += len(gt_steps)

        # Align by index: prediction i ↔ GT step i. Missing predictions count
        # as "no alignment" — they reduce field_total only for the aligned
        # subset, but DO count toward hazard_present FN (model failed to emit
        # a hazard call where one exists).
        n_aligned = min(len(valid), len(gt_steps))
        n_steps_aligned += n_aligned
        for i in range(n_aligned):
            gt = gt_steps[i][2]
            pred = valid[i]
            for k in ROBOT_WORKER_KEYS:
                gtv = gt.get(k)
                pv = pred.get(k)
                if gtv is not None and pv is not None:
                    field_total[k] += 1
                    if gtv == pv:
                        field_correct[k] += 1
                    update_class_cm(field_class_cm[k], field_classes[k], gtv, pv)

            # hazard_present binary metrics
            gt_hp = gt.get("hazard_present")
            pred_hp = pred.get("hazard_present")
            if gt_hp == "yes" and pred_hp == "yes":
                hp_tp += 1
            elif gt_hp == "no" and pred_hp == "yes":
                hp_fp += 1
            elif gt_hp == "yes" and pred_hp == "no":
                hp_fn += 1
            elif gt_hp == "no" and pred_hp == "no":
                hp_tn += 1

        # Per-step JSONL
        for i in range(len(gt_steps)):
            gt = gt_steps[i][2]
            pred = valid[i] if i < len(valid) else None
            step_f.write(json.dumps({
                "rec_idx": idx,
                "step_idx": i,
                "t_start": gt_steps[i][0],
                "t_end": gt_steps[i][1],
                "gt": gt,
                "pred": pred,
            }, ensure_ascii=False) + "\n")

        raw_f.write(json.dumps({
            "rec_idx": idx,
            "video": video_rel,
            "video_start": ws,
            "video_end": we,
            "raw": raw,
            "n_candidates": len(candidates),
            "n_parsed": len(parsed),
            "n_valid": len(valid),
            "gen_secs": round(gen_secs, 2),
        }, ensure_ascii=False) + "\n")
        raw_f.flush()
        step_f.flush()

        if idx % 5 == 0 or idx == n_records - 1:
            elapsed = time.time() - t_start
            rate = (idx + 1) / max(elapsed, 1e-3)
            eta = (n_records - idx - 1) / max(rate, 1e-3)
            print(f"[eval] {idx+1}/{n_records}  gen={gen_secs:.1f}s  "
                  f"cand={len(candidates)} parsed={len(parsed)} valid={len(valid)}  "
                  f"elapsed={elapsed:.0f}s ETA={eta:.0f}s")

    raw_f.close()
    step_f.close()

    # ── summary ──────────────────────────────────────────────────────────
    parse_rate = n_parsed / max(n_candidates, 1)
    schema_rate = n_valid / max(n_candidates, 1)
    valid_per_record = n_valid / max(n_records, 1)
    field_acc = {k: (field_correct[k] / field_total[k] if field_total[k] else None)
                 for k in ROBOT_WORKER_KEYS}
    field_macro_f1 = {k: macro_f1(field_class_cm[k]) for k in ROBOT_WORKER_KEYS}
    hp_precision = hp_tp / (hp_tp + hp_fp) if (hp_tp + hp_fp) else None
    hp_recall = hp_tp / (hp_tp + hp_fn) if (hp_tp + hp_fn) else None
    hp_f1 = (
        2 * hp_precision * hp_recall / (hp_precision + hp_recall)
        if hp_precision and hp_recall else 0.0
    )

    summary = {
        "experiment": args.variant,
        "label_version": label_version,
        "prompt_version": expected_prompt_letter,
        "model_type": "fine-tuned Qwen" if args.adapter else "pretrained base Qwen",
        "adapter_path": args.adapter or None,
        "base_model": args.base_model,
        "dataset_root": args.dataset_root,
        "split": "valid_s12w24_with_seeks.jsonl",
        "n_records": n_records,
        "n_steps_total": n_steps_total,
        "n_steps_aligned": n_steps_aligned,
        "n_candidates": n_candidates,
        "n_parsed": n_parsed,
        "n_valid": n_valid,
        "parse_rate": parse_rate,
        "schema_compliance_rate": schema_rate,
        "valid_jsons_per_record": valid_per_record,
        "expected_jsons_per_record": 48,
        "field_accuracy": field_acc,
        "field_macro_f1": field_macro_f1,
        "field_class_cm": field_class_cm,
        "hazard_present_binary": {
            "tp": hp_tp, "fp": hp_fp, "fn": hp_fn, "tn": hp_tn,
            "precision": hp_precision, "recall": hp_recall, "f1": hp_f1,
        },
        "elapsed_secs": round(time.time() - t_start, 1),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }
    with open(os.path.join(args.output_dir, "summary.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\n[eval] DONE — summary written to {args.output_dir}/summary.json")
    print(f"  schema_rate={schema_rate:.3f}  hp_f1={hp_f1:.3f}  field_acc={field_acc}")


if __name__ == "__main__":
    main()
