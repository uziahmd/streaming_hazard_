"""Multi-turn evaluator for the camera-specific forklift task.

Mirrors `eval_robot_experiments.py`: replay each 24 s record as 12 user /
assistant turns of 2 s video chunks (step2s cadence), matching how training
expands `text_stream` records. The forklift task differs only in the prompt resolver
and schema:

    {"forklift_count": int,
     "forklift_in_zone": bool,
     "moving_in_alarm_direction": bool,
     "alarm": bool}

Writes:
  raw_predictions.jsonl   one line per record
  step_predictions.jsonl  one line per 0.5 s step
  summary.json            schema rates, field accuracy/F1, alarm metrics
"""
import argparse
import json
import os
import re
import sys
import time
from datetime import datetime

import torch
from peft import PeftModel
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

# qwen_vl_utils env vars (VIDEO_MAX_PIXELS, FPS_MAX_FRAMES) are read at import
# time. Export them before launch so eval resize matches training.
from livecc_utils import _read_video_decord_plus, _spatial_resize_video  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from hazard_vlm.constants import build_forklift_prompt  # noqa: E402

TURN_DURATION_SEC = 2.0
FRAMES_PER_TURN = 3
WINDOW_SEC = 24.0
N_TURNS = int(WINDOW_SEC / TURN_DURATION_SEC)

JSON_OBJ = re.compile(r"\{[^{}]*\}")
FORKLIFT_KEYS = (
    "forklift_count",
    "forklift_in_zone",
    "moving_in_alarm_direction",
    "alarm",
)
FIELD_CLASSES = {
    "forklift_in_zone": {True, False},
    "moving_in_alarm_direction": {True, False},
    "alarm": {True, False},
}


def parse_jsons(text: str) -> list[dict]:
    out: list[dict] = []
    for m in JSON_OBJ.finditer(text):
        try:
            out.append(json.loads(m.group(0)))
        except json.JSONDecodeError:
            pass
    return out


def schema_ok(j: dict) -> bool:
    if set(j.keys()) != set(FORKLIFT_KEYS):
        return False
    type_ok = (
        isinstance(j["forklift_count"], int)
        and j["forklift_count"] >= 0
        and isinstance(j["forklift_in_zone"], bool)
        and isinstance(j["moving_in_alarm_direction"], bool)
        and isinstance(j["alarm"], bool)
    )
    if not type_ok:
        return False
    expected_alarm = (
        j["forklift_count"] > 0
        and j["forklift_in_zone"]
        and j["moving_in_alarm_direction"]
    )
    return j["alarm"] == expected_alarm


def f1_binary(tp: int, fp: int, fn: int) -> float:
    if tp == 0 and (fp + fn) == 0:
        return 1.0
    if tp == 0:
        return 0.0
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def macro_f1(per_class: dict[object, dict[str, int]]) -> float:
    f1s = [f1_binary(cm["tp"], cm["fp"], cm["fn"]) for cm in per_class.values()]
    return sum(f1s) / len(f1s) if f1s else 0.0


def update_class_cm(per_class: dict, classes: set, gt: object, pred: object) -> None:
    for cls in classes:
        cm = per_class.setdefault(cls, {"tp": 0, "fp": 0, "fn": 0, "tn": 0})
        if gt == cls and pred == cls:
            cm["tp"] += 1
        elif gt != cls and pred == cls:
            cm["fp"] += 1
        elif gt == cls and pred != cls:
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
    out: list[list] = []
    with open(jsonl_path) as f:
        for off in seeks:
            if max_records is not None and len(out) >= max_records:
                break
            f.seek(off)
            out.append(json.loads(f.readline()))
    return out


def load_clip(video_abs: str, ws: float, we: float) -> torch.Tensor:
    video_dict = {"video": video_abs, "video_start": ws, "video_end": we}
    clip, _, _ = _read_video_decord_plus(video_dict, return_pts=True, strict_fps=True)
    return _spatial_resize_video(clip)


def load_model(base_model: str, adapter: str):
    print(f"[{datetime.now().isoformat(timespec='seconds')}] Loading base model {base_model}")
    processor = AutoProcessor.from_pretrained(base_model, padding_side="right")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        base_model, torch_dtype=torch.float16, attn_implementation="sdpa", device_map="cuda"
    )
    if adapter:
        print(f"[{datetime.now().isoformat(timespec='seconds')}] Loading + merging adapter {adapter}")
        peft_model = PeftModel.from_pretrained(model, adapter, is_trainable=False)
        vision_dir = os.path.join(adapter, "vision")
        if os.path.isdir(vision_dir):
            print(f"[adapter] Loading second adapter 'vision' from {vision_dir}")
            peft_model.load_adapter(vision_dir, adapter_name="vision", is_trainable=False)
            peft_model.base_model.set_adapter(["default", "vision"])
        model = peft_model.merge_and_unload()
    model.eval()
    return processor, model


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_root", required=True,
                    help="Prepared forklift root containing valid_s12w24_with_seeks.jsonl + videos/")
    ap.add_argument("--split", default="valid_s12w24_with_seeks.jsonl",
                    help="JSONL split inside dataset_root.")
    ap.add_argument("--adapter", default="", help="PEFT adapter dir. Empty = base Qwen probe.")
    ap.add_argument("--base_model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--max_records", type=int, default=0, help="Debug cap. 0 = all.")
    ap.add_argument("--max_new_tokens", type=int, default=128,
                    help="Per-turn budget. Two compact JSONs + trailing text fit in ~128.")
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    split_path = os.path.join(args.dataset_root, args.split)
    assert os.path.isfile(split_path), f"missing {split_path}"

    max_records = args.max_records if args.max_records > 0 else None
    records = load_records(split_path, max_records)
    print(f"[eval] forklift split={args.split} n_records={len(records)} "
          f"adapter={'base' if not args.adapter else args.adapter}")

    processor, model = load_model(args.base_model, args.adapter)
    eot_token = processor.tokenizer.convert_tokens_to_ids("<|im_end|>")

    n_records = len(records)
    n_steps_total = n_steps_aligned = 0
    n_candidates = n_parsed = n_valid = 0
    field_correct = {k: 0 for k in FORKLIFT_KEYS}
    field_total = {k: 0 for k in FORKLIFT_KEYS}
    field_class_cm = {k: {} for k in FIELD_CLASSES}
    count_abs_error = 0
    count_total = 0
    alarm_tp = alarm_fp = alarm_tn = alarm_fn = 0

    raw_f = open(os.path.join(args.output_dir, "raw_predictions.jsonl"), "w")
    step_f = open(os.path.join(args.output_dir, "step_predictions.jsonl"), "w")

    t_start = time.time()
    for idx, rec in enumerate(records):
        user = rec[0]
        video_rel = user["content"][0]["video"]
        ws = float(user["content"][0]["video_start"])
        we = float(user["content"][0]["video_end"])
        video_abs = os.path.join(args.dataset_root, video_rel)
        prompt = build_forklift_prompt(video_rel)
        gt_stream = rec[1]["content"][0]["text_stream"]
        gt_steps = [(float(t0), float(t1), json.loads(s)) for (t0, t1, s) in gt_stream]

        clip = load_clip(video_abs, ws, we)
        if clip.shape[0] != N_TURNS * FRAMES_PER_TURN:
            print(f"[WARN] rec {idx} clip has {clip.shape[0]} frames, "
                  f"expected {N_TURNS * FRAMES_PER_TURN}; truncating")
            clip = clip[: N_TURNS * FRAMES_PER_TURN]
        n_turns_eff = clip.shape[0] // FRAMES_PER_TURN

        conversation: list[dict] = [{"role": "previous text", "content": prompt}]
        all_videos: list[torch.Tensor] = []
        per_turn_raws: list[str] = []
        rec_t0 = time.time()
        for ti in range(n_turns_eff):
            t_a = ws + ti * TURN_DURATION_SEC
            t_b = ws + (ti + 1) * TURN_DURATION_SEC
            chunk = clip[ti * FRAMES_PER_TURN : (ti + 1) * FRAMES_PER_TURN]
            conversation.append({
                "role": "user",
                "content": [
                    {"type": "text", "text": f"Time={t_a:.1f}-{t_b:.1f}s "},
                    {"type": "video", "video": chunk},
                ],
            })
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
        gen_secs = time.time() - rec_t0
        candidates = JSON_OBJ.findall(raw)
        parsed = parse_jsons(raw)
        valid = [j for j in parsed if schema_ok(j)]

        n_candidates += len(candidates)
        n_parsed += len(parsed)
        n_valid += len(valid)
        n_steps_total += len(gt_steps)
        n_aligned = min(len(valid), len(gt_steps))
        n_steps_aligned += n_aligned

        for i in range(n_aligned):
            gt = gt_steps[i][2]
            pred = valid[i]
            for k in FORKLIFT_KEYS:
                field_total[k] += 1
                if gt.get(k) == pred.get(k):
                    field_correct[k] += 1
            count_abs_error += abs(int(gt["forklift_count"]) - int(pred["forklift_count"]))
            count_total += 1
            for k, classes in FIELD_CLASSES.items():
                update_class_cm(field_class_cm[k], classes, gt.get(k), pred.get(k))

            gt_alarm = gt.get("alarm")
            pred_alarm = pred.get("alarm")
            if gt_alarm is True and pred_alarm is True:
                alarm_tp += 1
            elif gt_alarm is False and pred_alarm is True:
                alarm_fp += 1
            elif gt_alarm is True and pred_alarm is False:
                alarm_fn += 1
            elif gt_alarm is False and pred_alarm is False:
                alarm_tn += 1

        for i, gt_step in enumerate(gt_steps):
            step_f.write(json.dumps({
                "rec_idx": idx,
                "step_idx": i,
                "t_start": gt_step[0],
                "t_end": gt_step[1],
                "gt": gt_step[2],
                "pred": valid[i] if i < len(valid) else None,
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
            print(f"[eval] {idx+1}/{n_records} gen={gen_secs:.1f}s "
                  f"cand={len(candidates)} parsed={len(parsed)} valid={len(valid)} "
                  f"elapsed={elapsed:.0f}s ETA={eta:.0f}s")

    raw_f.close()
    step_f.close()

    parse_rate = n_parsed / max(n_candidates, 1)
    schema_rate = n_valid / max(n_candidates, 1)
    valid_per_record = n_valid / max(n_records, 1)
    field_accuracy = {
        k: field_correct[k] / field_total[k] if field_total[k] else None
        for k in FORKLIFT_KEYS
    }
    field_macro_f1 = {k: macro_f1(field_class_cm[k]) for k in FIELD_CLASSES}
    alarm_precision = alarm_tp / (alarm_tp + alarm_fp) if (alarm_tp + alarm_fp) else None
    alarm_recall = alarm_tp / (alarm_tp + alarm_fn) if (alarm_tp + alarm_fn) else None
    alarm_f1 = (
        2 * alarm_precision * alarm_recall / (alarm_precision + alarm_recall)
        if alarm_precision and alarm_recall else 0.0
    )

    summary = {
        "experiment": "forklift_zone_v1",
        "model_type": "fine-tuned Qwen" if args.adapter else "pretrained base Qwen",
        "adapter_path": args.adapter or None,
        "base_model": args.base_model,
        "dataset_root": args.dataset_root,
        "split": args.split,
        "n_records": n_records,
        "n_steps_total": n_steps_total,
        "n_steps_aligned": n_steps_aligned,
        "n_candidates": n_candidates,
        "n_parsed": n_parsed,
        "n_valid": n_valid,
        "parse_rate": parse_rate,
        "schema_compliance_rate": schema_rate,
        "valid_jsons_per_record": valid_per_record,
        "expected_jsons_per_record": N_TURNS,
        "field_accuracy": field_accuracy,
        "field_macro_f1": field_macro_f1,
        "field_class_cm": field_class_cm,
        "forklift_count_mae": count_abs_error / count_total if count_total else None,
        "alarm_binary": {
            "tp": alarm_tp,
            "fp": alarm_fp,
            "fn": alarm_fn,
            "tn": alarm_tn,
            "precision": alarm_precision,
            "recall": alarm_recall,
            "f1": alarm_f1,
        },
        "elapsed_secs": round(time.time() - t_start, 1),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }
    with open(os.path.join(args.output_dir, "summary.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\n[eval] DONE - summary written to {args.output_dir}/summary.json")
    print(f"  schema_rate={schema_rate:.3f} alarm_f1={alarm_f1:.3f} field_acc={field_accuracy}")


if __name__ == "__main__":
    main()
