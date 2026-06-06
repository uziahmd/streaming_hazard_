"""Phase 3 sanity check (§9): does the Stage 2 LoRA adapter produce
schema-valid JSON on a held-out clip?

Single-shot generate on a 24 s window matching the Stage 1 training
format. Streaming-VLM's chunk-by-chunk inference requires
flash_attn_varlen_func in the vision tower, which V100 lacks; the full
streaming behavior is validated in Phase 5.
"""
import argparse
import json
import os
import re
import sys
from datetime import datetime

import torch
from peft import PeftModel
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from hazard_vlm.constants import ROBOT_PROMPT_COMPACT, ROBOT_PROMPT_LABEL_EXPERIMENTS  # noqa: E402
from hazard_vlm.data.prepare_hazard_dataset import aggregate_2hz, probe_video  # noqa: E402

JSON_OBJ = re.compile(r"\{[^{}]*\}")
ROBOT_KEYS = {"hl", "hp", "zr", "os"}
ROBOT_WORKER_KEYS = {"hazard_label", "hazard_present", "worker_in_workspace", "object_state"}


def parse_jsons(text: str) -> list[dict]:
    out = []
    for m in JSON_OBJ.finditer(text):
        try:
            out.append(json.loads(m.group(0)))
        except json.JSONDecodeError:
            pass
    return out


def schema_ok(j: dict, label_version: str = "") -> bool:
    if label_version:
        states = {"active", "inactive"} if label_version == "v3" else {"stationary", "moving"}
        return (
            set(j.keys()) == ROBOT_WORKER_KEYS
            and j["hazard_present"] in {"yes", "no"}
            and j["worker_in_workspace"] in {"yes", "no"}
            and j["object_state"] in states
            and j["hazard_label"] in {"unsafe_machine_proximity", "no_hazard"}
        )
    return (
        set(j.keys()) == ROBOT_KEYS
        and j["hp"] in {"yes", "no"}
        and j["zr"] in {"outside", "inside", "no_worker"}
        and j["os"] in {"stationary", "moving"}
        and j["hl"] in {"unsafe_machine_proximity", "no_hazard"}
    )


def hp(j: dict) -> str:
    return j.get("hp", j.get("hazard_present", "?"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--adapter", required=True, help="Path to Stage 2 PEFT adapter checkpoint dir")
    ap.add_argument("--video", required=True, help="Path to held-out mp4")
    ap.add_argument("--labels", default="", help="Optional path to label JSON for GT comparison")
    ap.add_argument("--robot_label_version", choices=("v1", "v2", "v3"), default="",
                    help="Use the fixed prompt/label mapping for relabeled robot experiments.")
    ap.add_argument("--video_start", type=float, default=0.0)
    ap.add_argument("--window_sec", type=float, default=24.0)
    ap.add_argument("--max_new_tokens", type=int, default=2048)
    args = ap.parse_args()
    prompt = ROBOT_PROMPT_COMPACT
    if args.robot_label_version:
        _, prompt = ROBOT_PROMPT_LABEL_EXPERIMENTS[args.robot_label_version]

    print(f"[{datetime.now().isoformat(timespec='seconds')}] Loading base model {args.base_model}")
    processor = AutoProcessor.from_pretrained(args.base_model, padding_side="right")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.base_model, torch_dtype=torch.float16, attn_implementation="sdpa", device_map="cuda"
    )

    print(f"[{datetime.now().isoformat(timespec='seconds')}] Loading + merging adapter {args.adapter}")
    model = PeftModel.from_pretrained(model, args.adapter, is_trainable=False)
    model = model.merge_and_unload()
    model.eval()

    # Training format after the 2026-04-27 #2 fix:
    # - "previous text" role holds ROBOT_PROMPT_COMPACT (set in prepare_hazard_dataset.py
    #   via _rec's "previous" key, hoisted by lmm_dataset.py::getitem)
    # - user role is just `Time=X.Y-Z.Ws` + video chunk
    video_end = args.video_start + args.window_sec
    messages = [
        {"role": "previous text", "content": prompt},
        {"role": "user", "content": [
            {"type": "text", "text": f"Time={args.video_start:.1f}-{video_end:.1f}s"},
            {"type": "video", "video": args.video,
             "video_start": args.video_start, "video_end": video_end},
        ]},
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    _, videos = process_vision_info(messages)
    inputs = processor(text=[text], videos=videos, return_tensors="pt", padding=True).to("cuda")

    print(f"[{datetime.now().isoformat(timespec='seconds')}] Generating ({args.window_sec:.1f}s clip @ {args.video_start:.1f}s offset)…")
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            pad_token_id=151645,
        )
    gen = out[0, inputs.input_ids.shape[1]:]
    raw = processor.decode(gen, skip_special_tokens=True)

    print("\n" + "=" * 60)
    print("RAW MODEL OUTPUT")
    print("=" * 60)
    print(raw)
    print("=" * 60)

    candidates = JSON_OBJ.findall(raw)
    parsed = parse_jsons(raw)
    valid = [j for j in parsed if schema_ok(j, args.robot_label_version)]
    print(f"\n[parse] {len(candidates)} brace-bounded candidates, "
          f"{len(parsed)} parsed OK ({100*len(parsed)/max(len(candidates),1):.1f}%), "
          f"{len(valid)} schema-valid ({100*len(valid)/max(len(candidates),1):.1f}%)")

    hp_yes = sum(1 for j in valid if hp(j) == "yes")
    print(f"[verdict] hp=yes  {hp_yes}/{len(valid)} | "
          f"hp=no  {len(valid)-hp_yes}/{len(valid)}")

    if args.labels:
        n_video, dur, fps = probe_video(args.video)
        with open(args.labels) as f:
            raw_labels = json.load(f)[:n_video]
        gt_dec = aggregate_2hz(raw_labels, dur, fps, "robot", args.robot_label_version or None)
        gt_window = [d for d in gt_dec if args.video_start <= d["t"] < video_end]
        gt_hp_yes = sum(1 for d in gt_window if hp(d) == "yes")
        gt_no_worker = sum(
            1 for d in gt_window
            if d.get("zr") == "no_worker" or d.get("worker_in_workspace") == "no"
        )
        print(f"[gt]      hp=yes  {gt_hp_yes}/{len(gt_window)} | "
              f"no_worker {gt_no_worker}/{len(gt_window)} | "
              f"window {args.video_start:.1f}–{video_end:.1f}s")

        print("\n§9.2 acceptance:")
        parse_rate = len(valid) / max(len(candidates), 1)
        print(f"  [{'PASS' if parse_rate >= 0.99 else 'FAIL'}] schema-valid ≥ 99% — got {100*parse_rate:.1f}%")
        if gt_hp_yes >= 1:
            hit = hp_yes >= 1
            print(f"  [{'PASS' if hit else 'FAIL'}] ≥ 1 hp=yes inside known hazard run — got {hp_yes}")
        if gt_window and gt_no_worker / len(gt_window) >= 0.5:
            no_w_pred = sum(
                1 for j in valid
                if j.get("zr") == "no_worker" or j.get("worker_in_workspace") == "no"
            )
            no_w_rate = no_w_pred / max(len(valid), 1)
            print(f"  [{'PASS' if no_w_rate >= 0.5 else 'FAIL'}] zr=no_worker on no-worker frames — got {100*no_w_rate:.1f}% pred vs {100*gt_no_worker/len(gt_window):.1f}% GT")


if __name__ == "__main__":
    main()
