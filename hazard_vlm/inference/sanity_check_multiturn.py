"""Phase 3 v2 sanity probe — faithful multi-turn replay of training format.

Why this exists: `sanity_check.py` does single-shot generate over a 24 s
window. Training does multi-turn streaming — `lmm_dataset.py::preprocess_
conversation_stream` rebuilds each user turn as `Time=X.0-Y.0s` + 1 s
video chunk, paired with an assistant turn whose text is exactly
`"\n <json> <json> ..."` (note the literal trailing ` ...` — that comes
from `phrase + ' ...'` on line 228 of lmm_dataset.py). So the model
trained to:
  - emit ~2 JSONs per assistant turn (one per 0.5 s decision @ 2 Hz)
  - end every assistant turn with ` ...`
  - read context as a rolling user/assistant ladder

Single-shot generate breaks all three. This probe mirrors training:
1 s chunks, one user turn per second, model generates one assistant turn
per second. The full conversation is rebuilt and re-encoded each turn
(O(N²) compute) — fine for sanity, NOT a streaming-throughput design.
Real streaming inference (KV-cache reuse + sliding window) is the
Phase 5 deliverable.

Run:
  VIDEO_MAX_PIXELS=2408448 FPS_MAX_FRAMES=480 \\
  python hazard_vlm/inference/sanity_check_multiturn.py \\
    --adapter <stage_2_ckpt> \\
    --video <held-out clip> \\
    --labels <gt json>
"""
import argparse
import json
import os
import re
import sys
from collections import Counter
from datetime import datetime

import torch
from peft import PeftModel
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

# qwen_vl_utils reads env vars at import time, so any caller that wants a
# specific VIDEO_MAX_PIXELS must set it BEFORE this module is imported.
# We re-export the patch so the spatial resize matches training.
from livecc_utils import _read_video_decord_plus, _spatial_resize_video  # noqa: E402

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


def compare_keys(label_version: str) -> tuple[str, ...]:
    if label_version:
        return ("hazard_present", "worker_in_workspace", "object_state", "hazard_label")
    return ("hp", "zr", "os", "hl")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--adapter", default="",
                    help="PEFT adapter path. Empty string = base-model probe (no adapter).")
    ap.add_argument("--video", required=True)
    ap.add_argument("--labels", default="")
    ap.add_argument("--robot_label_version", choices=("v1", "v2", "v3"), default="",
                    help="Use the fixed prompt/label mapping for relabeled robot experiments.")
    ap.add_argument("--video_start", type=float, default=0.0)
    ap.add_argument("--window_sec", type=float, default=24.0)
    ap.add_argument("--max_new_tokens", type=int, default=128,
                    help="Per-turn budget. ~30 tokens/JSON × 2 JSONs + ' ...' ~= 70.")
    args = ap.parse_args()
    prompt = ROBOT_PROMPT_COMPACT
    if args.robot_label_version:
        _, prompt = ROBOT_PROMPT_LABEL_EXPERIMENTS[args.robot_label_version]

    print(f"[{datetime.now().isoformat(timespec='seconds')}] Loading base model {args.base_model}")
    processor = AutoProcessor.from_pretrained(args.base_model, padding_side="right")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.base_model, torch_dtype=torch.float16, attn_implementation="sdpa", device_map="cuda"
    )
    if args.adapter:
        print(f"[{datetime.now().isoformat(timespec='seconds')}] Loading + merging adapter {args.adapter}")
        peft_model = PeftModel.from_pretrained(model, args.adapter, is_trainable=False)
        # Multi-adapter ckpt layout (Stage 2 v5+): the "vision" adapter is saved
        # under <ckpt>/vision/. Load it as a second adapter, activate both, then
        # merge_and_unload merges all active adapters into base weights.
        vision_dir = os.path.join(args.adapter, "vision")
        if os.path.isdir(vision_dir):
            print(f"[adapter] Loading second adapter 'vision' from {vision_dir}")
            peft_model.load_adapter(vision_dir, adapter_name="vision", is_trainable=False)
            peft_model.base_model.set_adapter(["default", "vision"])
        model = peft_model.merge_and_unload()
    else:
        print(f"[{datetime.now().isoformat(timespec='seconds')}] No adapter — probing base model directly (D1)")
    model.eval()

    # Load full clip the same way training does: _read_video_decord_plus
    # at strict_fps + _spatial_resize_video on the full clip (so per-frame
    # resolution matches training's, ~308×252 at VIDEO_MAX_PIXELS=2408448).
    video_end = args.video_start + args.window_sec
    video_dict = {"video": args.video, "video_start": args.video_start, "video_end": video_end}
    clip, _, _ = _read_video_decord_plus(video_dict, return_pts=True, strict_fps=True)
    clip = _spatial_resize_video(clip)
    print(f"[load] clip shape {tuple(clip.shape)} (expect [{int(args.window_sec)*2}, 3, ~252, ~308])")

    fps = 2  # streaming_fps_frames @ FPS=2 → 1 s per turn = 2 frames
    n_turns = int(args.window_sec)
    if clip.shape[0] != n_turns * fps:
        print(f"[WARN] clip has {clip.shape[0]} frames, expected {n_turns*fps}; truncating/padding")
        clip = clip[: n_turns * fps]
        n_turns = clip.shape[0] // fps

    # Conversation history — append (user, assistant) per turn.
    conversation = [{"role": "previous text", "content": prompt}]
    all_videos: list[torch.Tensor] = []  # mirrors video elements in conversation, in order
    per_turn = []  # (i, t_start, t_end, raw, parsed, valid)
    eot_token = processor.tokenizer.convert_tokens_to_ids("<|im_end|>")

    print(f"[loop] {n_turns} turns × 1 s, max_new_tokens/turn={args.max_new_tokens}")
    for i in range(n_turns):
        t0 = args.video_start + i
        t1 = args.video_start + i + 1
        chunk = clip[i * fps : (i + 1) * fps]  # [2, C, H, W]

        user_content = [
            {"type": "text", "text": f"Time={t0:.1f}-{t1:.1f}s "},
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
        gen = out[0, inputs.input_ids.shape[1] :]
        raw = processor.decode(gen, skip_special_tokens=True)

        parsed = parse_jsons(raw)
        valid = [j for j in parsed if schema_ok(j, args.robot_label_version)]
        per_turn.append((i, t0, t1, raw, parsed, valid))
        print(f"[turn {i:02d}] t={t0:5.1f}-{t1:5.1f}s  hp={'/'.join(hp(j) for j in valid):8}  raw={raw!r}")

        # Append assistant turn verbatim — training kept the literal ` ...`,
        # so we keep whatever the model emitted (incl. trailing ' ...').
        conversation.append({"role": "assistant", "content": [{"type": "text", "text": raw}]})

    # ───── aggregate ─────
    print("\n" + "=" * 60)
    all_valid = [j for (_, _, _, _, _, vs) in per_turn for j in vs]
    total_candidates = sum(len(JSON_OBJ.findall(r)) for (_, _, _, r, _, _) in per_turn)
    total_parsed = sum(len(p) for (_, _, _, _, p, _) in per_turn)
    hp_yes = sum(1 for j in all_valid if hp(j) == "yes")
    print(f"[summary] turns={n_turns}  candidates={total_candidates}  "
          f"parsed={total_parsed}  schema-valid={len(all_valid)}")
    print(f"[verdict] hp=yes {hp_yes}/{len(all_valid)} | hp=no {len(all_valid)-hp_yes}/{len(all_valid)}")

    if args.labels:
        n_video, dur, gt_fps = probe_video(args.video)
        with open(args.labels) as f:
            raw_labels = json.load(f)[:n_video]
        gt_dec = aggregate_2hz(raw_labels, dur, gt_fps, "robot", args.robot_label_version or None)
        gt_window = [d for d in gt_dec if args.video_start <= d["t"] < video_end]
        gt_hp_yes = sum(1 for d in gt_window if hp(d) == "yes")
        gt_no_worker = sum(
            1 for d in gt_window
            if d.get("zr") == "no_worker" or d.get("worker_in_workspace") == "no"
        )
        print(f"[gt]      hp=yes {gt_hp_yes}/{len(gt_window)} | "
              f"no_worker {gt_no_worker}/{len(gt_window)} | "
              f"window {args.video_start:.1f}-{video_end:.1f}s")

        n_cmp = min(len(all_valid), len(gt_window))
        if n_cmp:
            print("\n[field accuracy vs GT]")
            for key in compare_keys(args.robot_label_version):
                ok = sum(all_valid[i].get(key) == gt_window[i].get(key) for i in range(n_cmp))
                pairs = Counter((gt_window[i].get(key), all_valid[i].get(key)) for i in range(n_cmp))
                top = ", ".join(f"{g}->{p}:{c}" for (g, p), c in pairs.most_common(4))
                print(f"  {key}: {ok}/{n_cmp} ({100*ok/n_cmp:.1f}%) | {top}")
            if args.robot_label_version:
                combo_pairs = Counter(
                    (
                        (gt_window[i].get("worker_in_workspace"), gt_window[i].get("object_state"), gt_window[i].get("hazard_present")),
                        (all_valid[i].get("worker_in_workspace"), all_valid[i].get("object_state"), all_valid[i].get("hazard_present")),
                    )
                    for i in range(n_cmp)
                )
            else:
                combo_pairs = Counter(
                    (
                        (gt_window[i].get("zr"), gt_window[i].get("os"), gt_window[i].get("hp")),
                        (all_valid[i].get("zr"), all_valid[i].get("os"), all_valid[i].get("hp")),
                    )
                    for i in range(n_cmp)
                )
            top_combo = ", ".join(f"{g}->{p}:{c}" for (g, p), c in combo_pairs.most_common(4))
            combo_name = "combo(worker_in_workspace,object_state,hazard_present)" if args.robot_label_version else "combo(zr,os,hp)"
            print(f"  {combo_name}: {top_combo}")

        print("\n§9.2 acceptance:")
        parse_rate = len(all_valid) / max(total_candidates, 1)
        print(f"  [{'PASS' if parse_rate >= 0.99 else 'FAIL'}] schema-valid ≥ 99% — got {100*parse_rate:.1f}%")
        if gt_hp_yes >= 1:
            print(f"  [{'PASS' if hp_yes >= 1 else 'FAIL'}] ≥ 1 hp=yes inside known hazard run — got {hp_yes}")
        if gt_window and gt_no_worker / len(gt_window) >= 0.5:
            no_w_pred = sum(
                1 for j in all_valid
                if j.get("zr") == "no_worker" or j.get("worker_in_workspace") == "no"
            )
            no_w_rate = no_w_pred / max(len(all_valid), 1)
            print(f"  [{'PASS' if no_w_rate >= 0.5 else 'FAIL'}] zr=no_worker on no-worker frames — "
                  f"got {100*no_w_rate:.1f}% pred vs {100*gt_no_worker/len(gt_window):.1f}% GT")
        # 0%-hazard clip extra check
        if gt_hp_yes == 0:
            hp_no_rate = (len(all_valid) - hp_yes) / max(len(all_valid), 1)
            print(f"  [{'PASS' if hp_no_rate >= 0.95 else 'FAIL'}] hp=no on 0%-hazard clip ≥ 95% — got {100*hp_no_rate:.1f}%")


if __name__ == "__main__":
    main()
