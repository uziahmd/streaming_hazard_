#!/usr/bin/env python3
"""Phase 1: prepare hazard SFT dataset for StreamingVLM (§7).

Label→video alignment is done by FRAME INDEX (label[i] describes source-video
frame i), with the mapping index→seconds driven by the video's true FPS from
`probe_video`. Filename S/E timestamps are NOT used for matching — they are
unreliable in this dataset — and only kept for a mismatch diagnostic."""
import argparse, json, os, random, re, shutil, subprocess
from collections import Counter
from datetime import datetime
from typing import Any
from hazard_vlm.constants import (
    ROBOT_PROMPT_COMPACT,
    ROBOT_PROMPT_LABEL_EXPERIMENTS,
    build_forklift_prompt,
    detect_forklift_camera_id,
)

STEP = 2.0

def get_camera_id(stem: str) -> str:
    """Return a stable camera/batch id from canonical or raw robot filenames."""
    parts = stem.split("_")
    if len(parts) >= 3 and parts[0] in {"fork", "robot"}:
        return parts[1]
    m = re.search(r"_S\d{14}_E\d{14}", stem)
    if m:
        return stem[:m.start()].strip()
    for suffix in (".mp4의 사본", "의 사본"):
        if stem.endswith(suffix):
            return stem[: -len(suffix)].strip()
    return parts[1] if len(parts) > 1 else stem

def _forklift_decision_from_legacy(zr: str, os_: str, od: str) -> dict:
    in_zone = zr == "inside"
    alarm_direction = in_zone and os_ == "moving" and od == "towards"
    count = 0 if zr == "no_forklift" or os_ == "no_forklift" else 1
    return {
        "forklift_count": count,
        "forklift_in_zone": in_zone,
        "moving_in_alarm_direction": alarm_direction,
        "alarm": count > 0 and in_zone and alarm_direction,
    }

def parse_clip_duration(stem: str) -> float:
    """Filename-declared duration. Advisory only — not used for label matching.
    Returns nan if the stem has no _S<14>_E<14> pair (orphan / non-canonical name)."""
    m = re.search(r"_S(\d{14})_E(\d{14})", stem)
    if not m: return float("nan")
    t0 = datetime.strptime(m.group(1), "%Y%m%d%H%M%S")
    t1 = datetime.strptime(m.group(2), "%Y%m%d%H%M%S")
    return (t1 - t0).total_seconds()

def probe_video(path: str) -> tuple[int, float, float]:
    """Return (n_frames, duration_s, fps) probed from the actual video stream.
    Tries ffprobe, then PyAV. These are the source of truth for frame-index →
    video-time mapping; filename S/E timestamps are ignored."""
    if shutil.which("ffprobe"):
        r = subprocess.run(
            ["ffprobe","-v","error","-select_streams","v:0",
             "-show_entries","stream=nb_frames,duration,avg_frame_rate",
             "-of","json", path],
            check=True, capture_output=True, text=True)
        s = json.loads(r.stdout)["streams"][0]
        dur = float(s["duration"])
        num, den = s["avg_frame_rate"].split("/")
        fps = float(num)/float(den) if float(den) else 0.0
        n_meta = s.get("nb_frames")
        if n_meta and n_meta != "N/A":
            n = int(n_meta)
            return n, dur, fps or n / dur
        r = subprocess.run(
            ["ffprobe","-v","error","-select_streams","v:0","-count_frames",
             "-show_entries","stream=nb_read_frames,duration,avg_frame_rate",
             "-of","json", path],
            check=True, capture_output=True, text=True)
        s = json.loads(r.stdout)["streams"][0]
        n = int(s["nb_read_frames"])
        return n, dur, fps or n / dur
    try:
        import av  # type: ignore
    except ImportError as e:
        raise RuntimeError(
            "probe_video needs either `ffprobe` on PATH or PyAV installed "
            "(`pip install av`). Filename durations are not trusted.") from e
    with av.open(path) as c:
        st = c.streams.video[0]
        fps = float(st.average_rate)
        n = st.frames or sum(1 for _ in c.decode(video=0))
        dur = float(st.duration * st.time_base) if st.duration else n / fps
    return n, dur, fps

def load_labels(path: str) -> list[dict]:
    with open(path) as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise RuntimeError(
            f"{path} is not a per-frame label list. For versioned robot labels, "
            "use the *_vN.json exports, not *.label_session_vN.json metadata."
        )
    return data

_OS = {"moving": 0, "active": 0, "stationary": 1, "inactive": 1,
       "no_forklift": 2, "no_worker": 3}
_ZR = {"inside": 0, "outside": 1, "no_forklift": 2, "no_worker": 3}
_OD = {"towards": 0, "away": 1, "none": 2}
_WIW = {"yes": 0, "no": 1}

def _modal(vals: list[str], pri: dict[str, int]) -> str:
    if not vals: return min(pri, key=pri.get)
    mc = max(Counter(vals).values())
    tied = [v for v, c in Counter(vals).items() if c == mc]
    return min(tied, key=lambda v: pri.get(v, 99))

def _modal_int(vals: list[int]) -> int:
    if not vals:
        return 0
    mc = max(Counter(vals).values())
    tied = [v for v, c in Counter(vals).items() if c == mc]
    return max(tied)

def _modal_bool(vals: list[bool]) -> bool:
    if not vals:
        return False
    true_count = sum(vals)
    false_count = len(vals) - true_count
    return true_count >= false_count

def _forklift_alarm_direction_metric(w: dict) -> bool:
    return bool(w.get("moving_in_alarm_direction", False))

def _robot_active_state(os_: str, label_version: str | None) -> str:
    if label_version == "v3" or os_ in {"active", "inactive"}:
        return "active"
    return "moving"

def aggregate_2hz(labels: list[dict], dur: float, fps: float, task: str,
                  robot_label_version: str | None = None) -> list[dict]:
    """Bucket per-frame labels into 0.5 s decision windows using FRAME INDEX.
    label[i] ↔ source-video frame i, which sits at time i/fps seconds.
    `fps` and `dur` must come from `probe_video` (filename is untrusted)."""
    n = len(labels)
    out: list[dict] = []
    t = 0.0
    while t < dur - 1e-9:
        # decision window centered at t → frame-index range [f_lo, f_hi)
        f_lo, f_hi = (t - STEP/2) * fps, (t + STEP/2) * fps
        W = [labels[i]["metrics"] for i in range(n) if f_lo <= i < f_hi]
        if not W:
            W = [labels[min(n-1, max(0, round(t * fps)))]["metrics"]]
        if task == "forklift" and (
            any("alarm" in w for w in W) or not any("Object State" in w for w in W)
        ):
            count = _modal_int([int(w.get("forklift_count", 0)) for w in W])
            in_zone = _modal_bool([bool(w.get("forklift_in_zone", False)) for w in W])
            alarm_direction = _modal_bool([_forklift_alarm_direction_metric(w) for w in W])
            out.append({
                "t": round(t, 3),
                "forklift_count": count,
                "forklift_in_zone": in_zone,
                "moving_in_alarm_direction": alarm_direction,
                "alarm": count > 0 and in_zone and alarm_direction,
            })
            t = round(t + STEP, 3)
            continue
        os_ = _modal([w["Object State"] for w in W], _OS)
        if task == "forklift":
            zr = _modal([w["Danger Zone Relation"] for w in W], _ZR)
            od = _modal([w["Object Direction"] for w in W], _OD)
            out.append({"t": round(t,3), **_forklift_decision_from_legacy(zr, os_, od)})
        else:
            if any("Worker In Workspace" in w for w in W):
                # 30%-threshold majority for binary fields. Strict >50% modal
                # buries short events in wide bins; >30% support is enough to
                # call the bin positive. hp is then derived from (wiw, os) so
                # every bin satisfies the prompt's hazard rule.
                THRESH = 0.30
                nW = max(len(W), 1)
                wiw_yes_frac = sum(1 for w in W if w.get("Worker In Workspace") == "yes") / nW
                wiw = "yes" if wiw_yes_frac > THRESH else "no"
                active_state = _robot_active_state(W[0]["Object State"], robot_label_version)
                inactive_state = "stationary" if active_state == "moving" else "inactive"
                os_active_frac = sum(1 for w in W if w["Object State"] == active_state) / nW
                os_ = active_state if os_active_frac > THRESH else inactive_state
                hp = "yes" if (wiw == "yes" and os_ == active_state) else "no"
                out.append({"t": round(t,3), "object_state": os_,
                            "worker_in_workspace": wiw, "hazard_present": hp,
                            "hazard_label": "unsafe_machine_proximity" if hp=="yes" else "no_hazard"})
                t = round(t + STEP, 3)
                continue
            zr  = _modal([w["Danger Zone Relation"] for w in W], _ZR)
            hp = "yes" if zr=="inside" and os_=="moving" else "no"
            out.append({"t": round(t,3), "os": os_, "zr": zr, "hp": hp,
                        "hl": "unsafe_machine_proximity" if hp=="yes" else "no_hazard"})
        t = round(t + STEP, 3)
    return out

def _step_json(d: dict, task: str) -> str:
    if task == "robot" and "worker_in_workspace" in d:
        keys = ["hazard_label", "hazard_present", "worker_in_workspace", "object_state"]
    elif task == "forklift" and "alarm" in d:
        keys = ["forklift_count", "forklift_in_zone", "moving_in_alarm_direction", "alarm"]
    else:
        keys = ["hl","hp","zr","os"] + (["od"] if task=="forklift" else [])
    return json.dumps({k: d[k] for k in keys}, separators=(",",":"))

def _hp(d: dict) -> str:
    if "alarm" in d:
        return "yes" if d["alarm"] else "no"
    return d.get("hp", d.get("hazard_present", "no"))

def _os(d: dict) -> str:
    return d.get("os", d.get("object_state", ""))

def _zone(d: dict) -> str:
    return d.get("zr", d.get("worker_in_workspace", ""))

def _inside_worker(d: dict) -> bool:
    return d.get("zr") == "inside" or d.get("worker_in_workspace") == "yes"

def _no_target(d: dict, task: str) -> bool:
    if task == "forklift":
        if "forklift_count" in d:
            return d["forklift_count"] == 0
        return d.get("zr") == "no_forklift" or d.get("os") == "no_forklift"
    if "zr" in d:
        return d.get("zr") == "no_worker"
    return False

def build_text_stream(decisions: list[dict], ws: float, we: float, task: str) -> list:
    return [[d["t"], round(d["t"]+STEP,3), _step_json(d, task)]
            for d in decisions if d["t"] >= ws-1e-9 and d["t"]+STEP <= we+1e-9]

def _rec(vr: str, ws: float, we: float, task: str, prompt: str, ts: list) -> list:
    # `previous` is consumed by streaming_vlm/data/lmm_dataset.py::getitem:
    # it is hoisted into a top-level "previous text" role that apply_chat_template
    # renders as a context block before all user/assistant turns. The streaming
    # preprocessor's destructure (user_video_dict, user_query_dict = user_content)
    # otherwise silently DROPS the text element, so this is the only path that
    # gets the task instructions in front of the model during training.
    return [
        {"role":"user","content":[
            {"type":"video","video":vr,"video_start":ws,"video_end":we,"previous":prompt},
            {"type":"text","text":prompt,"category":task}]},
        {"role":"assistant","content":[{"type":"text_stream","text_stream":ts}]},
    ]

def stage1_chunks(vr: str, dec: list[dict], dur: float,
                  task: str, prompt: str, win: float, stride: float) -> list[list]:
    """Fixed W-second windows at stride O (§6.5). Partial tails are dropped:
    'fixed windows, W=24 s, stride O=12 s' is read as strict fixed length."""
    out: list[list] = []
    ws = 0.0
    while ws + win <= dur + 1e-9:
        we = ws + win
        ts = build_text_stream(dec, ws, we, task)
        if ts: out.append(_rec(vr, ws, we, task, prompt, ts))
        ws = round(ws + stride, 3)
    return out

def stage2_chunks(vr: str, dec: list[dict], dur: float,
                  task: str, prompt: str) -> list[list]:
    out: list[list] = []
    emitted: set[tuple[float, float]] = set()
    n = len(dec)
    # probed dur may be off the 2 s grid (e.g. 1168.529 s); floor it so
    # chunk edges that hit the video end stay grid-aligned with decision steps.
    dur_grid = int(dur / 2) * 2

    def emit(ws: float, we: float) -> None:
        key = (round(ws, 3), round(we, 3))
        if key in emitted:
            return
        ts = build_text_stream(dec, ws, we, task)
        if ts:
            out.append(_rec(vr, ws, we, task, prompt, ts))
            emitted.add(key)

    def clamp(ws: float, we: float) -> tuple[float, float]:
        ws, we = round(ws / 2) * 2, round(we / 2) * 2
        if we - ws > 32: we = ws + 32
        if we - ws < 16:
            m = round(((ws + we) / 2) / 2) * 2
            ws = max(0., m - 8); we = min(dur_grid, ws + 16); ws = max(0., we - 16)
        return max(0., ws), min(dur_grid, we)

    def emit_event(ws: float, we: float) -> None:
        # Window is sized randomly in [16, 32]s and the event is placed at a
        # random position within it. Without randomization the prep packs short
        # events centered or anchored at the window end, which teaches the model
        # to commit by step 8 and use turn index as a hazard predictor (see
        # ROBOT_PROMPT_LABEL_EXPERIMENTS post-mortem 2026-05-04). Long runs
        # (>32s) still emit two overlapping 32s chunks anchored at the start
        # and end of the event so peak seq-len stays in Stage 1's proven regime.
        ws, we = round(ws / 2) * 2, round(we / 2) * 2
        span = we - ws
        if span > 32:
            # Two 32s windows whose anchors are shifted by a random offset in
            # [0, (span-32)/2] from the event's start/end respectively. Without
            # this jitter the model learns "events always start at step 8 of
            # window-A and always end at step 55 of window-B" — re-creating the
            # same position bias the random branch below was meant to break.
            half_slack = (span - 32) / 2
            o1 = round(random.uniform(0., half_slack) / 2) * 2
            o2 = round(random.uniform(0., half_slack) / 2) * 2
            a_start = max(0., ws + o1); a_end = min(dur_grid, a_start + 32)
            b_end   = min(dur_grid, we - o2); b_start = max(0., b_end - 32)
            emit(round(a_start/2)*2, round(a_end/2)*2)
            if b_start > a_start:
                emit(round(b_start/2)*2, round(b_end/2)*2)
            return

        # Window length: random in [max(16, span), 32]. Quantize to 2s grid.
        min_win = max(16.0, span)
        win_len = round(random.uniform(min_win, 32.0) / 2) * 2
        # Random pre-event padding so event placement within the window varies.
        max_pre = win_len - span
        pre_pad = round(random.uniform(0., max_pre) / 2) * 2
        win_start = ws - pre_pad
        # Clamp to video bounds, preserving win_len where possible.
        if win_start < 0:
            win_start = 0.
        win_end = win_start + win_len
        if win_end > dur_grid:
            win_end = dur_grid
            win_start = max(0., dur_grid - win_len)
        win_start = round(win_start / 2) * 2
        win_end   = round(win_end   / 2) * 2
        emit(win_start, win_end)

    # hazard runs ±4 s
    i = 0
    while i < n:
        if _hp(dec[i]) == "yes":
            j = i
            while j < n and _hp(dec[j]) == "yes": j += 1
            emit_event(max(0., dec[i]["t"]-4), min(dur, dec[j-1]["t"]+STEP+4))
            i = j
        else: i += 1

    # transition 16 s windows outside hazard runs
    yts = {d["t"] for d in dec if _hp(d)=="yes"}
    for i in range(1, n):
        p, c = dec[i-1], dec[i]
        if task == "forklift" and "alarm" in c:
            keys = ("forklift_count", "forklift_in_zone", "moving_in_alarm_direction", "alarm")
            chg = any(c.get(k) != p.get(k) for k in keys)
        else:
            chg = _os(c)!=_os(p) or _zone(c)!=_zone(p)
            if task=="forklift": chg = chg or c.get("od")!=p.get("od")
        if chg and c["t"] not in yts and p["t"] not in yts:
            emit(*clamp(max(0., c["t"]-8), min(dur, c["t"]+8)))

    def collect_runs(pred) -> list[tuple[float, float]]:
        runs: list[tuple[float, float]] = []
        i = 0
        while i < n:
            if pred(dec[i]):
                j = i
                while j < n and pred(dec[j]):
                    j += 1
                if j - i >= 4:
                    runs.append((dec[i]["t"], dec[j-1]["t"] + STEP))
                i = j
            else:
                i += 1
        return runs

    def emit_refreshers(runs: list[tuple[float, float]], limit: int) -> None:
        candidates: list[tuple[float, float]] = []
        for rs, re_ in runs:
            span = re_ - rs
            candidates.append((rs, min(re_, rs + min(24., span))))
            if span > 24:
                candidates.append((max(rs, re_ - 24.), re_))
            if span > 48:
                mid = rs + (span - 24.) / 2
                candidates.append((mid, min(re_, mid + 24.)))
        random.shuffle(candidates)
        for rs, re_ in candidates[:limit]:
            emit(*clamp(rs, min(dur, re_)))

    # Hard-negative refreshers for the robot failure mode observed on
    # 2026-04-28: worker inside the guarded workspace while the machine is
    # stationary. Without explicit sampling, Stage 2 is dominated by moving
    # states and the model learns "inside worker => hazard".
    if task == "robot":
        hard_neg = collect_runs(
            lambda d: _hp(d) == "no" and _inside_worker(d) and _os(d) in {"stationary", "inactive"}
        )
        emit_refreshers(hard_neg, limit=4)

    # pure-negative refreshers: up to 2 per clip
    nk = "no_forklift" if task=="forklift" else "no_worker"
    neg = collect_runs(lambda d: _hp(d)=="no" and not _no_target(d, task)
                       and _os(d)!=nk)
    random.shuffle(neg)
    for rs, re_ in neg[:2]:
        emit(*clamp(rs, min(dur, rs + min(24., re_ - rs))))
    if task == "forklift":
        pos_chunks = [
            r for r in out
            if any(_hp(json.loads(i[2])) == "yes" for i in r[1]["content"][0]["text_stream"])
        ]
        neg_chunks = [r for r in out if r not in pos_chunks]
        max_neg = int(len(pos_chunks) * 1.5)
        if pos_chunks and len(neg_chunks) > max_neg:
            random.shuffle(neg_chunks)
            out = pos_chunks + neg_chunks[:max_neg]
            out.sort(key=lambda r: (r[0]["content"][0]["video"], r[0]["content"][0]["video_start"]))
    return out

def find_label_path(root: str, stem: str, task: str,
                    robot_label_version: str | None) -> str:
    if task == "robot" and robot_label_version:
        preferred = os.path.join(root, f"{stem}_{robot_label_version}.json")
        if os.path.isfile(preferred):
            return preferred
        legacy = os.path.join(root, stem + ".json")
        if os.path.isfile(legacy):
            return legacy
        return preferred
    return os.path.join(root, stem + ".json")

def _norm_camera(cam: str) -> str:
    return re.sub(r"\s+", "", cam)

def write_jsonl(records: list[list], path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    seeks: list[int] = []
    with open(path, "w") as f:
        for rec in records:
            seeks.append(f.tell()); f.write(json.dumps(rec)+"\n")
        f.write(json.dumps(seeks)+"\n")
    # Sidecar seek file required by upstream streaming_vlm/data/lmm_dataset.py
    # (it opens `<stem>_seeks.jsonl` directly rather than reading the trailing line).
    stem = os.path.basename(path).replace("_with_seeks","").rsplit(".jsonl",1)[0]
    sp = os.path.join(os.path.dirname(path) or ".", f"{stem}_seeks.jsonl")
    with open(sp, "w") as f: json.dump(seeks, f); f.write("\n")

def cap_forklift_stage2_negatives(records: list[list], target_ratio: float = 0.4) -> list[list]:
    forklift = [r for r in records if r[0]["content"][1]["category"] == "forklift"]
    other = [r for r in records if r[0]["content"][1]["category"] != "forklift"]
    pos = [
        r for r in forklift
        if any(_hp(json.loads(i[2])) == "yes" for i in r[1]["content"][0]["text_stream"])
    ]
    neg = [r for r in forklift if r not in pos]
    if not pos:
        return records
    max_neg = int(len(pos) * (1 - target_ratio) / target_ratio)
    if len(neg) <= max_neg:
        return records
    random.shuffle(neg)
    capped = other + pos + neg[:max_neg]
    capped.sort(key=lambda r: (
        r[0]["content"][1]["category"],
        r[0]["content"][0]["video"],
        r[0]["content"][0]["video_start"],
    ))
    return capped

def make_symlink(src: str, root: str, task: str) -> str:
    d = os.path.join(root, "videos", task); os.makedirs(d, exist_ok=True)
    name = os.path.basename(src); dst = os.path.join(d, name)
    if not os.path.lexists(dst): os.symlink(os.path.abspath(src), dst)
    return f"videos/{task}/{name}"

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_root",  default="./data")
    ap.add_argument("--output_root", default="./Hazard-Stream-Train")
    ap.add_argument("--val_cameras", nargs="*", default=None)
    ap.add_argument("--tasks",       nargs="*", default=None,
                    help="Restrict processing to these task names. Default: both.")
    ap.add_argument("--fps",         type=float, default=2.0)
    ap.add_argument("--window_sec",  type=float, default=24.0)
    ap.add_argument("--stride_sec",  type=float, default=12.0)
    ap.add_argument("--seed",        type=int,   default=42)
    ap.add_argument("--robot_label_version", choices=("v1","v2","v3"), default=None,
                    help="Use robot *_vN.json labels. v1/v2 map to Prompt A; v3 maps to Prompt B.")
    ap.add_argument("--robot_prompt_version", choices=("A","B"), default=None,
                    help="Optional explicit check for the fixed prompt version paired with robot_label_version.")
    ap.add_argument("--include_val_cameras_in_train", action="store_true",
                    help="Also include validation-camera clips in train JSONLs. Use only when intentional.")
    ap.add_argument("--val_clip_stems", nargs="*", default=None,
                    help="Per-clip validation hold-out: clip stems (mp4 basename without .mp4) "
                         "to treat as validation, in addition to any --val_cameras matches. "
                         "Use for IID per-camera splits when entire-camera hold-out is too coarse.")
    args = ap.parse_args(); random.seed(args.seed)
    robot_prompt_version = None
    robot_prompt = ROBOT_PROMPT_COMPACT
    if args.robot_label_version:
        robot_prompt_version, robot_prompt = ROBOT_PROMPT_LABEL_EXPERIMENTS[args.robot_label_version]
        if args.robot_prompt_version and args.robot_prompt_version != robot_prompt_version:
            raise RuntimeError(
                f"{args.robot_label_version} labels must use Prompt Version {robot_prompt_version}, "
                f"not {args.robot_prompt_version}."
            )
    prompts = {"robot": robot_prompt}
    t1: list[list]=[]; v1: list[list]=[]; t2: list[list]=[]; v2: list[list]=[]
    clips: list[dict[str,Any]] = []
    val_cams: set[str] = set(args.val_cameras or [])
    val_cams_norm: set[str] = {_norm_camera(c) for c in val_cams}
    val_clip_stems: set[str] = set(args.val_clip_stems or [])
    tasks_to_run = tuple(args.tasks) if args.tasks else ("forklift","robot")
    for task in tasks_to_run:
        td = os.path.join(args.input_root, task)
        if not os.path.isdir(td): continue
        for fname in sorted(os.listdir(td)):
            if not fname.endswith(".mp4"): continue
            stem = fname[:-4]; cam = get_camera_id(stem)
            if task == "forklift":
                cam = detect_forklift_camera_id(fname)
                prompt = build_forklift_prompt(fname)
            else:
                prompt = prompts[task]
            jp = find_label_path(td, stem, task, args.robot_label_version)
            if not os.path.isfile(jp): print(f"  WARNING: no label for {fname}"); continue
            vp             = os.path.join(td, fname)
            n_video, dur, fps = probe_video(vp)
            labels_raw     = load_labels(jp)
            dur_filename   = parse_clip_duration(stem)
            n_labels_raw   = len(labels_raw)
            # Enforce the label[i] ↔ frame i invariant. Extras past the video
            # end are dropped; missing labels for real frames is an error.
            if n_labels_raw > n_video:
                print(f"  WARNING: {stem}: {n_labels_raw} labels but only {n_video} "
                      f"video frames — truncating {n_labels_raw - n_video} tail label(s)")
                labels = labels_raw[:n_video]
            elif n_labels_raw < n_video:
                raise RuntimeError(
                    f"{stem}: only {n_labels_raw} labels for {n_video} video frames; "
                    "cannot align by frame index. Re-label or drop this clip.")
            else:
                labels = labels_raw
            if dur_filename == dur_filename and abs(dur_filename - dur) > 0.5:
                print(f"  NOTE: {stem}: filename duration {dur_filename:.2f}s "
                      f"vs probed {dur:.2f}s — using probed")
            dec = aggregate_2hz(labels, dur, fps, task,
                                args.robot_label_version if task == "robot" else None)
            vr  = make_symlink(vp, args.output_root, task)
            c1  = stage1_chunks(vr, dec, dur, task, prompt, args.window_sec, args.stride_sec)
            c2  = stage2_chunks(vr, dec, dur, task, prompt)
            is_val = _norm_camera(cam) in val_cams_norm or stem in val_clip_stems
            clips.append({"stem":stem,"task":task,"cam":cam,"is_val":is_val,
                          "duration_s":dur,"duration_filename_s":dur_filename,
                          "video_fps":round(fps,3),"n_frames":len(labels),
                          "n_labels_raw":n_labels_raw,"n_video_frames":n_video,
                          "label_path":os.path.abspath(jp),
                          "label_version":args.robot_label_version if task == "robot" else None,
                          "prompt_version":robot_prompt_version if task == "robot" and args.robot_label_version else None,
                          "output_schema": (
                              "forklift_zone_v1" if task == "forklift"
                              else "robot_worker_long" if dec and "worker_in_workspace" in dec[0]
                              else "compact"
                          ),
            "n_decisions":len(dec),
                          "hp_yes":sum(1 for d in dec if _hp(d)=="yes"),
                          "s1":len(c1),"s2":len(c2)})
            if is_val:
                v1.extend(c1); v2.extend(c2)
                if args.include_val_cameras_in_train:
                    t1.extend(c1); t2.extend(c2)
            else:
                t1.extend(c1); t2.extend(c2)
    if "forklift" in tasks_to_run:
        t2 = cap_forklift_stage2_negatives(t2)
        v2 = cap_forklift_stage2_negatives(v2)
    out = args.output_root
    write_jsonl(t1, os.path.join(out,"train_s12w24_with_seeks.jsonl"))
    write_jsonl(v1, os.path.join(out,"valid_s12w24_with_seeks.jsonl"))
    write_jsonl(t2, os.path.join(out,"train_hazard_events_with_seeks.jsonl"))
    write_jsonl(v2, os.path.join(out,"valid_hazard_events_with_seeks.jsonl"))
    hr = sum(1 for r in t2 if any(_hp(json.loads(i[2]))=="yes"
             for i in r[1]["content"][0]["text_stream"]))
    robot_hard_records = 0
    robot_hard_steps = 0
    robot_s2_steps = 0
    for r in t2:
        if r[0]["content"][1]["category"] != "robot":
            continue
        has_hard = False
        for i in r[1]["content"][0]["text_stream"]:
            d = json.loads(i[2])
            robot_s2_steps += 1
            hard = _hp(d) == "no" and _inside_worker(d) and _os(d) in {"stationary", "inactive"}
            if hard:
                robot_hard_steps += 1
                has_hard = True
        if has_hard:
            robot_hard_records += 1
    stats: dict[str,Any] = {
        "val_cameras": sorted(val_cams), "val_clip_stems": sorted(val_clip_stems),
        "robot_label_version": args.robot_label_version,
        "include_val_cameras_in_train": args.include_val_cameras_in_train,
        "robot_prompt_version": robot_prompt_version,
        "robot_experiment": (
            f"{args.robot_label_version}_prompt{robot_prompt_version}"
            if args.robot_label_version else None
        ),
        "clips": clips,
        "counts": {"train_s1":len(t1),"valid_s1":len(v1),"train_s2":len(t2),"valid_s2":len(v2)},
        "stage2_hazard_run_ratio": hr / max(len(t2),1),
        "stage2_robot_inside_stationary_negative_records": robot_hard_records,
        "stage2_robot_inside_stationary_negative_step_ratio": robot_hard_steps / max(robot_s2_steps, 1),
    }
    with open(os.path.join(out,"dataset_stats.json"),"w") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    print(json.dumps(stats["counts"], indent=2))
    print(f"Stage-2 hazard-run ratio (train): {stats['stage2_hazard_run_ratio']:.2%}")

if __name__ == "__main__":
    main()
