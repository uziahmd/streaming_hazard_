#!/usr/bin/env python3
"""§7.6 test procedure + class balance. Exits non-zero on any failure.
Validates every emitted record: schema, chunk duration, boundary alignment,
and exact forklift/robot label rules."""
import json, os, re, sys

ROOT = os.environ.get("HAZARD_DATASET_ROOT", "./Hazard-Stream-Train")
FILES = ["train_s12w24_with_seeks.jsonl", "valid_s12w24_with_seeks.jsonl",
         "train_hazard_events_with_seeks.jsonl", "valid_hazard_events_with_seeks.jsonl"]
TRAIN_FILES = {FILES[0], FILES[2]}
STAGE2_FILES = {FILES[2], FILES[3]}
STAGE1_WIN_SEC = 24.0
STAGE1_STRIDE_SEC = 12.0

FORK_DOMAIN = {
    "forklift_count": int,
    "forklift_in_zone": bool,
    "moving_in_alarm_direction": bool,
    "alarm": bool,
}
ROBOT_DOMAIN = {"hl": {"unsafe_machine_proximity","no_hazard"},
                "hp": {"yes","no"},
                "zr": {"outside","inside","no_worker"},
                "os": {"stationary","moving"}}
ROBOT_WORKER_DOMAIN = {
    "hazard_label": {"unsafe_machine_proximity", "no_hazard"},
    "hazard_present": {"yes", "no"},
    "worker_in_workspace": {"yes", "no"},
    "object_state": {"stationary", "moving", "active", "inactive"},
}


def _norm_camera(cam: str) -> str:
    return re.sub(r"\s+", "", cam)


def _camera_from_stem(stem: str) -> str:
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


def _hp(d: dict) -> str:
    if "alarm" in d:
        return "yes" if d["alarm"] else "no"
    return d.get("hp", d.get("hazard_present", "no"))


def _os(d: dict) -> str:
    return d.get("os", d.get("object_state", ""))


def _inside_worker(d: dict) -> bool:
    return d.get("zr") == "inside" or d.get("worker_in_workspace") == "yes"


def readlastline(path: str) -> bytes:
    with open(path, "rb") as f:
        f.seek(-2, 2)
        while f.read(1) != b"\n": f.seek(-2, 1)
        return f.readline()


def _check_step(d: dict, task: str, ctx: str) -> None:
    if task == "robot" and set(d.keys()) == set(ROBOT_WORKER_DOMAIN.keys()):
        for k, allowed in ROBOT_WORKER_DOMAIN.items():
            assert d[k] in allowed, f"{ctx}: {k}={d[k]!r} not in {allowed}"
        exp_hp = "yes" if (
            d["worker_in_workspace"] == "yes"
            and d["object_state"] in {"moving", "active"}
        ) else "no"
        exp_hl = "unsafe_machine_proximity" if exp_hp == "yes" else "no_hazard"
        assert d["hazard_present"] == exp_hp, \
            f"{ctx}: hazard_present={d['hazard_present']!r} but rule says {exp_hp!r}"
        assert d["hazard_label"] == exp_hl, \
            f"{ctx}: hazard_label={d['hazard_label']!r} but rule says {exp_hl!r}"
        return
    if task == "forklift":
        assert set(d.keys()) == set(FORK_DOMAIN.keys()), f"{ctx}: keys {set(d.keys())} != {set(FORK_DOMAIN.keys())}"
        assert isinstance(d["forklift_count"], int) and d["forklift_count"] >= 0, \
            f"{ctx}: forklift_count must be an integer >= 0"
        for k in ("forklift_in_zone", "moving_in_alarm_direction", "alarm"):
            assert isinstance(d[k], bool), f"{ctx}: {k} must be boolean"
        exp_alarm = (
            d["forklift_count"] > 0
            and d["forklift_in_zone"]
            and d["moving_in_alarm_direction"]
        )
        assert d["alarm"] == exp_alarm, f"{ctx}: alarm={d['alarm']!r} but rule says {exp_alarm!r}"
        return
    dom = ROBOT_DOMAIN
    assert set(d.keys()) == set(dom.keys()), f"{ctx}: keys {set(d.keys())} != {set(dom.keys())}"
    for k, allowed in dom.items():
        assert d[k] in allowed, f"{ctx}: {k}={d[k]!r} not in {allowed}"
    exp_hp = "yes" if d["zr"]=="inside" and d["os"]=="moving" else "no"
    exp_hl = "unsafe_machine_proximity" if exp_hp == "yes" else "no_hazard"
    assert d["hp"] == exp_hp, f"{ctx}: hp={d['hp']!r} but rule says {exp_hp!r}"
    assert d["hl"] == exp_hl, f"{ctx}: hl={d['hl']!r} but rule says {exp_hl!r}"


def _check_record(r: list, fn: str, idx: int, val_cams: set[str]) -> tuple[str, int, int, int, int]:
    ctx = f"{fn}#{idx}"
    assert isinstance(r, list) and len(r) == 2, f"{ctx}: not a 2-turn list"
    u, a = r[0], r[1]
    assert u["role"] == "user" and a["role"] == "assistant", f"{ctx}: bad roles"
    uc = u["content"]
    assert uc[0]["type"] == "video", f"{ctx}: first user content must be video"
    assert uc[1]["type"] == "text" and "category" in uc[1], f"{ctx}: text/category missing"
    task = uc[1]["category"]
    assert task in ("forklift", "robot"), f"{ctx}: unknown task {task!r}"
    ws, we = uc[0]["video_start"], uc[0]["video_end"]
    assert we > ws, f"{ctx}: non-positive chunk duration"
    # boundaries on 2 s grid
    assert abs(ws / 2 - round(ws / 2)) < 1e-6, f"{ctx}: video_start={ws} off 2 s grid"
    assert abs(we / 2 - round(we / 2)) < 1e-6, f"{ctx}: video_end={we} off 2 s grid"
    # val-camera leakage
    if fn in TRAIN_FILES and val_cams:
        stem = uc[0]["video"].rsplit("/",1)[-1].rsplit(".",1)[0]
        cam = _camera_from_stem(stem)
        assert _norm_camera(cam) not in {_norm_camera(v) for v in val_cams}, \
            f"{ctx}: val cam '{cam}' in train file"
    # text_stream boundary alignment
    ts = a["content"][0]["text_stream"]
    assert a["content"][0]["type"] == "text_stream" and ts, f"{ctx}: empty text_stream"
    first_t0, last_t1 = ts[0][0], ts[-1][1]
    assert abs(first_t0 - ws) < 1e-6, f"{ctx}: text_stream starts at {first_t0} != video_start {ws}"
    assert abs(last_t1 - we) < 1e-6, f"{ctx}: text_stream ends at {last_t1} != video_end {we}"
    # chunk-duration rules (§6.5 / §7.4)
    length = we - ws
    if fn in STAGE2_FILES:
        # Upper bound is hard (peak seq-len budget). Lower bound is soft —
        # videos shorter than 16s are kept rather than dropped.
        assert length <= 32.0 + 1e-6, f"{ctx}: stage2 length {length}s exceeds 32s"
    else:
        assert abs(length - STAGE1_WIN_SEC) < 1e-6, \
            f"{ctx}: stage1 length {length}s != fixed {STAGE1_WIN_SEC}s (§6.5)"
    # every step: schema + exact label rules
    hp_yes = no_obj = hard_neg = 0
    neg_key = "no_forklift" if task == "forklift" else "no_worker"
    prev_t1: float | None = None
    for k, item in enumerate(ts):
        assert len(item) == 3, f"{ctx}: step {k} malformed"
        t0, t1, js = item
        assert abs(t1 - t0 - 2.0) < 1e-6, f"{ctx}: step {k} not 2.0 s"
        # each step boundary on the 2 s grid
        assert abs(t0 / 2 - round(t0 / 2)) < 1e-6, f"{ctx}: step {k} t0={t0} off 2 s grid"
        assert abs(t1 / 2 - round(t1 / 2)) < 1e-6, f"{ctx}: step {k} t1={t1} off 2 s grid"
        # contiguous with the previous step — no gaps or overlaps
        if prev_t1 is not None:
            assert abs(t0 - prev_t1) < 1e-6, \
                f"{ctx}: step {k} t0={t0} not contiguous with prev t1={prev_t1}"
        prev_t1 = t1
        d = json.loads(js)
        _check_step(d, task, f"{ctx}.{k}")
        if _hp(d) == "yes": hp_yes += 1
        if (
            d.get("forklift_count") == 0
            or d.get("zr") == neg_key
            or d.get("os") == neg_key
            or d.get("worker_in_workspace") == "no"
        ):
            no_obj += 1
        if task == "robot" and _hp(d) == "no" and _inside_worker(d) and _os(d) in {"stationary", "inactive"}:
            hard_neg += 1
    return task, hp_yes, no_obj, hard_neg, len(ts)


def verify_file(fn: str, val_cams: set[str]) -> dict:
    path = os.path.join(ROOT, fn)
    assert os.path.isfile(path), "missing file"
    seeks = json.loads(readlastline(path))
    assert isinstance(seeks, list) and all(isinstance(x, int) for x in seeks) and seeks, \
        "trailing line must be non-empty list of ints"
    # sidecar _seeks.jsonl required by upstream lmm_dataset.py
    stem = fn.replace("_with_seeks", "").rsplit(".jsonl", 1)[0]
    sidecar = os.path.join(ROOT, f"{stem}_seeks.jsonl")
    assert os.path.isfile(sidecar), f"missing sidecar {sidecar}"
    with open(sidecar) as f: side_seeks = json.load(f)
    assert side_seeks == seeks, f"sidecar {stem}_seeks.jsonl disagrees with trailing line"
    bal: dict[str, dict[str, int]] = {}
    stage1_starts: dict[str, list[float]] = {}
    with open(path) as fh:
        for i, sk in enumerate(seeks):
            fh.seek(sk)
            r = json.loads(fh.readline())
            task, hp_yes, no_obj, hard_neg, n_steps = _check_record(r, fn, i, val_cams)
            c = bal.setdefault(task, {"hp_yes": 0, "no_obj": 0, "hard_neg": 0, "n": 0})
            c["hp_yes"] += hp_yes
            c["no_obj"] += no_obj
            c["hard_neg"] += hard_neg
            c["n"] += n_steps
            if fn not in STAGE2_FILES:
                v = r[0]["content"][0]["video"]
                stage1_starts.setdefault(v, []).append(r[0]["content"][0]["video_start"])
    # Stage 1 stride must be exactly 12 s within each clip (§6.5)
    for v, starts in stage1_starts.items():
        starts.sort()
        for a, b in zip(starts, starts[1:]):
            assert abs(b - a - STAGE1_STRIDE_SEC) < 1e-6, \
                f"{fn}: stage1 stride {b-a}s != {STAGE1_STRIDE_SEC}s for {v}"
    return {"n": len(seeks), "bal": bal}


def check_stats_n_frames() -> None:
    sp = os.path.join(ROOT, "dataset_stats.json")
    assert os.path.isfile(sp), "dataset_stats.json missing"
    with open(sp) as f: stats = json.load(f)
    for c in stats.get("clips", []):
        link = os.path.join(ROOT, "videos", c["task"], c["stem"] + ".mp4")
        assert os.path.islink(link), f"missing symlink {link}"
        label_path = c.get("label_path") or (os.path.realpath(link)[:-4] + ".json")
        with open(label_path) as f: labels = json.load(f)
        # stats["n_frames"] is the count of labels actually used (post any
        # tail-truncation against the video's real frame count).
        # stats["n_labels_raw"] (optional) is the on-disk label count.
        n_raw = c.get("n_labels_raw", c["n_frames"])
        assert len(labels) == n_raw, \
            f"label file size mismatch for {c['stem']}: stats raw={n_raw} actual={len(labels)}"
        # Frame-indexed alignment requires exactly one *used* label per video frame.
        if "n_video_frames" in c:
            assert c["n_frames"] == c["n_video_frames"], \
                (f"label/frame alignment broken for {c['stem']}: "
                 f"used={c['n_frames']} video_frames={c['n_video_frames']}")


def main() -> None:
    errors: list[str] = []
    val_cams: set[str] = set()
    sp = os.path.join(ROOT, "dataset_stats.json")
    if os.path.isfile(sp):
        with open(sp) as f:
            stats = json.load(f)
        if not stats.get("include_val_cameras_in_train"):
            val_cams = set(stats.get("val_cameras", []))
    vid_root = os.path.join(ROOT, "videos")
    if os.path.isdir(vid_root):
        broken = [os.path.join(td, n) for t in os.listdir(vid_root)
                  for td in [os.path.join(vid_root, t)] for n in os.listdir(td)
                  if os.path.islink(os.path.join(td, n)) and not os.path.exists(os.path.join(td, n))]
        if broken: errors.append(f"broken symlinks: {broken}"); print(f"Symlinks: FAIL — {broken}")
        else: print("Symlinks: OK")
    try:
        check_stats_n_frames()
        print("dataset_stats n_frames: OK")
    except Exception as e:
        errors.append(f"dataset_stats: {e}"); print(f"dataset_stats: FAIL — {e}")
    for fn in FILES:
        try:
            info = verify_file(fn, val_cams)
            print(f"{fn}: n={info['n']:4d}")
            for task, c in sorted(info["bal"].items()):
                t = c["n"] or 1
                print(f"  [{task}] hp_yes={c['hp_yes']/t:.1%}  no_obj={c['no_obj']/t:.1%}  "
                      f"inside_stationary_neg={c['hard_neg']/t:.1%}")
        except Exception as e:
            errors.append(f"{fn}: {e}"); print(f"{fn}: FAIL — {e}")
    if errors: print(f"\n{len(errors)} FAILURE(S)"); sys.exit(1)
    print("\nOK")


if __name__ == "__main__":
    main()
