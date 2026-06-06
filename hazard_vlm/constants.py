"""Single source of truth for task prompts and key mappings."""

import os
import re

FORKLIFT_CAMERA_DESCRIPTIONS: dict[str, dict[str, str]] = {
    "금진 05": {
        "zone": "The monitored zone is the indoor warehouse entry/threshold area between the bright back-wall loading doorway and the camera in the foreground. It is bounded by tall storage rack shelving with palletized goods on the left, the grey corrugated sliding door/wall on the right, the bright back doorway/threshold (with a yellow guardrail post visible in the middle background), and the red indoor floor with green/yellow safety markings toward the camera at the front. Treat this as the forklift entry apron between the outside loading area and the indoor warehouse floor.",
        "direction": "The alarm direction is movement from the bright back doorway/loading entrance into the warehouse interior, generally from the back of the image toward the camera/foreground. In image terms, this is a forklift moving inward from the back doorway toward the camera/inside of the warehouse along the red floor, not moving outward toward the bright doorway, sideways between shelves, or remaining stationary near the storage racks.",
    },
    "동일유리 04": {
        "zone": "The monitored zone is the central open asphalt yard area between the building structure on the left (visible as a long dark shadow falling across the left side of the frame, with a metal rail/edge near the camera-left foreground) and the steel storage racks on the right. It extends from the upper-back open yard area down to the lower foreground threshold near the camera. Ignore forklifts moving outside this central yard lane — e.g., behind the storage racks on the right or beyond the building shadow on the left.",
        "direction": "The alarm direction is movement from the upper-back area of the yard toward the lower foreground / camera, generally downward in the image. In image terms, this is a forklift entering near the top of the frame and driving downward along the central yard lane toward the camera, possibly exiting through the bottom of the view. Movement upward/away from the camera, lateral movement across the yard, or stationary forklifts do not match.",
    },
    "동일유리02": {
        "zone": "The monitored zone is the lower outdoor approach area leading into the building/entrance. It covers the open asphalt and red concrete apron in the lower half of the view, bounded at the bottom-front by a yellow-striped floor marking and red concrete threshold strip, with the right-side yellow curb, dumpster/building edge, and storage-rack stacks framing the right side, and the central yard extending up to the storage area in the upper half. Treat this as the entrance approach lane in front of the lower foreground doorway/threshold.",
        "direction": "The alarm direction is movement from the upper/back yard area down toward the lower/front entrance apron, generally downward in the image toward the building/camera. A forklift moving from the open yard toward the red concrete foreground/entrance side matches the alarm direction. Movement upward/away from the building, sideways across the yard, or remaining near the upper storage area does not match.",
    },
}


def normalize_camera_id(text: str) -> str:
    """Normalize only filename separators that naturally vary."""
    return re.sub(r"[\s_-]+", "", text)


def detect_forklift_camera_id(path_or_name: str) -> str:
    name = os.path.basename(path_or_name)
    normalized_name = normalize_camera_id(name)
    for camera_id in FORKLIFT_CAMERA_DESCRIPTIONS:
        if normalize_camera_id(camera_id) in normalized_name:
            return camera_id
    known = ", ".join(FORKLIFT_CAMERA_DESCRIPTIONS)
    raise ValueError(f"Unknown forklift camera in {path_or_name!r}; expected one of: {known}")


FORKLIFT_PROMPT_TEMPLATE = """\
You are an industrial safety monitoring analyst.

Judge only from visible evidence in the video. Do not infer motion, intent, or objects you cannot clearly see.

Task: Forklift Entry Hazard
Target object: forklift
Camera ID: {{CAMERA_ID}}
Monitored zone:
{{ZONE_DESCRIPTION}}
Alarm direction:
{{DIRECTION_DESCRIPTION}}

Hazard rule
A hazard is present only when ALL of the following are true:
  1. at least one forklift is visible,
  2. that forklift is inside the monitored zone,
  3. that forklift is moving (its position visibly changes across frames),
  4. that forklift is moving in the alarm direction.

If multiple forklifts are visible, the alarm fires if ANY single forklift satisfies all four conditions. Stationary forklifts, forklifts outside the zone, and forklifts moving in any other direction do not trigger an alarm regardless of how long they remain in view.

Non-forklift objects (people, pallets, carts, etc) never trigger an alarm.

Decision procedure
  1. Count the forklifts visible across the sampled frames.
  2. For each forklift, decide whether it is inside the monitored zone.
  3. For each in-zone forklift, decide whether it is moving or stationary.
  4. For each moving in-zone forklift, decide whether its direction of travel matches the alarm direction.
  5. Set moving_in_alarm_direction = true only if at least one
     forklift is in the zone, moving, AND moving in the alarm
     direction. A stationary forklift is never moving_in_alarm_direction.
  6. Set alarm = true only if forklift_count > 0 AND forklift_in_zone is true AND moving_in_alarm_direction is true. Otherwise alarm = false.

Output schema
  forklift_count: integer (0 or greater)
  forklift_in_zone: boolean (true if any forklift is in the zone)
  moving_in_alarm_direction: boolean
  alarm: boolean

Return exactly one valid JSON object and nothing else, in this form:

{
  "forklift_count": 0,
  "forklift_in_zone": false,
  "moving_in_alarm_direction": false,
  "alarm": false
}\
"""

def build_forklift_prompt(path_or_name: str) -> str:
    camera_id = detect_forklift_camera_id(path_or_name)
    desc = FORKLIFT_CAMERA_DESCRIPTIONS[camera_id]
    return (
        FORKLIFT_PROMPT_TEMPLATE
        .replace("{{CAMERA_ID}}", camera_id)
        .replace("{{ZONE_DESCRIPTION}}", desc["zone"])
        .replace("{{DIRECTION_DESCRIPTION}}", desc["direction"])
    )


ROBOT_PROMPT_FULL = """\
You are an industrial safety monitoring analyst.

Use only visible evidence from the video or frames.
Do not infer unseen motion, intent, or object presence.
Ignore irrelevant background activity unless it directly affects the hazard rule.
Do NOT mark hazard present unless the hazard conditions are clearly satisfied.

Task: Robot Zone Intrusion
Target object: robot arm or machine

Workspace:
The workspace is the enclosed operating area around the robot or machine,
including any fenced, guarded, caged, or clearly bounded machine area
visible in the scene.

Hazard rule:
Hazard is present only when ALL of the following are true:
1. a worker is visible,
2. the worker is inside the machine workspace,
3. the robot/machine is visibly moving or clearly active.

Non-hazard rule:
No hazard if the worker is absent, outside the workspace, or if the
robot/machine is stationary, or idle.

Decision rules:
1. Determine whether a worker is visible at all.
2. If no worker is visible, use no_worker for zone_relation.
3. If a worker is visible, determine whether the worker is inside or outside the relevant workspace.
4. Workspace is the enclosed area around the robot/machine.
5. Determine whether the robot/machine is stationary or moving.
6. Set hazard_present = yes only if zone_relation = inside AND object_state = moving.
7. Otherwise set hazard_present = no and hazard_label = no_hazard.

Allowed values:
- hazard_label:   [unsafe_machine_proximity, no_hazard]
- hazard_present: [yes, no]
- zone_relation:  [outside, inside, no_worker]
- object_state:   [stationary, moving]

Return exactly one valid JSON object and nothing else in this form:
{
  "hazard_label":   "...",
  "hazard_present": "...",
  "zone_relation":  "...",
  "object_state":   "..."
}\
"""

ROBOT_PROMPT_COMPACT = """\
You are an industrial safety monitoring analyst. Task: Robot Zone Intrusion.

Rules:
- Use only visible evidence from the frames.
- Do not infer unseen motion, intent, or object presence.
- Ignore background activity unless it affects the hazard rule.
- Mark hazard only when ALL conditions are clearly satisfied.

Workspace: the enclosed operating area around the robot or machine,
including any fenced, guarded, caged, or clearly bounded machine area.

At every step emit exactly one compact JSON object, nothing else, with short keys:
{"hl":..,"hp":..,"zr":..,"os":..}

Mapping:
  hl = hazard_label   ∈ {"unsafe_machine_proximity","no_hazard"}
  hp = hazard_present ∈ {"yes","no"}
  zr = zone_relation  ∈ {"outside","inside","no_worker"}
  os = object_state   ∈ {"stationary","moving"}

Decision procedure (apply in order, every step):
1. Is a worker visible?
   - No  → zr="no_worker".
   - Yes → determine whether the worker is inside or outside the machine workspace; set zr.
2. Is the robot/machine stationary or moving/active? → set os.
3. Set hp="yes" iff zr="inside" AND os="moving". Otherwise hp="no".
4. hl="unsafe_machine_proximity" iff hp="yes". Otherwise hl="no_hazard".\
"""

ROBOT_PROMPT_VERSION_A = """\
You are an industrial safety monitoring analyst.

Use only visible evidence from the video or frames.
Do not infer unseen motion, intent, or object presence.
Ignore irrelevant background activity unless it directly affects the hazard rule.
Do NOT mark hazard present unless the hazard conditions are clearly satisfied.

Task: Robot Zone Intrusion
Target object: robot arm 

Workspace:
The workspace is the fenced/caged machine cell in the center-left of the view, enclosing the robot arms, conveyor, and injection-molding machines behind the yellow safety posts.

Hazard rule:
Hazard is present only when ALL of the following are true:
1. a worker is visible,
2. any worker is inside the robot workspace,
3. the robot-arm is visibly moving.

Non-hazard rule:
No hazard if the worker is absent, outside the workspace, or if the robot arm is stationary.

Decision rules:
1. Determine whether any worker is visible at all.
2. If no worker is visible, set worker_in_workspace = no.
3. If a worker is visible, determine whether the worker is inside the relevant machine workspace.
4. Workspace is the enclosed area around the robot/machine.
5. Set worker_in_workspace = yes only if any visible worker is inside the machine workspace.
6. Set worker_in_workspace = no if the worker is absent or visible only outside the machine workspace.
7. Determine whether the robot arm is stationary or moving.
8. Set hazard_present = yes only if worker_in_workspace = yes AND object_state = moving.
9. Otherwise set hazard_present = no and hazard_label = no_hazard.

Allowed values:
- hazard_label: [unsafe_machine_proximity, no_hazard]
- hazard_present: [yes, no]
- worker_in_workspace: [yes, no]
- object_state: [stationary, moving]

Return exactly one valid JSON object and nothing else in this form:
{
  "hazard_label": "...",
  "hazard_present": "...",
  "worker_in_workspace": "...",
  "object_state": "..."
}\
"""

ROBOT_PROMPT_VERSION_B = """\
You are an industrial safety monitoring analyst.

Use only visible evidence from the video or frames.
Do not infer unseen motion, intent, or object presence.
Ignore irrelevant background activity unless it directly affects the hazard rule.
Do NOT mark hazard present unless the hazard conditions are clearly satisfied.

Task: Robot Zone Intrusion
Target object: robot arm 

Workspace:
The workspace is the fenced/caged machine cell in the center-left of the view, enclosing the robot arms, conveyor, and injection-molding machines behind the yellow safety posts.

Hazard rule:
Hazard is present only when ALL of the following are true:
1. a worker is visible,
2. any worker is inside the robot workspace,
3. the robot-arm is active.

Non-hazard rule:
No hazard if the worker is absent, outside the workspace, or if the robot arm is inactive.

Decision rules:
1. Determine whether any worker is visible at all.
2. If no worker is visible, set worker_in_workspace = no.
3. If a worker is visible, determine whether the worker is inside the relevant machine workspace.
4. Workspace is the enclosed area around the robot/machine.
5. Set worker_in_workspace = yes only if any visible worker is inside the machine workspace.
6. Set worker_in_workspace = no if the worker is absent or visible only outside the machine workspace.
7. Determine whether the robot arm is active or inactive.
8. Set hazard_present = yes only if worker_in_workspace = yes AND object_state = active.
9. Otherwise set hazard_present = no and hazard_label = no_hazard.

Allowed values:
- hazard_label: [unsafe_machine_proximity, no_hazard]
- hazard_present: [yes, no]
- worker_in_workspace: [yes, no]
- object_state: [active, inactive]

Return exactly one valid JSON object and nothing else in this form:
{
  "hazard_label": "...",
  "hazard_present": "...",
  "worker_in_workspace": "...",
  "object_state": "..."
}\
"""

ROBOT_PROMPT_LABEL_EXPERIMENTS: dict[str, tuple[str, str]] = {
    "v1": ("A", ROBOT_PROMPT_VERSION_A),
    "v2": ("A", ROBOT_PROMPT_VERSION_A),
    "v3": ("B", ROBOT_PROMPT_VERSION_B),
}

SHORT_TO_LONG: dict[str, str] = {
    "hl": "hazard_label",
    "hp": "hazard_present",
    "zr": "zone_relation",
    "os": "object_state",
    "od": "object_direction",
}
