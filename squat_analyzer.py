from dataclasses import dataclass, field
from typing import Dict, List
from pose_utils import angle_2d, line_angle_from_vertical, line_angle_from_horizontal, dist, midpoint

@dataclass
class FrameAssessment:
    valid: bool = False
    orientation: str = "unknown"
    phase_hint: str = "unknown"
    metrics: Dict[str, float] = field(default_factory=dict)
    passes: Dict[str, bool] = field(default_factory=dict)
    faults: List[str] = field(default_factory=list)

REQUIRED = [
    "left_shoulder","right_shoulder","left_hip","right_hip",
    "left_knee","right_knee","left_ankle","right_ankle",
    "left_heel","right_heel","left_foot","right_foot"
]

def assess(points, vis, cfg):
    a = FrameAssessment()
    pcfg, scfg = cfg["pose"], cfg["squat"]

    visible = [vis.get(k,0) >= pcfg["visibility_threshold"] for k in REQUIRED]
    a.metrics["visible_ratio"] = sum(visible) / len(visible)
    if scfg["require_full_body"] and a.metrics["visible_ratio"] < pcfg["min_required_visible_ratio"]:
        a.faults.append("Full body not visible")
        return a

    LS, RS = points["left_shoulder"], points["right_shoulder"]
    LH, RH = points["left_hip"], points["right_hip"]
    LK, RK = points["left_knee"], points["right_knee"]
    LA, RA = points["left_ankle"], points["right_ankle"]
    LHeel, RHeel = points["left_heel"], points["right_heel"]
    LF, RF = points["left_foot"], points["right_foot"]

    shoulder_w = dist(LS, RS)
    hip_w = max(dist(LH, RH), 1e-6)
    ankle_w = dist(LA, RA)
    shoulder_mid = midpoint(LS, RS)
    hip_mid = midpoint(LH, RH)

    if shoulder_w >= cfg["orientation"]["front_shoulder_width_min"]:
        a.orientation = "front/back"
    elif shoulder_w <= cfg["orientation"]["side_shoulder_width_max"]:
        a.orientation = "side"
    else:
        a.orientation = "oblique"

    lk = angle_2d(LH, LK, LA)
    rk = angle_2d(RH, RK, RA)
    lh = angle_2d(LS, LH, LK)
    rh = angle_2d(RS, RH, RK)
    la = angle_2d(LK, LA, LF)
    ra = angle_2d(RK, RA, RF)

    spine_lean = line_angle_from_vertical(hip_mid, shoulder_mid)
    shoulder_tilt = line_angle_from_horizontal(LS, RS)
    pelvis_tilt = line_angle_from_horizontal(LH, RH)
    avg_knee = (lk + rk) / 2
    avg_hip = (lh + rh) / 2
    stance_ratio = ankle_w / hip_w
    knee_foot_offset = max(abs(LK[0]-LA[0]), abs(RK[0]-RA[0])) / hip_w

    # Approximate body scale for normalized vertical-motion checks.
    body_scale = max(dist(shoulder_mid, hip_mid) + (dist(LH, LK)+dist(RH, RK))/2, 1e-6)

    # Virtual ground joint:
    # We create one ground-contact reference per foot from heel + toe index.
    # In image coordinates, larger y means lower on screen.
    left_ground_y = max(LHeel[1], LF[1])
    right_ground_y = max(RHeel[1], RF[1])
    global_ground_y = max(left_ground_y, right_ground_y)

    # Instantaneous support/contact proxy: ankle and heel should remain close to their foot's ground line.
    left_contact_error = max(0.0, global_ground_y - max(LHeel[1], LF[1]))
    right_contact_error = max(0.0, global_ground_y - max(RHeel[1], RF[1]))
    contact_tol = scfg["ground_contact_tolerance_ratio"] * body_scale
    left_ground_contact = left_contact_error <= contact_tol
    right_ground_contact = right_contact_error <= contact_tol
    both_feet_grounded = left_ground_contact and right_ground_contact

    a.metrics.update({
        "left_knee": lk, "right_knee": rk,
        "left_hip": lh, "right_hip": rh,
        "left_ankle": la, "right_ankle": ra,
        "avg_knee": avg_knee, "avg_hip": avg_hip,
        "spine_lean": spine_lean,
        "shoulder_tilt": shoulder_tilt,
        "pelvis_tilt": pelvis_tilt,
        "stance_ratio": stance_ratio,
        "knee_foot_offset_ratio": knee_foot_offset,
        "hip_center_y": hip_mid[1],
        "left_ankle_y": LA[1],
        "right_ankle_y": RA[1],
        "left_heel_y": LHeel[1],
        "right_heel_y": RHeel[1],
        "left_foot_y": LF[1],
        "right_foot_y": RF[1],
        "left_ground_y": left_ground_y,
        "right_ground_y": right_ground_y,
        "global_ground_y": global_ground_y,
        "body_scale": body_scale,
        "left_ground_contact": 1.0 if left_ground_contact else 0.0,
        "right_ground_contact": 1.0 if right_ground_contact else 0.0,
        "both_feet_grounded": 1.0 if both_feet_grounded else 0.0
    })

    if avg_knee >= scfg["standing_knee_min_deg"] and avg_hip >= scfg["standing_hip_min_deg"]:
        a.phase_hint = "standing"
    elif avg_knee <= scfg["bottom_knee_max_deg"] and avg_hip <= scfg["bottom_hip_max_deg"]:
        a.phase_hint = "bottom"
    else:
        a.phase_hint = "moving"

    a.passes["knee_symmetry"] = abs(lk-rk) <= scfg["max_left_right_knee_diff_deg"]
    a.passes["hip_symmetry"] = abs(lh-rh) <= scfg["max_left_right_hip_diff_deg"]
    a.passes["ankle_range"] = (
        scfg["min_ankle_angle_deg"] <= la <= scfg["max_ankle_angle_deg"] and
        scfg["min_ankle_angle_deg"] <= ra <= scfg["max_ankle_angle_deg"]
    )

    if a.orientation in ("front/back","oblique"):
        a.passes["stance_width"] = scfg["stance_ratio_min"] <= stance_ratio <= scfg["stance_ratio_max"]
        a.passes["knee_tracking"] = knee_foot_offset <= scfg["knee_to_foot_lateral_ratio_max"]
        a.passes["spine_lateral_tilt"] = shoulder_tilt <= scfg["max_spine_lateral_tilt_deg_front"]
        a.passes["pelvis_level"] = pelvis_tilt <= scfg["max_pelvis_tilt_deg"]
    else:
        a.passes["torso_lean"] = spine_lean <= scfg["max_torso_lean_deg_side"]

    a.passes["depth"] = True
    if a.phase_hint == "bottom":
        a.passes["depth"] = (
            scfg["bottom_knee_min_deg"] <= avg_knee <= scfg["bottom_knee_max_deg"]
            and avg_hip <= scfg["bottom_hip_max_deg"]
        )

    labels = {
        "knee_symmetry":"Knee asymmetry",
        "hip_symmetry":"Hip asymmetry",
        "ankle_range":"Ankle angle issue",
        "stance_width":"Adjust leg separation",
        "knee_tracking":"Knee-foot alignment issue",
        "spine_lateral_tilt":"Lateral spine/shoulder tilt",
        "pelvis_level":"Pelvis not level",
        "torso_lean":"Too much torso lean",
        "depth":"Depth outside target"
    }
    for k,v in a.passes.items():
        if not v:
            a.faults.append(labels[k])

    a.valid = True
    return a
