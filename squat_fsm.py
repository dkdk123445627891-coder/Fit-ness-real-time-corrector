import time
from dataclasses import dataclass, field

@dataclass
class RepResult:
    counted: bool = False
    good_rep: bool = False
    score: int = 0
    faults: list = field(default_factory=list)

class SquatRepFSM:
    """
    v7 phase-validated FSM.

    Important design:
    - "Ideal position / move closer" NEVER rejects a rep.
    - Only safe_for_analysis (full body in raw frame) gates tracking.
    - Ground contact is checked continuously.
    - Bilateral motion is checked continuously.
    - Form criteria are validated in the phases where they are meaningful,
      using a short multi-frame consensus instead of rejecting from one noisy frame.
    - VALID rep increments only after all required criteria pass.
    """

    def __init__(self, cfg):
        self.cfg = cfg["squat"]
        self.state = "CALIBRATING"
        self.rep_count = 0
        self.rejected_count = 0
        self.last_rejection = ""

        self.standing_frames = 0
        self.baseline_samples = []
        self.baseline = None

        self.rep_start = None
        self.descent_frames = 0
        self.bottom_frames = 0
        self.ascent_frames = 0

        self.last_left_knee = None
        self.last_right_knee = None
        self.last_hip_y = None

        self.bottom_pass_samples = []
        self.return_pass_samples = []
        self.rep_faults = set()

    def _reset_attempt(self):
        self.state = "STANDING" if self.baseline else "CALIBRATING"
        self.rep_start = None
        self.descent_frames = 0
        self.bottom_frames = 0
        self.ascent_frames = 0
        self.last_left_knee = None
        self.last_right_knee = None
        self.last_hip_y = None
        self.bottom_pass_samples = []
        self.return_pass_samples = []
        self.rep_faults = set()

    def _reject(self, reason):
        self.rejected_count += 1
        self.last_rejection = reason
        self._reset_attempt()

    def _stable_standing(self, a):
        if not a.valid:
            return False
        m = a.metrics
        return (
            a.phase_hint == "standing"
            and abs(m["left_knee"] - m["right_knee"]) <= self.cfg["max_single_leg_knee_difference_deg"]
        )

    def _calibrate(self, a):
        if not self._stable_standing(a):
            self.standing_frames = 0
            self.baseline_samples = []
            return

        m = a.metrics
        self.standing_frames += 1
        self.baseline_samples.append({
            "hip_y": m["hip_center_y"],
            "left_knee": m["left_knee"],
            "right_knee": m["right_knee"],
            "left_heel_y": m["left_heel_y"],
            "right_heel_y": m["right_heel_y"],
            "left_foot_y": m["left_foot_y"],
            "right_foot_y": m["right_foot_y"],
            "body_scale": m["body_scale"]
        })

        if self.standing_frames >= self.cfg["calibration_standing_frames"]:
            keys = self.baseline_samples[0].keys()
            self.baseline = {
                k: sum(s[k] for s in self.baseline_samples)/len(self.baseline_samples)
                for k in keys
            }
            self.state = "STANDING"
            self.last_rejection = ""

    def _feet_on_ground(self, m):
        scale = max(self.baseline["body_scale"], 1e-6)
        foot_tol = self.cfg["max_foot_lift_ratio"] * scale
        heel_tol = self.cfg["max_heel_lift_ratio"] * scale

        lifts = {
            "lf": self.baseline["left_foot_y"] - m["left_foot_y"],
            "rf": self.baseline["right_foot_y"] - m["right_foot_y"],
            "lh": self.baseline["left_heel_y"] - m["left_heel_y"],
            "rh": self.baseline["right_heel_y"] - m["right_heel_y"],
        }
        return (
            lifts["lf"] <= foot_tol and lifts["rf"] <= foot_tol
            and lifts["lh"] <= heel_tol and lifts["rh"] <= heel_tol
        )

    def _rel(self, m):
        scale = max(self.baseline["body_scale"], 1e-6)
        lf = self.baseline["left_knee"] - m["left_knee"]
        rf = self.baseline["right_knee"] - m["right_knee"]
        return {
            "left_flex": lf,
            "right_flex": rf,
            "avg_flex": (lf+rf)/2,
            "hip_drop": (m["hip_center_y"] - self.baseline["hip_y"]) / scale
        }

    def _bilateral(self, rel, m, threshold):
        return (
            rel["left_flex"] >= threshold
            and rel["right_flex"] >= threshold
            and abs(m["left_knee"] - m["right_knee"]) <= self.cfg["max_single_leg_knee_difference_deg"]
        )

    def _returned(self, m):
        scale = max(self.baseline["body_scale"], 1e-6)
        knees = (
            abs(m["left_knee"] - self.baseline["left_knee"]) <= self.cfg["return_knee_tolerance_deg"]
            and abs(m["right_knee"] - self.baseline["right_knee"]) <= self.cfg["return_knee_tolerance_deg"]
        )
        hip = abs(m["hip_center_y"] - self.baseline["hip_y"]) <= self.cfg["return_hip_tolerance_ratio"] * scale
        return knees and hip

    def _phase_pass(self, a, phase):
        """
        Validate criteria relevant to a phase.
        We deliberately do not require every derived metric to be perfect on every frame.
        """
        p = a.passes

        # These matter throughout.
        required = ["knee_symmetry", "hip_symmetry"]

        if phase == "bottom":
            # At bottom, depth/posture/stance matter.
            required += ["depth", "ankle_range"]
            if a.orientation in ("front/back", "oblique"):
                required += ["stance_width", "knee_tracking", "spine_lateral_tilt", "pelvis_level"]
            else:
                required += ["torso_lean"]

        elif phase == "standing":
            # Returning upright should be symmetric and stable.
            required += ["ankle_range"]

        vals = [bool(p.get(k, True)) for k in required]
        return all(vals), [k for k,v in zip(required, vals) if not v]

    def _consensus(self, samples):
        if not samples:
            return False
        return sum(1 for x in samples if x) / len(samples) >= self.cfg["min_key_phase_pass_ratio"]

    def update(self, a, safe_for_analysis=True):
        out = RepResult()

        # "Ideal: NO" is NOT passed here. Only safe_for_analysis matters.
        if not safe_for_analysis or not a.valid:
            if self.state in ("DESCENT", "BOTTOM", "ASCENT"):
                self._reject("Tracking lost: full body left safe raw-camera region")
            else:
                self._reset_attempt()
            return out

        if self.baseline is None:
            self._calibrate(a)
            return out

        m = a.metrics
        rel = self._rel(m)
        grounded = self._feet_on_ground(m)

        left_motion = 0 if self.last_left_knee is None else m["left_knee"] - self.last_left_knee
        right_motion = 0 if self.last_right_knee is None else m["right_knee"] - self.last_right_knee
        hip_motion = 0 if self.last_hip_y is None else m["hip_center_y"] - self.last_hip_y
        self.last_left_knee = m["left_knee"]
        self.last_right_knee = m["right_knee"]
        self.last_hip_y = m["hip_center_y"]

        eps = self.cfg["motion_epsilon_deg_per_frame"]

        if self.state == "STANDING":
            start_bilateral = self._bilateral(rel, m, self.cfg["start_knee_flex_from_baseline_deg"])
            start_hip = rel["hip_drop"] >= self.cfg["start_hip_drop_ratio"]
            moving_down = left_motion < -eps and right_motion < -eps and hip_motion > 0

            if grounded and ((start_bilateral and start_hip) or (moving_down and rel["avg_flex"] >= 6)):
                self.state = "DESCENT"
                self.rep_start = time.time()
                self.descent_frames = 1
                self.bottom_pass_samples = []
                self.return_pass_samples = []
                self.rep_faults = set()
                self.last_rejection = ""

        elif self.state == "DESCENT":
            self.descent_frames += 1

            if not grounded:
                self._reject("Rejected: one foot/heel left calibrated ground")
                return out

            # Single-leg motion guard.
            if rel["avg_flex"] >= self.cfg["descent_knee_flex_from_baseline_deg"]:
                if not self._bilateral(rel, m, self.cfg["descent_knee_flex_from_baseline_deg"]):
                    self._reject("Rejected: bilateral knee flexion failed")
                    return out

            bottom_ready = (
                self.descent_frames >= self.cfg["min_descent_frames"]
                and self._bilateral(rel, m, self.cfg["bottom_knee_flex_from_baseline_deg"])
                and rel["hip_drop"] >= self.cfg["bottom_hip_drop_ratio"]
            )

            if bottom_ready:
                self.state = "BOTTOM"
                self.bottom_frames = 1
                ok, failed = self._phase_pass(a, "bottom")
                self.bottom_pass_samples = [ok]
                self.rep_faults.update(failed)

            elif self._returned(m) and self.descent_frames > 4:
                self._reset_attempt()

        elif self.state == "BOTTOM":
            if not grounded:
                self._reject("Rejected: one foot/heel left calibrated ground")
                return out

            self.bottom_frames += 1
            ok, failed = self._phase_pass(a, "bottom")
            self.bottom_pass_samples.append(ok)
            self.rep_faults.update(failed)

            rising = left_motion > eps and right_motion > eps and hip_motion < 0
            released = rel["avg_flex"] <= self.cfg["ascent_release_knee_flex_deg"] or rising

            if self.bottom_frames >= self.cfg["min_bottom_hold_frames"] and released:
                if not self._consensus(self.bottom_pass_samples):
                    self._reject("Rejected: bottom-form criteria did not pass consistently")
                    return out
                self.state = "ASCENT"
                self.ascent_frames = 1

        elif self.state == "ASCENT":
            if not grounded:
                self._reject("Rejected: one foot/heel left calibrated ground")
                return out

            self.ascent_frames += 1

            if self._returned(m):
                ok, failed = self._phase_pass(a, "standing")
                self.return_pass_samples.append(ok)
                self.rep_faults.update(failed)

                duration = time.time() - self.rep_start if self.rep_start else 0
                duration_ok = self.cfg["min_rep_seconds"] <= duration <= self.cfg["max_rep_seconds"]
                standing_ok = self._stable_standing(a)
                bottom_ok = self._consensus(self.bottom_pass_samples)

                # Strict final gate: all required criteria must have passed.
                valid = (
                    self.ascent_frames >= self.cfg["min_ascent_frames"]
                    and duration_ok
                    and standing_ok
                    and bottom_ok
                    and grounded
                    and ok
                )

                if valid:
                    self.rep_count += 1
                    self.last_rejection = ""
                    out = RepResult(True, True, 100, [])
                    self._reset_attempt()
                else:
                    reasons = []
                    if self.ascent_frames < self.cfg["min_ascent_frames"]:
                        reasons.append("ascent too short")
                    if not duration_ok:
                        reasons.append("duration invalid")
                    if not standing_ok:
                        reasons.append("not stable standing")
                    if not bottom_ok:
                        reasons.append("bottom form failed")
                    if not ok:
                        reasons.append("return-standing checks failed: " + ",".join(failed))
                    self._reject("Rejected: " + "; ".join(reasons))
                    out = RepResult(False, False, 0, reasons)

        return out
