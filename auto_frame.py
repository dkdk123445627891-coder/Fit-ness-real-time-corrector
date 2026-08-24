import cv2

class AutoFramer:
    """
    Digital pan/zoom for display only.
    Form analysis continues in raw-camera landmark coordinates, so moving
    during a squat does not invalidate the rep merely because the crop changes.
    """
    def __init__(self, cfg):
        self.cfg = cfg["autoframe"]
        self.center_x = 0.5
        self.center_y = 0.5
        self.crop_w = 1.0
        self.crop_h = 1.0

    def _smooth(self, old, new):
        a = self.cfg["crop_smoothing_alpha"]
        return a*new + (1-a)*old

    def update(self, points, vis, visibility_threshold, freeze=False):
        if freeze:
            return

        valid = [p for k,p in points.items() if vis.get(k,0) >= visibility_threshold]
        if not valid:
            return

        xs = [p[0] for p in valid]
        ys = [p[1] for p in valid]
        xmin, xmax = min(xs), max(xs)
        ymin, ymax = min(ys), max(ys)

        body_w = max(xmax-xmin, 0.08)
        body_h = max(ymax-ymin, 0.15)

        desired_w = body_w * (1 + 2*self.cfg["body_margin_x"])
        desired_h = body_h * (1 + self.cfg["body_margin_top"] + self.cfg["body_margin_bottom"])

        aspect = self.cfg["output_width"] / self.cfg["output_height"]
        if desired_w / desired_h > aspect:
            crop_w = desired_w
            crop_h = crop_w / aspect
        else:
            crop_h = desired_h
            crop_w = crop_h * aspect

        crop_w = min(max(crop_w, self.cfg["min_crop_scale"]), self.cfg["max_crop_scale"])
        crop_h = min(max(crop_h, self.cfg["min_crop_scale"]/aspect), self.cfg["max_crop_scale"])

        target_cx = (xmin+xmax)/2
        target_cy = (ymin+ymax)/2 + 0.03

        self.center_x = self._smooth(self.center_x, target_cx)
        self.center_y = self._smooth(self.center_y, target_cy)
        self.crop_w = self._smooth(self.crop_w, crop_w)
        self.crop_h = self._smooth(self.crop_h, crop_h)

    def crop(self, frame):
        h,w = frame.shape[:2]
        cw = max(1, int(self.crop_w*w))
        ch = max(1, int(self.crop_h*h))
        cx = int(self.center_x*w)
        cy = int(self.center_y*h)

        cw = min(cw, w)
        ch = min(ch, h)
        x1 = max(0, min(w-cw, cx-cw//2))
        y1 = max(0, min(h-ch, cy-ch//2))
        cropped = frame[y1:y1+ch, x1:x1+cw]
        if cropped.size == 0:
            cropped = frame
        return cv2.resize(cropped, (self.cfg["output_width"], self.cfg["output_height"]))

def framing_status(points, vis, pose_cfg, af_cfg):
    """
    Returns:
      message: user guidance
      safe_for_analysis: only false if required body parts are missing or
                         body is touching raw-frame boundaries.
      ideal: cosmetic ideal-position indicator.

    IMPORTANT: safe_for_analysis does NOT require the person to remain at
    the exact ideal center during the squat.
    """
    required = [
        "nose","left_shoulder","right_shoulder","left_hip","right_hip",
        "left_knee","right_knee","left_ankle","right_ankle",
        "left_heel","right_heel","left_foot","right_foot"
    ]
    visible = [k for k in required if vis.get(k,0) >= pose_cfg["visibility_threshold"]]
    min_needed = int(len(required) * pose_cfg["min_required_visible_ratio"])

    if len(visible) < min_needed:
        missing = [k for k in required if vis.get(k,0) < pose_cfg["visibility_threshold"]]
        if any(k in missing for k in ["left_ankle","right_ankle","left_heel","right_heel","left_foot","right_foot"]):
            return "MOVE FARTHER BACK - feet/lower body not reliably visible", False, False
        return "FULL BODY NOT RELIABLY VISIBLE", False, False

    xs = [points[k][0] for k in visible]
    ys = [points[k][1] for k in visible]
    xmin,xmax = min(xs),max(xs)
    ymin,ymax = min(ys),max(ys)
    cx=(xmin+xmax)/2
    cy=(ymin+ymax)/2
    body_h=max(ymax-ymin,0)

    # Raw-frame safety zone. Only this gates form analysis.
    edge = 0.025
    safe = xmin > edge and xmax < 1-edge and ymin > edge and ymax < 1-edge
    if not safe:
        return "TOO CLOSE TO FRAME EDGE - reposition slightly", False, False

    # Ideal positioning is advisory only.
    msgs=[]
    if cx < 0.5-af_cfg["ideal_center_tolerance_x"]:
        msgs.append("move right")
    elif cx > 0.5+af_cfg["ideal_center_tolerance_x"]:
        msgs.append("move left")

    if body_h > af_cfg["ideal_body_height_max"]:
        msgs.append("move farther back")
    elif body_h < af_cfg["ideal_body_height_min"]:
        msgs.append("move closer")

    ideal = len(msgs) == 0
    return ("POSITION IDEAL" if ideal else " | ".join(msgs)), True, ideal
