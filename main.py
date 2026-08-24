import json, time
from pathlib import Path
import cv2
import mediapipe as mp

from pose_utils import EMA
from auto_frame import AutoFramer, framing_status
from squat_analyzer import assess
from squat_fsm import SquatRepFSM

BASE=Path(__file__).resolve().parent

def put(frame,text,xy,scale=0.52,th=1):
    cv2.putText(frame,text,xy,cv2.FONT_HERSHEY_SIMPLEX,scale,(255,255,255),th,cv2.LINE_AA)

def main():
    cfg=json.loads((BASE/"config.json").read_text())
    p=cfg["pose"]; afcfg=cfg["autoframe"]
    mp_pose=mp.solutions.pose
    drawer=mp.solutions.drawing_utils
    smoother=EMA(p["smoothing_alpha"])
    framer=AutoFramer(cfg)
    fsm=SquatRepFSM(cfg)
    cap=cv2.VideoCapture(cfg["camera_index"])

    if not cap.isOpened():
        print("Could not open camera. Change camera_index in config.json.")
        return

    names={
        "nose":mp_pose.PoseLandmark.NOSE,
        "left_shoulder":mp_pose.PoseLandmark.LEFT_SHOULDER,
        "right_shoulder":mp_pose.PoseLandmark.RIGHT_SHOULDER,
        "left_elbow":mp_pose.PoseLandmark.LEFT_ELBOW,
        "right_elbow":mp_pose.PoseLandmark.RIGHT_ELBOW,
        "left_wrist":mp_pose.PoseLandmark.LEFT_WRIST,
        "right_wrist":mp_pose.PoseLandmark.RIGHT_WRIST,
        "left_hip":mp_pose.PoseLandmark.LEFT_HIP,
        "right_hip":mp_pose.PoseLandmark.RIGHT_HIP,
        "left_knee":mp_pose.PoseLandmark.LEFT_KNEE,
        "right_knee":mp_pose.PoseLandmark.RIGHT_KNEE,
        "left_ankle":mp_pose.PoseLandmark.LEFT_ANKLE,
        "right_ankle":mp_pose.PoseLandmark.RIGHT_ANKLE,
        "left_heel":mp_pose.PoseLandmark.LEFT_HEEL,
        "right_heel":mp_pose.PoseLandmark.RIGHT_HEEL,
        "left_foot":mp_pose.PoseLandmark.LEFT_FOOT_INDEX,
        "right_foot":mp_pose.PoseLandmark.RIGHT_FOOT_INDEX,
    }

    last=time.time()
    last_result="No completed rep yet"

    with mp_pose.Pose(model_complexity=1,smooth_landmarks=True,
                      min_detection_confidence=p["min_detection_confidence"],
                      min_tracking_confidence=p["min_tracking_confidence"]) as pose:
        while True:
            ok,raw=cap.read()
            if not ok: break
            raw=cv2.flip(raw,1)

            rgb=cv2.cvtColor(raw,cv2.COLOR_BGR2RGB)
            res=pose.process(rgb)

            pts,vis={},{}
            assessment=None
            guide="No person detected"
            safe_for_analysis=False
            ideal_position=False

            if res.pose_landmarks:
                for name,e in names.items():
                    lm=res.pose_landmarks.landmark[e]
                    pts[name]=smoother.update(name,(lm.x,lm.y))
                    vis[name]=lm.visibility

                freeze_crop = fsm.state in ("DESCENT","BOTTOM","ASCENT")
                framer.update(pts,vis,p["visibility_threshold"], freeze=freeze_crop)
                guide,safe_for_analysis,ideal_position=framing_status(pts,vis,p,afcfg)
                assessment=assess(pts,vis,cfg)
                rr=fsm.update(assessment,safe_for_analysis)

                if rr.counted:
                    last_result=("VALID REP" if rr.good_rep else "REJECTED")+f" | score {rr.score}"
                    if rr.faults: last_result+=" | "+"; ".join(rr.faults[:2])

            display=framer.crop(raw) if afcfg["enabled"] else cv2.resize(raw,(afcfg["output_width"],afcfg["output_height"]))

            # Re-run pose on displayed crop so skeleton overlay matches auto-framed image.
            dres=pose.process(cv2.cvtColor(display,cv2.COLOR_BGR2RGB))
            if dres.pose_landmarks:
                drawer.draw_landmarks(display,dres.pose_landmarks,mp_pose.POSE_CONNECTIONS)

            now=time.time(); fps=1/(now-last) if now>last else 0; last=now
            cv2.rectangle(display,(8,8),(930,330),(0,0,0),-1)
            put(display,f"Tracking: {'SAFE' if safe_for_analysis else 'REPOSITION'}   Ideal: {'YES' if ideal_position else 'NO'}",(20,34),0.72,2)
            put(display,f"Guidance (advisory): {guide}",(20,64),0.55,2)
            put(display,f"VALID reps: {fsm.rep_count}   Rejected: {fsm.rejected_count}   State: {fsm.state}",(20,94),0.60,2)
            put(display,f"FPS: {fps:.1f}",(20,122))

            if assessment:
                put(display,f"View: {assessment.orientation}   Visible: {assessment.metrics.get('visible_ratio',0)*100:.0f}%",(20,150))
                if assessment.valid:
                    m=assessment.metrics
                    put(display,f"Knee L/R {m['left_knee']:.0f}/{m['right_knee']:.0f}  Hip L/R {m['left_hip']:.0f}/{m['right_hip']:.0f}",(20,178))
                    put(display,f"Ankle L/R {m['left_ankle']:.0f}/{m['right_ankle']:.0f}  Spine lean {m['spine_lean']:.0f}",(20,206))
                    put(display,f"Stance ratio {m['stance_ratio']:.2f}  Knee-foot offset {m['knee_foot_offset_ratio']:.2f}",(20,234))
                    put(display,f"Shoulder tilt {m['shoulder_tilt']:.1f}  Pelvis tilt {m['pelvis_tilt']:.1f}  Ground L/R {int(m['left_ground_contact'])}/{int(m['right_ground_contact'])}",(20,262))
                    if assessment.faults:
                        put(display,"Current: "+"; ".join(assessment.faults[:3]),(20,312),0.45)
                    else:
                        put(display,"Current form checks: PASS",(20,312),0.45)


            if hasattr(fsm, "last_rejection") and fsm.last_rejection:
                put(display,"LAST: "+fsm.last_rejection[:110],(20,display.shape[0]-50),0.46)

            cv2.rectangle(display,(8,display.shape[0]-44),(930,display.shape[0]-8),(0,0,0),-1)
            put(display,last_result[:115],(20,display.shape[0]-20),0.48)

            cv2.imshow(cfg["ui"]["window_title"],display)
            if cv2.waitKey(1)&0xFF==ord("q"): break

    cap.release()
    cv2.destroyAllWindows()

if __name__=="__main__":
    main()
