# ExerciseFormAI Auto Align v3

This version adds **automatic digital camera alignment** on top of the detailed squat-form analyzer.

## What "automatic alignment" means

With an ordinary laptop webcam, software can:
- detect the person's whole-body bounding box
- automatically recenter the displayed view
- digitally pan left/right/up/down
- digitally zoom in when the person is small
- smoothly follow the person instead of jumping
- tell the user when the raw camera physically cannot see the full body

It **cannot physically rotate a normal fixed webcam** and it cannot recover feet or limbs that are already outside the raw camera image.

## Auto-framing pipeline

`Raw webcam -> pose detection -> full-body bounds -> smoothed center/zoom -> cropped aligned view -> form analysis`

The crop follows:
- head/nose
- shoulders
- elbows/wrists
- hips
- knees
- ankles
- heels
- toes

## Position guidance

The app automatically displays messages such as:
- POSITION IDEAL
- move left
- move right
- move closer
- move farther back
- lower body/feet not visible

Rep counting is paused whenever positioning is not good enough.

## Good-rep requirements

A squat must complete:

`STANDING -> DESCENT -> BOTTOM -> ASCENT -> STANDING`

It also checks:
- full-body visibility
- left/right knee angle
- left/right hip angle
- ankle angle
- squat depth
- torso/spine lean
- shoulder tilt
- pelvis tilt
- left/right symmetry
- stance / leg separation
- knee-to-foot alignment
- minimum and maximum rep duration
- multi-frame confirmation
- temporal smoothing

## Important camera limitation

If the athlete is too close and their feet are outside the raw image, digital zoom cannot restore them. The program therefore tells the user to move farther back.

For **true physical tracking**, you would need a PTZ camera, servo-mounted webcam, or gimbal. This project is intentionally designed to work with low-cost fixed cameras.

## Install

Use Python 3.11.

```powershell
python -m venv venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python main.py
```

Press Q to quit.

All thresholds are editable in `config.json`.


## v4 strict rep-counting change

This version changes the definition of the counter:

**The displayed rep count increases ONLY for a fully valid squat.**

A movement is rejected if any required criterion fails.

Additional anti-false-rep checks:
- 20-frame standing calibration before exercise begins
- virtual left and right ground-contact references from heel + toe landmarks
- both feet must remain close to their calibrated ground level
- both knees must flex together
- unilateral leg raises are rejected
- hip center must move downward enough; knee bending alone is not sufficient
- bottom position must be confirmed for multiple frames
- full STANDING -> DESCENT -> BOTTOM -> ASCENT -> STANDING sequence required
- any form fault during the rep invalidates the rep
- rejected attempts are tracked separately

### Virtual ground joints

A normal RGB camera has no physical floor sensor, so the software creates two virtual ground-contact references:

- LeftGround = lower of left heel / left toe landmark
- RightGround = lower of right heel / right toe landmark

During the initial standing calibration, these are recorded as the person's floor-contact level. If one foot rises significantly above its calibrated level, the squat attempt is rejected and cannot increase the valid-rep counter.

This is a practical camera-based approximation, not a force-plate measurement.


## v5 stability fix

The previous strict version mistakenly used "POSITION IDEAL" as a continuous gate.
During a real squat, the body's center and apparent height naturally change, so
the system could change from IDEAL to ADJUSTING and reset the rep.

v5 separates two concepts:

- **Ideal position** = advisory framing guidance only.
- **Safe for analysis** = full body is visible and not touching the raw-frame edge.

Once a squat begins, digital auto-framing is frozen until the rep finishes.
The rep FSM continues even though the body center moves during descent/ascent.

Ground contact is still strict:
- standing baseline records heel/toe heights,
- one-leg raising lifts those landmarks above baseline,
- that attempt is rejected.

The valid rep counter still increases only when all squat-form criteria pass.


## v6 adaptive FSM

This version fixes the remaining "stuck at STANDING" issue.

State transitions are now relative to the user's calibrated standing posture:

- baseline knee angles are learned while standing
- baseline hip height is learned while standing
- DESCENT starts when both knees flex relative to baseline and the hip begins dropping
- BOTTOM is recognized from enough bilateral flexion + enough hip drop
- ASCENT is recognized when both knees extend and the hip rises
- STANDING is recognized when knees and hip return close to baseline

Exact "Ideal: YES/NO" framing is still advisory only and does not control the squat state.

A valid rep is counted only after:
1. calibrated standing
2. both feet stay on calibrated ground
3. bilateral descent
4. sufficient hip drop
5. sufficient depth
6. all posture/form checks pass
7. bottom is confirmed for multiple frames
8. bilateral ascent
9. return to calibrated standing
10. no recorded fault during the rep


## v7 fix: "move closer" no longer rejects reps

The message "move closer / move left / move right" is now strictly advisory.

Only these can invalidate tracking:
- required body landmarks disappear,
- the body touches/leaves the raw camera safety region,
- calibrated ground contact fails,
- bilateral leg motion fails,
- required squat criteria fail at the relevant phase.

Form checks now use short multi-frame consensus at the bottom instead of
rejecting a whole rep because one noisy frame briefly reports a bad ankle angle.

The UI shows `LAST: ...` with the actual rejection reason so debugging is clear.
