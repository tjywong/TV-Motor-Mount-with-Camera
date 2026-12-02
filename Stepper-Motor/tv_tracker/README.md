# TV Tracker (Arduino UNO Q)

Turns the TV on its two scissor lifts to follow the person in front of it. It combines
`scissor_motors` (lifts, limits, calibration, tilt) with body tracking from a USB webcam.

- **Body tracking:** YOLOv8n-pose at 224x384 finds each person's 17 body points. The tracker
  follows the **centre of mass**, a point 80% of the way from the shoulders to the hips.
  That point doesn't jump when an arm moves.
- **Smooth motion:**
  - The aim is averaged over frames.
  - There is a deadband of ±3° before a still TV starts turning.
  - Small target changes aren't sent to the sketch.
  - The sketch's follow mode glides to each new target with limited acceleration, and both
    lifts arrive together.
- **End stops:**
  - Each lift's soft limits are sent to the sketch, and the sketch refuses to step past them.
  - Tracking is also kept inside the reachable angle and within ±30° (`TRACK_LIMIT_DEG`).
  - Tracking won't start until both lifts have saved limits.
- **Modes:** Manual uses all the scissor_motors controls. Tracking follows either the closest
  person or the middle of the group.
- **Stopping:**
  - **STOP** glides to a halt and returns to Manual.
  - **EMERGENCY STOP** (page button, Esc key, or a physical button) stops both motors at
    once and switches the drivers off. It stays latched until you clear it on the page.
- **Web page** on port 7000 shows:
  - the live camera with each person's box, skeleton and centre of mass
  - the smoothed aim line, the centre of the picture and the deadband
  - detection rate, people count and TV angle
  - all the controls

## Wiring

The motors are wired the same as scissor_motors: two TMC2209 drivers on D2/D3/D4 and D5/D6/D7.

The **emergency stop button** is optional. Connect a normally open button between **D10 and
GND**. For a normally closed mushroom switch, set `ESTOP_NC = true` in
`sketch/sketch.ino`. With that setting, a broken wire also triggers the stop.

## First run

1. Deploy it: `python3 tools/deploy.py tv_tracker --board <name>`.
2. To reuse scissor_motors' saved positions, limits and calibration, copy its data folder
   before the first start:
   `python3 tools/deploy.py --board <name> --cmd "mkdir -p /home/arduino/ArduinoApps/tv_tracker && cp -rn /home/arduino/ArduinoApps/scissor_motors/data /home/arduino/ArduinoApps/tv_tracker/"`
   The two apps then keep **separate** saved positions. Only run one at a time. If you
   move the lifts with the other app, set the limits again.
3. Otherwise, set the limits on the Manual page:
   1. Tick Free jog.
   2. Jog to the collapsed end and press Set lower limit.
   3. Jog to the far end and press Set upper limit.
   4. Untick Free jog.
4. Switch to **Tracking**. If the TV turns away from you, tick *Reverse tracking direction*.

## Settings (`python/config.py`, tracking section)

| Setting | Default | Meaning |
|---|---|---|
| `CAMERA_HFOV_DEG` | 120 | Macally MZoomCam's advertised field of view. If the TV overshoots, lower it; if it undershoots, raise it. |
| `CAMERA_ON_TV` | True | The camera turns with the TV. Set False if it's fixed to the wall or stand. |
| `SMOOTHING` | 0.5 | 0..1. Lower is smoother but slower to react. |
| `DEADBAND_DEG` | 3 | How far off centre the person must be before a still TV turns. |
| `TRACK_LIMIT_DEG` | 30 | Most the TV turns either way while tracking. |
| `TRACK_SPEED_MM_S` | 4 | Top nut speed while tracking. |

The model runs on ONNX Runtime. If that won't install on the board, delete the
`onnxruntime` line from `python/requirements.txt`. The tracker then runs the same model with
the board's OpenCV, at about half the speed. Don't add opencv to `requirements.txt`: the
board already has it, and listing it breaks the install.

To make a different model size: `python3 export_model.py 224 384` (needs `ultralytics`).
