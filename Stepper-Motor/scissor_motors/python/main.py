"""Scissor-lift bench test, Arduino UNO Q (Linux side).

Runs the same command console as the Raspberry Pi version (console.py) behind a web
page (web_ui brick, port 7000): live positions, jog buttons, STOP, and a command box
that takes every motor_test.py command. Motors are stepped by sketch/sketch.ino.

Off-board test with a fake sketch and a keyboard prompt:  python3 main.py --fake
"""
from __future__ import annotations

import os
import queue
import signal
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import config                                     # noqa: E402
from console import Console                      # noqa: E402
from scissor_kinematics import from_config       # noqa: E402
from unoq_stepper import FakeSketch, connect, home, move_to  # noqa: E402

DATA_DIR = os.path.join(HERE, "..", "data")      # persists on the board between runs


def build(call=None):
    lift = from_config()
    mcu, motors = connect(lift.max_steps, call=call)
    console = Console(motors, move_to, home, lift,
                      state_file=os.path.join(DATA_DIR, "motor_state.json"),
                      calibration_dir=os.path.join(DATA_DIR, "calibration"),
                      stop=lambda: mcu.cmd("stop"))
    return mcu, motors, console, lift


def status_message(st, motors, lift, console):
    spm = config.STEPS_PER_MM
    ranges = [(console.ext(m, m.min_steps), console.ext(m, m.max_steps)) for m in motors.values()]
    return {
        "busy": st["busy"],
        "motors": [{
            "name": m.name,
            "steps": st["pos"][m.index],
            "nut_mm": round(st["pos"][m.index] / spm, 2),
            "ext_mm": round(console.ext(m, st["pos"][m.index]), 1),
            "cal_mode": console.cal[m.name].mode,
            "cal_problem": console.cal[m.name].problem,
            "cal": [{"steps": s, "nut_mm": round(s / spm, 2), "measured": meas,
                     "model": round(lift.extension_from_steps(s), 1)} for s, meas in console.cal[m.name].points],
            "enabled": bool(st["enabled"][m.index]),
            "min": m.min_steps, "max": m.max_steps,
            "min_mm": round(m.min_steps / spm, 2), "max_mm": round(m.max_steps / spm, 2),
            "soft": m.limits_enabled,
            "inverted": getattr(m, "inverted", False),
            "limit": {-1: "none", 0: "open", 1: "HIT"}[st["limit"][m.index]],
        } for m in motors.values()],
        "tilt": console.tilt_status({m.name: st["pos"][m.index] for m in motors.values()}, check_pose=not st["busy"]),
        "speed": console.speed_mm_s, "accel": console.accel_mm_s2,
        "speed_limit": config.SPEED_LIMIT_MM_S,
        "range": [round(min(r[0] for r in ranges), 1), round(max(r[1] for r in ranges), 1)],
    }


def run_web():
    from arduino.app_bricks.web_ui import WebUI
    from arduino.app_utils import App

    ui = WebUI()
    mcu, motors, console, lift = build()
    console.out = lambda text: ui.send_message("output", {"text": text})
    commands: queue.Queue[str] = queue.Queue()

    last_push = [0.0]

    def push_status(st):   # called on every status poll (also during moves); throttled
        now = time.monotonic()
        if now - last_push[0] >= 0.15 or not st["busy"]:
            last_push[0] = now
            ui.send_message("status", status_message(st, motors, lift, console))

    mcu.on_status = push_status
    console.load_state()
    console.banner()

    def on_command(sid, data):
        line = str((data or {}).get("line", "")).strip()
        if not line:
            return
        if line.lower() == "stop":       # handled right away so it can interrupt a running move
            mcu.cmd("stop")
            console.out("stopping")
        else:
            commands.put(line)

    ui.on_connect(lambda sid: commands.put(""))   # empty command -> just refresh the status
    ui.on_message("command", on_command)

    def loop():
        try:
            line = commands.get(timeout=0.5)
        except queue.Empty:
            return
        if line:
            console.out(f"> {line}")
            if line.split()[0].lower() in ("quit", "exit", "q"):
                console.out("(the app keeps running; stop it from App Lab)")
            else:
                console.execute(line)
        mcu.status()   # push fresh status to the page

    try:
        App.run(user_loop=loop)
    finally:
        console.shutdown()


def run_fake():
    mcu, motors, console, lift = build(call=FakeSketch())
    console.load_state()
    console.banner()
    try:
        while True:
            try:
                line = input("> ")
            except EOFError:
                break
            if not console.execute(line):
                break
    finally:
        console.shutdown()


if __name__ == "__main__":
    sys.stdout.reconfigure(line_buffering=True)               # show log lines immediately
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))     # app stop -> drivers disabled
    if "--fake" in sys.argv:
        run_fake()
    else:
        run_web()
