"""Arduino UNO Q motor backend: same interface as ../../stepper.py, but the step pulses
are generated in real time by sketch/sketch.ino on the STM32. Python just sends
commands over Bridge and polls for completion.
"""
from __future__ import annotations

import threading
import time


class MCU:
    """Text-command link to sketch.ino (`Bridge.call("motor", line)`)."""

    def __init__(self, call=None):
        if call is None:
            from arduino.app_utils import Bridge
            call = lambda line: Bridge.call("motor", line)  # noqa: E731
        self._call = call
        self._lock = threading.Lock()
        self.motors: list[UnoQStepper] = []
        self.on_status = None   # optional callback(status dict), e.g. to update a web page

    def cmd(self, line: str) -> list[str]:
        with self._lock:
            reply = str(self._call(line))
        if not reply.startswith("ok"):
            raise RuntimeError(f"MCU: {reply}")
        return reply.split()[1:]

    def status(self) -> dict:
        f = [int(x) for x in self.cmd("status")]
        st = {"busy": bool(f[0]), "pos": f[1:3], "limit": f[3:5], "enabled": f[5:7],
              "halted": f[7], "max_late_us": f[8]}
        for m in self.motors:
            m._position = st["pos"][m.index]
            m.enabled = bool(st["enabled"][m.index])
        if self.on_status:
            self.on_status(st)
        return st

    def wait_idle(self, poll: float = 0.02) -> dict:
        while True:
            st = self.status()
            if not st["busy"]:
                return st
            time.sleep(poll)


class UnoQStepper:
    def __init__(self, mcu: MCU, index: int, name: str, max_steps: int):
        self.mcu, self.index, self.name = mcu, index, name
        self.min_steps, self.max_steps = 0, max_steps
        self.limits_enabled = True
        self.enabled = False
        self._position = 0
        self._inverted = False

    @property
    def inverted(self) -> bool:
        """True if the DIR pin is flipped, so "+" steps turn the motor the other way."""
        return self._inverted

    @inverted.setter
    def inverted(self, on: bool):
        self.mcu.cmd(f"inv {self.index} {int(bool(on))}")
        self._inverted = bool(on)

    @property
    def position(self) -> int:
        return self._position

    @position.setter
    def position(self, steps: int):
        self.mcu.cmd(f"setpos {self.index} {int(steps)}")
        self._position = int(steps)

    def enable(self):
        self.mcu.cmd(f"en {self.index} 1")
        self.enabled = True

    def disable(self):
        self.mcu.cmd(f"en {self.index} 0")
        self.enabled = False

    def at_limit(self) -> bool:
        return self.mcu.status()["limit"][self.index] == 1

    def has_limit_switch(self) -> bool:
        return self.mcu.status()["limit"][self.index] != -1

    def check_target(self, target: int):
        if self.limits_enabled and not self.min_steps <= target <= self.max_steps:
            raise ValueError(f"motor {self.name}: target {target} outside soft limits "
                             f"{self.min_steps}..{self.max_steps}")


def connect(max_steps: int, call=None, wait_s: float = 30.0) -> tuple[MCU, dict[str, UnoQStepper]]:
    """Link to the sketch. Retries for wait_s seconds: at app start the Python side can
    come up before the freshly flashed sketch has registered its Bridge function."""
    mcu = MCU(call)
    mcu.motors = [UnoQStepper(mcu, 0, "a", max_steps), UnoQStepper(mcu, 1, "b", max_steps)]
    deadline = time.monotonic() + wait_s
    while True:
        try:
            mcu.status()   # sync cached positions/enables with the sketch
            break
        except Exception as e:
            if time.monotonic() > deadline:
                raise RuntimeError(f"sketch not answering on Bridge: {e}") from e
            time.sleep(0.5)
    return mcu, {m.name: m for m in mcu.motors}


def move_to(targets: dict[UnoQStepper, int], max_speed: float, accel: float,
            stop_on_limit: bool = True, poll: float = 0.02) -> dict:
    """Move motors to absolute targets together (blocking). Same contract as stepper.move_to."""
    if not targets:
        return {"stopped": [], "max_late_ms": 0.0}
    mcu = next(iter(targets)).mcu
    goal = [m.position for m in mcu.motors]
    for m, t in targets.items():
        m.check_target(t)
        goal[m.index] = int(t)
    mcu.cmd(f"move {goal[0]} {goal[1]} {max_speed:.3f} {accel:.3f} {int(stop_on_limit)}")
    try:
        st = mcu.wait_idle(poll)
    except BaseException:
        mcu.cmd("stop")       # Ctrl+C, dropped connection, ...: decelerate rather than run on
        mcu.wait_idle(poll)
        raise
    return {"stopped": [m for m in mcu.motors if st["halted"] & (1 << m.index)],
            "max_late_ms": st["max_late_us"] / 1000}


def home(motors: list[UnoQStepper], speed: float, backoff_steps: int) -> None:
    """Drive motors toward their limit switches, set zero there, then back off."""
    for m in motors:
        if not m.has_limit_switch():
            raise RuntimeError(f"motor {m.name} has no limit switch configured in sketch.ino; use 'zero'")
    saved = {m: m.limits_enabled for m in motors}
    try:
        for m in motors:
            m.limits_enabled = False
            m.position = 0
        search = -int(max(m.max_steps for m in motors) * 1.1) - backoff_steps
        result = move_to({m: search for m in motors}, speed, speed * 10, stop_on_limit=True)
        missed = [m.name for m in motors if m not in result["stopped"]]
        if missed:
            raise RuntimeError(f"limit switch never triggered on motor(s) {', '.join(missed)}")
        for m in motors:
            m.position = 0
        move_to({m: backoff_steps for m in motors}, speed, speed * 10, stop_on_limit=False)
    finally:
        for m, was in saved.items():
            m.limits_enabled = was


class FakeSketch:
    """Stand-in for sketch.ino for testing off-board: moves finish instantly.

    switch_at={index: position} simulates a limit switch closed at or below that position.
    """

    def __init__(self, switch_at: dict[int, int] | None = None):
        self.pos, self.en, self.halted = [0, 0], [0, 0], 0
        self.switch_at = switch_at or {}

    def _hit(self, i):
        return i in self.switch_at and self.pos[i] <= self.switch_at[i]

    def __call__(self, line: str) -> str:
        w = line.split()
        if w[0] == "status":
            lim = [(1 if self._hit(i) else 0) if i in self.switch_at else -1 for i in range(2)]
            return f"ok 0 {self.pos[0]} {self.pos[1]} {lim[0]} {lim[1]} {self.en[0]} {self.en[1]} {self.halted} 0"
        if w[0] == "en":
            self.en[int(w[1])] = int(w[2])
        elif w[0] == "setpos":
            self.pos[int(w[1])] = int(w[2])
        elif w[0] == "inv":
            pass
        elif w[0] == "move":
            targets, lim = [int(w[1]), int(w[2])], int(w[5])
            self.halted = 0
            for i, t in enumerate(targets):
                if t != self.pos[i] and not self.en[i]:
                    return f"err motor {'ab'[i]} disabled"
            for i, t in enumerate(targets):
                if lim and t < self.pos[i] and i in self.switch_at and t < self.switch_at[i]:
                    self.pos[i] = min(self.pos[i], self.switch_at[i])
                    self.halted |= 1 << i
                else:
                    self.pos[i] = t
        elif w[0] not in ("stop", "halt"):
            return f"err unknown command: {line}"
        return "ok"
