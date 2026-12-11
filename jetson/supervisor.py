#!/usr/bin/env python3
"""Wait for a fresh X+RT hold before starting the PROOF controller."""

import argparse
import fcntl
import os
from pathlib import Path
import select
import signal
import struct
import subprocess
import time


ROOT = Path(__file__).resolve().parent.parent
EVENT = struct.Struct("<IhBB")
LT = (0x02, 2)
RT = (0x02, 5)
X = (0x01, 2)
TRIGGER_THRESHOLD = -10000
HOLD_SECONDS = 0.3
JSIOCGAXMAP = 0x80406A32
JSIOCGBTNMAP = 0x84006A34


class StartChord:
    def __init__(self):
        self.controls = {LT: None, RT: None, X: None}
        self.armed = False
        self.held_since = None

    def read_events(self, data):
        for _, value, kind, number in EVENT.iter_unpack(data):
            control = (kind & 0x7f, number)
            if control in self.controls:
                if kind & 0x80:
                    self.armed = False
                    self.held_since = None
                self.controls[control] = value != 0 if control == X else value > TRIGGER_THRESHOLD

    def ready(self, now, idle):
        lt, rt, x = (self.controls[control] for control in (LT, RT, X))
        if not idle or (lt and rt and x):
            self.armed = False
        elif lt is False and rt is False and x is False:
            self.armed = True
        if not self.armed or lt is not False or not rt or not x:
            self.held_since = None
            return False
        if self.held_since is None:
            self.held_since = now
        if now - self.held_since < HOLD_SECONDS:
            return False
        self.armed = False
        self.held_since = None
        return True


def open_gamepad():
    for path in sorted(Path("/dev/input").glob("js[0-9]*")):
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_CLOEXEC)
        except OSError:
            continue
        try:
            axes = bytearray(64)
            buttons = bytearray(1024)
            fcntl.ioctl(fd, JSIOCGAXMAP, axes)
            fcntl.ioctl(fd, JSIOCGBTNMAP, buttons)
            x_code = struct.unpack_from("=H", buttons, X[1] * 2)[0]
            if (axes[LT[1]], axes[RT[1]], x_code) == (0x02, 0x05, 0x133):
                return path, fd
        except OSError:
            pass
        os.close(fd)
    return None


def poll_events(fd, chord):
    if not select.select([fd], [], [], 0.05)[0]:
        return
    while True:
        try:
            data = os.read(fd, EVENT.size * 32)
        except BlockingIOError:
            return
        if not data or len(data) % EVENT.size:
            raise OSError("joystick stopped returning complete events")
        chord.read_events(data)


def supervise(dry_run):
    stopping = False

    def stop(_signal, _frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    gamepad = None
    child = None
    print("Waiting for an Xbox-compatible gamepad; hold X+RT for 0.3 s to start PROOF.", flush=True)
    try:
        while not stopping:
            if child is not None and child.poll() is not None:
                print(f"PROOF session exited (code {child.returncode}).", flush=True)
                child = None
            if gamepad is None:
                gamepad = open_gamepad()
                if gamepad is None:
                    time.sleep(0.5)
                    continue
                path, fd = gamepad
                chord = StartChord()
                print(f"Watching {path} for X+RT.", flush=True)
            try:
                poll_events(fd, chord)
            except OSError as error:
                print(f"Gamepad disconnected: {path} ({error}).", flush=True)
                os.close(fd)
                gamepad = None
                continue
            if stopping or not chord.ready(time.monotonic(), idle=child is None):
                continue
            if dry_run:
                print(f"X+RT detected on {path} (dry run).", flush=True)
                continue
            print(f"X+RT detected on {path}; starting PROOF.", flush=True)
            child = subprocess.Popen(
                ["/bin/bash", str(ROOT / "jetson" / "run_real.sh")], cwd=ROOT,
                stdin=subprocess.DEVNULL, env=dict(os.environ, BPX_GAMEPAD=str(path)),
            )
    finally:
        if gamepad is not None:
            os.close(gamepad[1])
        if child is not None and child.poll() is None:
            child.terminate()
            child.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Recognize the shortcut without starting PROOF.")
    supervise(parser.parse_args().dry_run)
