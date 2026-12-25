"""Capture through Windows Graphics Capture (windows-capture).

A target is a window, a whole screen, or a box on a screen.

Window capture reads that window's own pixels, even with other windows
(our overlay included) on top of it. Screen capture sees everything on the
monitor, so there the overlay is marked "exclude from capture" instead.
"""
from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np

from . import winapi


@dataclass
class Frame:
    image: np.ndarray        # BGR, frame pixels
    origin: tuple            # screen px of image (0, 0) when the frame arrived
    qpc: int                 # WGC SystemRelativeTime (100 ns)
    arrived: float           # perf_counter at arrival
    seq: int


@dataclass(frozen=True)
class Target:
    hwnd: int = 0            # window to capture, or 0 for a screen
    monitor: int = 0         # 1-based, in winapi.monitors() order
    rect: tuple | None = None  # box on that monitor (screen px), None = all of it

    @staticmethod
    def window(hwnd: int) -> "Target":
        return Target(hwnd=int(hwnd))

    @staticmethod
    def screen(index: int) -> "Target":
        if not 1 <= index <= len(winapi.monitors()):
            raise ValueError(f"no screen {index}")
        return Target(monitor=index)

    @staticmethod
    def region(x0, y0, x1, y1) -> "Target":
        """A box in screen px; it belongs to the monitor under its centre."""
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        for i, (_, (l, t, r, b), _dpi) in enumerate(winapi.monitors(), 1):
            if l <= cx < r and t <= cy < b:
                box = max(x0, l), max(y0, t), min(x1, r), min(y1, b)
                if box[2] - box[0] < 80 or box[3] - box[1] < 80:
                    raise ValueError("that box is too small")
                return Target(monitor=i, rect=tuple(int(v) for v in box))
        raise ValueError("that box is on no screen")

    @property
    def name(self) -> str:
        if self.hwnd:
            return winapi.title(self.hwnd) or "Window"
        if self.rect:
            return f"Box {self.rect[2] - self.rect[0]} × {self.rect[3] - self.rect[1]} on screen {self.monitor}"
        return f"Screen {self.monitor}"

    @property
    def key(self) -> str:
        """Name a game's learned physics is stored under."""
        return (winapi.title(self.hwnd).split(" - ")[0].strip() if self.hwnd else "") or "default"

    def bounds(self):
        """Where the captured picture is on screen right now, or None."""
        if self.hwnd:
            return winapi.frame_bounds(self.hwnd)
        m = winapi.monitors()
        return self.rect or (m[self.monitor - 1][1] if self.monitor <= len(m) else None)

    def alive(self) -> bool:
        return winapi.is_window(self.hwnd) if self.hwnd else self.monitor <= len(winapi.monitors())

    def in_front(self) -> bool:
        """Is the game what the player is looking at? Our own panel counts."""
        if not self.hwnd:
            return True
        if winapi.is_minimized(self.hwnd):
            return False
        f = winapi.foreground_root()
        return f == self.hwnd or (f != 0 and winapi.window_pid(f) == os.getpid())


# Stopping a capture from another thread can deadlock or crash inside the
# library. Ours stop themselves on their next frame, and are kept alive here
# until they have.
_stopping: list = []


class Capture:
    def __init__(self, target: Target, border: bool = False):
        from windows_capture import WindowsCapture

        self.target = target
        self._lock = threading.Condition()
        self._latest: Frame | None = None
        self._seq = 0
        self.closed = False
        self.size_mismatch = None
        kw = dict(cursor_capture=False)
        kw.update(window_hwnd=target.hwnd) if target.hwnd else kw.update(monitor_index=target.monitor)
        try:
            self._cap = WindowsCapture(draw_border=border, **kw)
        except Exception:
            self._cap = WindowsCapture(**kw)
        cap = self._cap
        crop = None
        if target.rect:
            ml, mt = winapi.monitors()[target.monitor - 1][1][:2]
            l, t, r, b = target.rect
            crop = (slice(t - mt, b - mt), slice(l - ml, r - ml))

        @cap.event
        def on_frame_arrived(frame, control):
            if self.closed:
                control.stop()
                return
            buf = frame.frame_buffer
            img = cv2.cvtColor(buf[crop] if crop else buf, cv2.COLOR_BGRA2BGR)
            fb = target.bounds()
            origin = (fb[0], fb[1]) if fb else (0, 0)
            if fb and (fb[2] - fb[0], fb[3] - fb[1]) != (img.shape[1], img.shape[0]):
                self.size_mismatch = ((fb[2] - fb[0], fb[3] - fb[1]), (img.shape[1], img.shape[0]))
            with self._lock:
                self._seq += 1
                self._latest = Frame(img, origin, int(frame.timespan), time.perf_counter(), self._seq)
                self._lock.notify_all()

        @cap.event
        def on_closed():
            self.closed = True
            with self._lock:
                self._lock.notify_all()

        self._control = None

    def start(self) -> None:
        self._control = self._cap.start_free_threaded()

    def stop(self) -> None:
        self.closed = True
        with self._lock:
            self._lock.notify_all()
        if self._control is not None:
            _stopping[:] = [x for x in _stopping if not x[1].is_finished()] + [(self._cap, self._control)]

    @property
    def latest(self) -> Frame | None:
        return self._latest

    def wait(self, after_seq: int, timeout: float = 0.5) -> Frame | None:
        with self._lock:
            if self._latest is None or self._latest.seq <= after_seq:
                self._lock.wait(timeout)
            f = self._latest
        return f if f is not None and f.seq > after_seq else None


def find_game(net=None) -> Target | None:
    """Look over every open window and screen for a pool table."""
    from .boardnet import BoardNet
    net = net or BoardNet()
    me = os.getpid()
    shots = [(m[1], winapi.grab_screen(m[1])) for m in winapi.monitors()]
    best = None

    def look(img, x, y):
        nonlocal best
        f = net.find(img)
        rd = net.read(img, f[0]) if f is not None else None
        if rd is None or rd.line_conf < 0.4 or len(rd.pockets) < 4 or not rd.balls:
            return
        cue = any(b[2] == "cue" for b in rd.balls)
        side = float(np.linalg.norm(rd.quad[1] - rd.quad[0]))
        score = rd.line_conf * (1.0 if cue else 0.5) * min(1.0, side / 300) * min(1.0, len(rd.pockets) / 6)
        if best is None or score > best[0]:
            c = rd.quad.mean(axis=0) + (x, y)
            best = (score, c)

    for hwnd, _, (l, t, r, b) in winapi.list_windows():
        if winapi.window_pid(hwnd) == me or winapi.is_minimized(hwnd):
            continue
        for (ml, mt, mr, mb), img in shots:
            x0, y0, x1, y1 = max(l, ml), max(t, mt), min(r, mr), min(b, mb)
            if x1 - x0 < 200 or y1 - y0 < 150:
                continue
            if winapi.window_at((x0 + x1) // 2, (y0 + y1) // 2) != hwnd:
                continue                                     # something else covers it
            look(img[y0 - mt:y1 - mt, x0 - ml:x1 - ml], x0, y0)
    if best is None or best[0] < 0.35:
        for (ml, mt, _, _), img in shots:
            look(img, ml, mt)
    if best is None:
        return None
    h = winapi.window_at(*best[1])
    if h and winapi.window_pid(h) != me and any(h == w[0] for w in winapi.list_windows()):
        return Target.window(h)
    for i, (_, (l, t, r, b), _d) in enumerate(winapi.monitors(), 1):
        if l <= best[1][0] < r and t <= best[1][1] < b:
            return Target.screen(i)
    return None
