"""Window capture through Windows Graphics Capture (windows-capture).

WGC captures one window's own pixels, even when other windows (including
our overlay) are on top of it, so the overlay never feeds back into the
analysis and needs no capture exclusion.
"""
from __future__ import annotations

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


class WindowCapture:
    def __init__(self, hwnd: int, border: bool = False):
        from windows_capture import WindowsCapture

        self.hwnd = hwnd
        self._lock = threading.Condition()
        self._latest: Frame | None = None
        self._seq = 0
        self.closed = False
        self.size_mismatch = None
        kw = dict(cursor_capture=False, window_hwnd=hwnd)
        try:
            self._cap = WindowsCapture(draw_border=border, **kw)
        except Exception:
            self._cap = WindowsCapture(**kw)
        cap = self._cap

        @cap.event
        def on_frame_arrived(frame, control):
            if self.closed:
                control.stop()
                return
            buf = frame.frame_buffer
            img = cv2.cvtColor(buf, cv2.COLOR_BGRA2BGR)
            fb = winapi.frame_bounds(hwnd)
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
        if self._control is not None:
            try:
                self._control.stop()
            except Exception:
                pass

    def wait(self, after_seq: int, timeout: float = 0.5) -> Frame | None:
        with self._lock:
            if self._latest is None or self._latest.seq <= after_seq:
                self._lock.wait(timeout)
            f = self._latest
        return f if f is not None and f.seq > after_seq else None
