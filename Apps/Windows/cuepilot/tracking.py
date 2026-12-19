"""Low-latency smoothing and the cursor-aim learner."""
from __future__ import annotations

import math
from collections import deque


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


class OneEuroAngle:
    """One-euro filter on an angle (radians): steady when still, no lag when moving."""

    def __init__(self, min_cutoff: float = 1.5, beta: float = 0.6, d_cutoff: float = 2.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x = None
        self.dx = 0.0
        self.t = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def reset(self) -> None:
        self.x = None
        self.t = None

    def __call__(self, x: float, t: float) -> float:
        if self.x is None or self.t is None or t <= self.t:
            self.x, self.t, self.dx = x, t, 0.0
            return x
        dt = t - self.t
        d = wrap(x - self.x) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        self.dx = a_d * d + (1 - a_d) * self.dx
        cutoff = self.min_cutoff + self.beta * abs(self.dx)
        a = self._alpha(cutoff, dt)
        self.x = wrap(self.x + a * wrap(x - self.x))
        self.t = t
        return self.x


class SnapAngle:
    """Follows real moves at once, irons out sub-threshold jitter.

    Measured aim noise is a few hundredths of a degree, so a lagging low-pass
    filter only costs latency. Changes above `snap_deg` pass straight through;
    smaller ones are averaged.
    """

    def __init__(self, snap_deg: float = 0.15, alpha: float = 0.35):
        self.snap = math.radians(snap_deg)
        self.alpha = alpha
        self.x = None

    def reset(self) -> None:
        self.x = None

    def __call__(self, x: float, t: float = 0.0) -> float:
        if self.x is None or abs(wrap(x - self.x)) > self.snap:
            self.x = x
        else:
            self.x = wrap(self.x + self.alpha * wrap(x - self.x))
        return self.x


class CursorAimLearner:
    """Learns whether the game points the cue at (or away from) the mouse.

    Each visual aim reading is compared with the cue-ball-to-cursor angle at
    the frame's capture time. Once readings agree, the overlay can follow the
    mouse directly, at render rate, with no capture latency.
    """

    def __init__(self, window: int = 12, agree_deg: float = 0.6, drop_deg: float = 2.0):
        self.hist = deque(maxlen=window)
        self.cursor = deque(maxlen=240)  # (t, x, y)
        self.agree = math.radians(agree_deg)
        self.drop = math.radians(drop_deg)
        self.mode = None  # None | "toward" | "away"

    def add_cursor(self, t: float, x: float, y: float) -> None:
        self.cursor.append((t, x, y))

    def cursor_at(self, t: float):
        best = None
        for s in reversed(self.cursor):
            if s[0] <= t:
                best = s
                break
        return best

    def observe(self, t_capture: float, cue_screen, aim_angle: float, min_dist: float) -> None:
        s = self.cursor_at(t_capture)
        if s is None:
            return
        dx, dy = s[1] - cue_screen[0], s[2] - cue_screen[1]
        if math.hypot(dx, dy) < min_dist:
            return
        ca = math.atan2(dy, dx)
        self.hist.append((abs(wrap(aim_angle - ca)), abs(wrap(aim_angle - ca - math.pi))))
        if len(self.hist) < 6:
            return
        fwd = sorted(h[0] for h in self.hist)[len(self.hist) // 2]
        back = sorted(h[1] for h in self.hist)[len(self.hist) // 2]
        if self.mode is None:
            if fwd < self.agree:
                self.mode = "toward"
            elif back < self.agree:
                self.mode = "away"
        else:
            err = fwd if self.mode == "toward" else back
            if err > self.drop:
                self.mode = None
                self.hist.clear()

    def angle(self, cue_screen, cursor) -> float | None:
        if self.mode is None:
            return None
        a = math.atan2(cursor[1] - cue_screen[1], cursor[0] - cue_screen[0])
        return a if self.mode == "toward" else wrap(a + math.pi)
