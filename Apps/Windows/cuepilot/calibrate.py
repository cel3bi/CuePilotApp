"""Learn a game's hidden physics from the shots the player takes.

Games do not always bounce a ball where the drawn cushion is, and their
collision size can differ from the drawn ball. Both shift the predicted
lines. The observer watches each shot through the same detections the
overlay uses and estimates, in ball radii:

  bounce_inset   distance from the drawn cushion nose to where the ball
                 centre actually reflects (geometry says 1.0)
  contact        centre distance at ball-ball contact (geometry says 2.0)
  rebound        how much of its speed into the cushion a ball keeps, next to
                 its speed along it: 1.0 is a mirror angle, less leaves flatter
  lean           how far the picture of a raised stick turns away from the
                 shot in 3D games (see aimline.lean)

Estimates are robust medians over shots and are stored per game in
%APPDATA%/CuePilot/profiles.json.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field

import numpy as np

from .aimline import lean
from .geometry import Table

PROFILE_PATH = os.path.join(os.environ.get("APPDATA", os.path.expanduser("~")), "CuePilot", "profiles.json")


@dataclass
class Profile:
    bounce_inset: list = field(default_factory=list)   # observations, in R
    contact: list = field(default_factory=list)        # observations, in R
    lean: list = field(default_factory=list)           # (lean, stick minus shot, radians)
    rebound: list = field(default_factory=list)        # observations

    def value(self, key: str, default: float, min_n: int = 3):
        obs = getattr(self, key)
        if len(obs) < min_n:
            return default
        v = np.array(obs[-40:], float)
        m = float(np.median(v))
        # where spin or speed decides it, shots disagree by more than the value differs from
        # the default, and no one number helps
        return m if np.median(np.abs(v - m)) < abs(m - default) else default

    def to_json(self):
        return {"bounce_inset": [round(v, 4) for v in self.bounce_inset[-200:]],
                "contact": [round(v, 4) for v in self.contact[-200:]],
                "rebound": [round(v, 4) for v in self.rebound[-200:]],
                "lean": [[round(a, 4), round(b, 5)] for a, b in self.lean[-60:]]}


def load_profiles() -> dict:
    try:
        with open(PROFILE_PATH, encoding="utf-8") as f:
            raw = json.load(f)
        return {k: Profile(v.get("bounce_inset", []), v.get("contact", []), v.get("lean", []), v.get("rebound", [])) for k, v in raw.items()}
    except (OSError, ValueError):
        return {}


def save_profiles(profiles: dict) -> None:
    os.makedirs(os.path.dirname(PROFILE_PATH), exist_ok=True)
    tmp = PROFILE_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({k: p.to_json() for k, p in profiles.items()}, f, indent=1)
    os.replace(tmp, PROFILE_PATH)


def apply_profile(table: Table, prof: Profile | None) -> None:
    if prof is None:
        return
    table.bounce_inset = prof.value("bounce_inset", 1.0) * table.R
    table.contact = prof.value("contact", 2.0) * table.R
    table.rebound = prof.value("rebound", 1.0)


def _fit_line(pts: np.ndarray):
    c = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - c)
    return c, vt[0]


def _legs(p: np.ndarray, first, off: float, reach: float):
    """Split a ball's track into straight legs: (point, direction, start, end)
    with end inclusive. Fast balls are only seen every few ball widths, so a
    leg is only the points that line up, and a turn falls between two of them.
    first: direction of the first leg when it's known (the aim), else None."""
    out, i, n = [], 0, len(p)
    while i < n - 1:
        c, d, k = p[i], first if i == 0 else None, i + 1
        while k < n:
            if i == 0 and first is not None:
                q = p[k] - c
                if abs(q[0] * d[1] - q[1] * d[0]) > off or q @ d < -off:
                    break
            else:
                a, u = _fit_line(p[i:k + 1])
                q = p[i:k + 1] - a
                if np.abs(q[:, 0] * u[1] - q[:, 1] * u[0]).max() > off or (k > i + 1 and (p[k] - p[k - 1]) @ (p[k - 1] - p[i]) < -off * off):
                    break
                c, d = a, u * (1 if u @ (p[k] - p[i]) >= 0 else -1)
            k += 1
        known = i == 0 and first is not None
        if d is not None and (known or (k - i >= 3 and np.hypot(*(p[k - 1] - p[i])) > reach)):
            out.append((c, d, i, k - 1))
        i = k if k > i + 1 or known else i + 1
    return out


class ShotObserver:
    """Feed it every analysed frame; it reports observations after each shot."""

    IDLE, AIMING, MOVING = range(3)

    def __init__(self):
        self.state = self.IDLE
        self.snapshot = None   # (cue centre, object centres, aim direction) in table units, stick angle on screen
        self.track = []        # cue ball centres (table units) while moving
        self.around = []
        self.obj_tracks = {}   # index -> list of centres
        self.still = 0
        self.last = None

    def feed(self, table: Table, cue_img, objects_img, aim_angle_img, R_px: float, stick_img=None):
        """Returns a dict of new observations when a shot finishes, else None."""
        if table is None or cue_img is None:
            return None
        cue = table.to_table(np.asarray(cue_img, float))
        objs = [table.to_table(np.asarray(o, float)) for o in objects_img]
        R = table.R
        if self.state in (self.IDLE, self.AIMING):
            if aim_angle_img is not None:
                tip = table.to_table(np.asarray(cue_img, float) + 10 * np.array([math.cos(aim_angle_img), math.sin(aim_angle_img)]))
                a = tip - cue
                self.snapshot = (cue, objs, a / np.linalg.norm(a), stick_img)
                self.state = self.AIMING
            elif self.state == self.AIMING and self.snapshot is not None:
                if np.linalg.norm(cue - self.snapshot[0]) > 0.6 * R:
                    self.state = self.MOVING
                    self.track = [self.snapshot[0], cue]
                    self.around = [self.snapshot[1], objs]     # the other balls at each point
                    self.obj_tracks = {i: [(0, o)] for i, o in enumerate(self.snapshot[1])}
                    self.still = 0
            return None
        # moving
        self.track.append(cue)
        self.around.append(objs)
        snap_objs = self.snapshot[1]
        f = len(self.track) - 1
        for i, o0 in enumerate(snap_objs):
            if not objs:
                break
            prev = self.obj_tracks[i][-1][1]
            d = [np.linalg.norm(o - prev) for o in objs]
            j = int(np.argmin(d))
            if d[j] < 6 * R and np.linalg.norm(objs[j] - cue) > 1.2 * R:
                self.obj_tracks[i].append((f, objs[j]))
        moved = np.linalg.norm(self.track[-1] - self.track[-2]) > 0.05 * R
        self.still = 0 if moved else self.still + 1
        if self.still >= 8 or len(self.track) > 900 or (self.still >= 2 and aim_angle_img is not None):
            obs = self._solve(table)
            self.state = self.IDLE
            self.snapshot = None
            return obs
        return None

    def _solve(self, table: Table) -> dict:
        R, L, W = table.R, table.L, table.W
        cue0, objs0, aim, stick = self.snapshot
        tr = np.array(self.track)
        out = {"bounce_inset": [], "contact": [], "lean": [], "rebound": []}
        # --- where the cue ball really went, against where the stick seemed to point
        free = _legs(tr, None, 0.12 * R, 6 * R)
        if stick is not None and free and free[0][2] == 0 and free[0][3] >= 4:
            c, e = table.to_img(cue0), table.to_img(cue0 + 10 * R * free[0][1])
            off = stick - math.atan2(e[1] - c[1], e[0] - c[0])
            off = math.atan2(math.sin(off), math.cos(off))
            if abs(off) < math.radians(4):
                out["lean"].append((lean(c, stick, table.corners_px), off))
        # --- cushion bounces: two straight legs meeting near a rail
        legs = _legs(tr, aim, 0.12 * R, 2.5 * R)
        for (c1, u, a1, b1), (c2, v, a2, b2) in zip(legs[:-1], legs[1:]):
            det = u[1] * v[0] - u[0] * v[1]
            if a2 != b1 + 1 or abs(det) < 0.15:
                continue
            q = c2 - c1
            p = c1 + (q[1] * v[0] - q[0] * v[1]) / det * u
            # it turned after the last point of one leg and before the first of the next
            if (p - tr[b1]) @ u < -0.15 * R or (tr[a2] - p) @ v < -0.15 * R:
                continue
            dists = {"l": p[0], "r": L - p[0], "t": p[1], "b": W - p[1]}
            side, near = min(dists.items(), key=lambda kv: kv[1])
            a, out_way = (0 if side in "lr" else 1), (1 if side in "lt" else -1)
            if not 0.5 * R < near < 2.0 * R or u[a] * out_way > -0.2 or v[a] * out_way < 0.1 or u[1 - a] * v[1 - a] < 0:
                continue
            if any(np.hypot(*(k.center - p)) < 3.5 * R for k in table.pockets):
                continue                                        # may have clipped a pocket corner
            if any(np.hypot(*(o - p)) < 3 * R for objs in self.around[max(0, b1 - 1):a2 + 1] for o in objs):
                continue                                        # may have been a ball
            out["bounce_inset"].append(float(near / R))
            if min(abs(u[1 - a]), abs(v[1 - a])) > 0.2:
                # speed into the cushion before and after, next to the speed along it
                k = abs(v[a] / v[1 - a]) / abs(u[a] / u[1 - a])
                if 0.3 < k < 1.6:
                    out["rebound"].append(float(k))
        # --- contact distance: the first ball on the aim line, and the way it left
        hits = []
        for i, o in enumerate(objs0):
            q = o - cue0
            side = abs(q[0] * aim[1] - q[1] * aim[0])
            if q @ aim > 0 and side < 2.4 * R:
                hits.append((float(q @ aim) - math.sqrt(max(5.76 * R * R - side * side, 0.0)), i))
        if hits:
            i = min(hits)[1]
            o0, arr = objs0[i], np.array([q[1] for q in self.obj_tracks[i]])
            far = np.flatnonzero(np.hypot(*(arr - o0).T) > 0.5 * R)
            if len(far) >= 3:
                go = _legs(np.r_[[o0], arr[far[0]:]], None, 0.1 * R, 3 * R)
                if go and go[0][2] == 0 and go[0][3] >= 3:
                    ud = go[0][1]
                    det = aim[0] * ud[1] - aim[1] * ud[0]
                    if abs(det) > 0.25 and aim @ ud > 0:
                        q = o0 - cue0
                        D, t = (aim[0] * q[1] - aim[1] * q[0]) / det, (q[0] * ud[1] - q[1] * ud[0]) / det
                        near = min(t * aim[0] + cue0[0], L - t * aim[0] - cue0[0], t * aim[1] + cue0[1], W - t * aim[1] - cue0[1])
                        if t > 0 and near > 0.8 * R and 1.6 * R < D < 2.5 * R:
                            out["contact"].append(float(D / R))
        return out
