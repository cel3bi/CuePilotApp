"""Learn a game's hidden physics from the shots the player takes.

Games do not always bounce a ball where the drawn cushion is, and their
collision size can differ from the drawn ball. Both shift the predicted
lines. The observer watches each shot through the same detections the
overlay uses and estimates, in ball radii:

  bounce_inset   distance from the drawn cushion nose to where the ball
                 centre actually reflects (geometry says 1.0)
  contact        centre distance at ball-ball contact (geometry says 2.0)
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

    def value(self, key: str, default: float, min_n: int = 3):
        obs = getattr(self, key)
        if len(obs) < min_n:
            return default
        return float(np.median(obs[-40:]))

    def to_json(self):
        return {"bounce_inset": [round(v, 4) for v in self.bounce_inset[-200:]],
                "contact": [round(v, 4) for v in self.contact[-200:]],
                "lean": [[round(a, 4), round(b, 5)] for a, b in self.lean[-60:]]}


def load_profiles() -> dict:
    try:
        with open(PROFILE_PATH, encoding="utf-8") as f:
            raw = json.load(f)
        return {k: Profile(v.get("bounce_inset", []), v.get("contact", []), v.get("lean", [])) for k, v in raw.items()}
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


def _fit_line(pts: np.ndarray):
    c = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - c)
    return c, vt[0]


def _intersect(c1, d1, c2, d2):
    A = np.array([d1, -d2]).T
    if abs(np.linalg.det(A)) < 1e-6:
        return None
    t = np.linalg.solve(A, c2 - c1)
    return c1 + t[0] * d1


class ShotObserver:
    """Feed it every analysed frame; it reports observations after each shot."""

    IDLE, AIMING, MOVING = range(3)

    def __init__(self):
        self.state = self.IDLE
        self.snapshot = None   # (cue centre, object centres, aim direction) in table units, stick angle on screen
        self.track = []        # cue ball centres (table units) while moving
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
                    self.obj_tracks = {i: [(0, o)] for i, o in enumerate(self.snapshot[1])}
                    self.still = 0
            return None
        # moving
        self.track.append(cue)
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
        if self.still >= 8 or len(self.track) > 900:
            obs = self._solve(table)
            self.state = self.IDLE
            self.snapshot = None
            return obs
        return None

    def _solve(self, table: Table) -> dict:
        R, L, W = table.R, table.L, table.W
        cue0, objs0, aim, stick = self.snapshot
        tr = np.array(self.track)
        out = {"bounce_inset": [], "contact": [], "lean": []}
        # --- first object ball to move (frame index), and its track
        first = None
        for i, t in self.obj_tracks.items():
            frames = np.array([q[0] for q in t])
            arr = np.array([q[1] for q in t])
            mv = np.nonzero(np.linalg.norm(arr - arr[0], axis=1) > 0.3 * R)[0]
            if len(mv) and (first is None or frames[mv[0]] < first[1]):
                first = (i, int(frames[mv[0]]), arr[max(0, mv[0] - 1):])
        # cue ball segments: split the track where it turns
        seg_breaks = [0]
        for k in range(2, len(tr)):
            d1, d2 = tr[k - 1] - tr[k - 2], tr[k] - tr[k - 1]
            n1, n2 = np.linalg.norm(d1), np.linalg.norm(d2)
            if n1 > 0.05 * R and n2 > 0.05 * R and d1 @ d2 / (n1 * n2) < math.cos(math.radians(4)):
                seg_breaks.append(k - 1)
        seg_breaks.append(len(tr) - 1)
        # --- where the cue ball really went, against where the stick seemed to point
        run = tr[: seg_breaks[1] + 1]
        run = run[np.linalg.norm(run - run[0], axis=1) > 0.5 * R]
        if stick is not None and len(run) >= 4 and np.linalg.norm(run[-1] - run[0]) > 6 * R:
            _, d = _fit_line(run)
            d = d if d @ (run[-1] - run[0]) > 0 else -d
            c, e = table.to_img(cue0), table.to_img(cue0 + 10 * R * d)
            off = stick - math.atan2(e[1] - c[1], e[0] - c[0])
            off = math.atan2(math.sin(off), math.cos(off))
            if abs(off) < math.radians(4):
                out["lean"].append((lean(c, stick, table.corners_px), off))
        # --- cushion bounces: consecutive straight runs meeting near a rail
        segs = []
        for a, b in zip(seg_breaks[:-1], seg_breaks[1:]):
            pts = tr[a:b + 1]
            if len(pts) >= 3 and np.linalg.norm(pts[-1] - pts[0]) > 2 * R:
                segs.append(pts)
        for s1, s2 in zip(segs[:-1], segs[1:]):
            c1, d1 = _fit_line(s1[1:-1] if len(s1) > 4 else s1)
            c2, d2 = _fit_line(s2[1:-1] if len(s2) > 4 else s2)
            p = _intersect(c1, d1, c2, d2)
            if p is None:
                continue
            dists = {"l": p[0], "r": L - p[0], "t": p[1], "b": W - p[1]}
            side, dmin = min(dists.items(), key=lambda kv: kv[1])
            if not (0.3 * R < dmin < 2.5 * R):
                continue
            out["bounce_inset"].append(dmin / R)
        # --- contact distance from the object ball's departure, direct hits only
        if first is not None and len(seg_breaks) >= 2:
            i, f0, arr = first
            first_turn = seg_breaks[1]
            run = tr[: first_turn + 1]
            direct = len(run) >= 2 and f0 <= first_turn + 2
            if direct and len(run) >= 2:
                rd = run[-1] - run[0]
                direct = np.linalg.norm(rd) > R and (rd @ aim) / np.linalg.norm(rd) > math.cos(math.radians(2.5))
            dep = arr[:6]
            if direct and len(dep) >= 3:
                o0 = objs0[i]
                _, ud = _fit_line(dep)
                if ud @ (dep[-1] - dep[0]) < 0:
                    ud = -ud
                # contact point P = o0 - D*ud lies on the aim line cue0 + t*aim
                A = np.array([aim, ud]).T
                if abs(np.linalg.det(A)) > 0.05:
                    t, D = np.linalg.solve(A, o0 - cue0)
                    if t > 0 and 1.5 * R < D < 2.6 * R:
                        out["contact"].append(D / R)
        return out
