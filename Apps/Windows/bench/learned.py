"""What learning a game's bounce is worth.

  python -m bench.learned [--limit 60] [set ...]

CuePilot learns three numbers per game by watching shots: where a ball turns
at the cushion, how far apart two balls touch, and how much speed a cushion
keeps. Here they are taken from the game's own ball paths in every other
frame, and used to draw the lines in the frames between. "Before" is the same
frames with nothing learned.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from cuepilot.calibrate import Profile

from . import evaluate as ev

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
SETS = ["phone8_v1", "synth_v1"] + [f"games/{g}" for g in ("billard3d", "classic8", "divewind", "eightballplay", "pipy", "snooker2019", "tailuge")]


def watch(labels) -> Profile:
    """The game's numbers as its own ball paths show them."""
    p = Profile()
    for lab in labels:
        t, q = lab["truth"] or {}, np.float32(lab["table"]["cushion_corners_px"])
        L, W = float(np.hypot(*(q[1] - q[0]))), float(np.hypot(*(q[2] - q[1])))
        H = cv2.getPerspectiveTransform(q, np.float32([(0, 0), (L, 0), (L, W), (0, W)]))
        flat = lambda v: cv2.perspectiveTransform(np.float64(v).reshape(1, -1, 2), H)[0]
        c = np.float64(lab["balls"][0]["center_px"])
        R = (lab.get("ball_radius_px") or 12) * float(np.hypot(*(flat(c + (1, 0)) - flat(c))[0]) + np.hypot(*(flat(c + (0, 1)) - flat(c))[0])) / 2
        for key in ("cue_path_px", "object_path_px"):
            if len(t.get(key) or []) < 3:
                continue
            v = flat(t[key])
            for a, b, e in zip(v[:-2], v[1:-1], v[2:]):
                far = (min(b[0], L - b[0]), min(b[1], W - b[1]))
                n = int(np.argmin(far))
                i, o = b - a, e - b
                if far[n] > 2.2 * R or min(np.hypot(*i), np.hypot(*o)) < 3 * R or i[n] * o[n] >= 0 or i[1 - n] * o[1 - n] <= 0:
                    continue
                p.bounce_inset.append(far[n] / R)
                i, o = np.abs(i) / np.hypot(*i), np.abs(o) / np.hypot(*o)
                if min(*i, *o) > 0.2:
                    p.rebound.append((o[n] / o[1 - n]) / (i[n] / i[1 - n]))
    return p


def one(a):
    f, prof = a
    cv2.setNumThreads(2)
    with open(f) as h:
        lab = json.load(h)
    pred, out = ev.run_cuepilot(cv2.imread(f[:-5] + os.path.splitext(lab["image"])[1])), []
    for q in (None, prof):
        ev.PROFILE = q
        if pred.table is not None:
            pred.table.bounce_inset = pred.table.contact = pred.table.rebound = None
        out.append(ev.score(lab, pred))
    railed = len(lab["truth"].get("cue_path_px") or []) >= 3
    return out, railed


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("sets", nargs="*", default=SETS)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    print(f"{'set':22}{'frames':>7}{'cushion first':>14}   {'turns at':>9}{'keeps':>7}   {'first ball right':>18}   {'after a cushion':>18}   {'bounce, px':>14}   {'angle after, deg':>16}")
    with ProcessPoolExecutor(5) as ex:
        for name in a.sets:
            files = sorted(glob.glob(os.path.join(HERE, name, "*.json")))[: a.limit or None]
            labels = {f: json.load(open(f)) for f in files}
            files = [f for f in files if labels[f].get("truth") and labels[f].get("cue")]
            prof = watch([labels[f] for f in files[::2]])
            R = [r for r in ex.map(one, [(f, prof) for f in files[1::2]])]
            pct = lambda v: f"{100 * np.mean(v):.0f}%" if len(v) else "-"
            mid = lambda v: f"{np.median(v):.2f}" if len(v) else "-"
            hit = lambda k, w: [r[0][k]["hit_same"] for r in R if "hit_same" in r[0][k] and (not w or r[1])]
            val = lambda k, w: [r[0][k][w] for r in R if r[0][k].get(w) is not None]
            pair = lambda f_, x: f"{f_(x(0))} -> {f_(x(1))}"
            print(f"{name:22}{len(R):>7}{sum(r[1] for r in R):>14}   {prof.value('bounce_inset', 1.0):>7.2f} R{prof.value('rebound', 1.0):>7.2f}   "
                  f"{pair(pct, lambda k: hit(k, False)):>18}   {pair(pct, lambda k: hit(k, True)):>18}   {pair(mid, lambda k: val(k, 'bounce_px')):>14}   "
                  f"{pair(mid, lambda k: val(k, 'bounce_deg')):>16}", flush=True)
