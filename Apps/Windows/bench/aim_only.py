"""Score the aim-line fit alone: the hint is the true angle plus a random error."""
import glob
import json
import math
import sys
import time

import cv2
import numpy as np

from cuepilot.aimline import fit_aim

ae = lambda a, b: abs(math.degrees(math.atan2(math.sin(a - b), math.cos(a - b))))
for arg in sys.argv[1:]:
    s, n = arg.split(":")
    rng = np.random.default_rng(0)
    E, T, miss, bad = [], [], 0, []
    for lp in sorted(glob.glob(f"bench/data/{s}/*.json"))[: int(n)]:
        lab = json.load(open(lp))
        c = next((b for b in lab["balls"] if b["kind"] == "cue"), None)
        if not c or not lab["cue"] or not (lab["cue"].get("stick") or lab["cue"].get("guideline")):
            continue
        img, R, t = cv2.imread(lp[:-4] + "png"), lab["ball_radius_px"], lab["cue"]["angle_px"]
        a = time.perf_counter()
        r = fit_aim(img, np.array(c["center_px"]) + rng.normal(0, 0.25, 2), R, t + math.radians(np.clip(rng.normal(0, 2), -5, 5)))
        T.append(time.perf_counter() - a)
        if r is None:
            miss += 1
            continue
        E.append(ae(r[0], t))
        if E[-1] > 0.4:
            bad.append((lp[-11:-5], round(E[-1], 2), r[1], round(r[2], 2)))
    print(s, len(E), "median %.3f p95 %.3f max %.2f" % (np.median(E), np.percentile(E, 95), max(E)), "miss", miss, "ms %.1f" % (np.median(T) * 1000), bad[:8])
