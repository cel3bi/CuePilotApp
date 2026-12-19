"""Detection checks on frames from the independent synthetic renderer.

Aggregate thresholds sit a little below what the full 600-frame bench
measures, so a regression shows up here before it reaches the bench.
"""
import math

import numpy as np

from bench.synth.render import render_frame
from cuepilot.vision import Analyzer

SEEDS = range(2000, 2016)


def test_synthetic_frames():
    tables = balls_t = balls_ok = aims = aims_ok = 0
    for seed in SEEDS:
        img, lab = render_frame(seed)
        s = Analyzer().analyze(img)
        if s.table is None:
            continue
        tq = np.array(lab["table"]["cushion_corners_px"])
        err = max(np.min(np.linalg.norm(s.table.corners_px - c, axis=1)) for c in tq)
        tables += err < 3.5
        truth = np.array([b["center_px"] for b in lab["balls"]])
        balls_t += len(truth)
        balls_ok += sum(1 for t in truth if any(np.linalg.norm(t - b.center) < 1.5 for b in s.balls))
        if lab["cue"] and any(b["kind"] == "cue" for b in lab["balls"]):
            aims += 1
            if s.aim is not None:
                e = abs(math.degrees(math.atan2(math.sin(s.aim.angle - lab["cue"]["angle_px"]),
                                                math.cos(s.aim.angle - lab["cue"]["angle_px"]))))
                aims_ok += e < 1.0
    n = len(SEEDS)
    assert tables >= 0.8 * n
    assert balls_ok >= 0.75 * balls_t
    assert aims_ok >= 0.65 * aims
