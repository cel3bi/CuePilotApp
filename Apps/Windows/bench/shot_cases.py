"""Write shared test cases (../Userscript/test/shots.json) from the Python line
model, so the browser version can be checked against it.

  python -m bench.shot_cases
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

from cuepilot.advisor import advise
from cuepilot.geometry import table_from_quad

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "Userscript", "test", "shots.json")


def case(rng, k) -> dict:
    w, h = rng.uniform(700, 1100), rng.uniform(380, 560)
    quad = np.array([[90, 80], [90 + w, 80], [90 + w, 80 + h], [90, 80 + h]]) + rng.uniform(-20, 20, (4, 2)) * (k % 3 == 0)
    t = table_from_quad(quad, float(rng.uniform(9, 20)))
    R = t.R
    if k % 2:                               # a game that has been learned
        t.bounce_inset, t.contact, t.rebound = float(R * rng.uniform(1.0, 1.35)), float(R * rng.uniform(1.95, 2.15)), float(rng.uniform(0.75, 1.1))
    corner, side = rng.uniform(1.6, 3.0), rng.uniform(1.4, 2.6)
    for p in t.pockets:
        p.tip = float(R * ((side if p.id[1] == "c" else corner) + rng.uniform(-0.2, 0.2)))
    pts = []
    while len(pts) < rng.integers(4, 13):
        p = rng.uniform((0.8 * R, 0.8 * R), (t.L - 0.8 * R, t.W - 0.8 * R))
        if all(np.hypot(*(p - q)) > 2.05 * R for q in pts):
            pts.append(p)
    if k % 5 == 0:                          # a ball frozen to the cue ball, a hair inside or outside contact
        a = rng.uniform(-math.pi, math.pi)
        p = pts[0] + 2 * R * rng.uniform(0.985, 1.015) * np.array([math.cos(a), math.sin(a)])
        if all(np.hypot(*(p - q)) > 2.05 * R for q in pts[1:]):
            pts.append(p)
    cue, balls = pts[0], pts[1:]
    kinds = [str(rng.choice(["solid", "stripe", "solid", "stripe", "eight"])) for _ in balls]
    goal = balls[int(rng.integers(len(balls)))] - cue
    aim = math.atan2(goal[1], goal[0]) + float(rng.uniform(-0.05, 0.05)) if rng.random() < 0.7 else float(rng.uniform(-math.pi, math.pi))
    who = ["open", "solids", "stripes", "any"][k % 4]
    a, pr = advise(t, cue, balls, kinds, who, np.array([math.cos(aim), math.sin(aim)]))
    path = lambda q: None if q is None else [list(map(float, p)) for p in q.points]
    return dict(quad=quad.tolist(), R=float(R * t.px_per_unit((t.L / 2, t.W / 2))), inset=t.bounce_inset, contact=t.contact, rebound=t.rebound,
                tips=[p.tip for p in t.pockets], cue=cue.tolist(), balls=[b.tolist() for b in balls], kinds=kinds, side=who, aim=aim,
                legal=list(map(int, a.legal)), status=a.status, turn=None if a.turn is None else float(a.turn), target=pr.target,
                cue_path=path(pr.cue), object_path=path(pr.object_path),
                shots=[dict(target=int(s.target), pocket=s.pocket, rail=s.rail, angle=float(s.angle), margin=float(s.margin), cut=float(s.cut)) for s in a.shots])


if __name__ == "__main__":
    rng = np.random.default_rng(12)
    out = [case(rng, k) for k in range(120)]
    with open(OUT, "w", newline="\n") as f:
        json.dump(out, f, separators=(",", ":"))
    print(len(out), "cases,", sum(len(c["shots"]) for c in out), "suggested shots,", sum(bool(s["rail"]) for c in out for s in c["shots"]), "off a cushion")
