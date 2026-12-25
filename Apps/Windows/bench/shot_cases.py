"""Write shared test cases (../Userscript/test/shots.json) from the Python line
model, so the browser version can be checked against it."""
import json
import math
import os

import numpy as np

from cuepilot.advisor import advise
from cuepilot.geometry import table_from_quad

rng = np.random.default_rng(12)
out = []
for k in range(60):
    q = np.array([[100, 80], [1100, 80], [1100, 590], [100, 590]], float) + (rng.uniform(-25, 25, (4, 2)) if k % 3 == 0 else 0)
    R = float(rng.uniform(9, 20))
    t = table_from_quad(q, R)
    if k % 4 == 0:
        t.bounce_inset, t.contact = 1.3 * t.R, 2.08 * t.R
    pts = []
    while len(pts) < rng.integers(3, 12):
        p = rng.uniform((2.5 * t.R, 2.5 * t.R), (t.L - 2.5 * t.R, t.W - 2.5 * t.R))
        if all(np.hypot(*(p - o)) > 2.1 * t.R for o in pts):
            pts.append(p)
    if k % 5 == 0:                      # a ball frozen to the cue ball, a hair inside or outside contact
        w = rng.uniform(-math.pi, math.pi)
        p = pts[0] + 2 * t.R * rng.uniform(0.985, 1.015) * np.array([math.cos(w), math.sin(w)])
        if all(np.hypot(*(p - o)) > 2.1 * t.R for o in pts[1:]):
            pts.append(p)
    kinds = [str(rng.choice(["solid", "stripe", "solid", "stripe", "eight"])) for _ in pts[1:]]
    a, side = float(rng.uniform(-math.pi, math.pi)), ["open", "solids", "stripes", "any"][k % 4]
    adv, pr = advise(t, pts[0], pts[1:], kinds, side, np.array([math.cos(a), math.sin(a)]))
    out.append(dict(quad=q.tolist(), R=R, inset=t.bounce_inset, contact=t.contact, cue=pts[0].tolist(), balls=[p.tolist() for p in pts[1:]], kinds=kinds,
                    side=side, aim=a, legal=adv.legal, status=adv.status, turn=adv.turn, target=pr.target, cue_path=[list(map(float, p)) for p in pr.cue.points],
                    object_path=[list(map(float, p)) for p in pr.object_path.points] if pr.object_path else None,
                    shots=[dict(target=s.target, pocket=s.pocket, angle=s.angle, margin=s.margin, cut=s.cut, rail=s.rail) for s in adv.shots]))
p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "Userscript", "test", "shots.json")
json.dump(out, open(p, "w"), default=float)
print(len(out), "cases,", sum(len(c["shots"]) for c in out), "shots")
