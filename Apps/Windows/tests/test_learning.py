import math

import numpy as np

from cuepilot.advisor import find_shots
from cuepilot.calibrate import Profile, ShotObserver, apply_profile
from cuepilot.geometry import predict_shot, table_from_quad

QUAD = np.array([[100, 80], [1100, 80], [1100, 580], [100, 580]], float)


def walk(points, step):
    """Places along a path, every `step` px: what a slow reader sees of a fast ball."""
    out, left = [], 0.0
    for a, b in zip(points[:-1], points[1:]):
        n = float(np.hypot(*(b - a)))
        t = left
        while t < n:
            out.append(a + (b - a) * t / n)
            t += step
        left = t - n
    return out


def learn(inset, contact, rebound, step, shots=60):
    rng, prof = np.random.default_rng(3), Profile()
    for k in range(shots):
        t = table_from_quad(QUAD, 14.0)
        t.bounce_inset, t.contact, t.rebound = inset * t.R, contact * t.R, rebound
        cue, ball = rng.uniform((200, 100), (450, 400)), rng.uniform((600, 100), (850, 400))
        a = math.atan2(*(ball - cue)[::-1]) + rng.uniform(-0.055, 0.055) if k % 2 else rng.uniform(-math.pi, math.pi)
        p = predict_shot(t, cue, (math.cos(a), math.sin(a)), [ball])
        see = lambda q: t.to_img(np.asarray(q)) + rng.uniform(-0.25, 0.25, 2)
        run = [np.asarray(q, float) for q in p.cue.points]
        c = walk(run, step)
        b = walk([np.asarray(q, float) for q in p.object_path.points], step) if p.object_path is not None else []
        t.bounce_inset = t.contact = t.rebound = None
        ob, got = ShotObserver(), None
        ob.feed(t, see(cue), [see(ball)], a, 14.0)
        for i in range(1, len(c) + len(b) + 20):
            got = got or ob.feed(t, see(c[min(i, len(c) - 1)]) if i < len(c) else t.to_img(c[-1]),
                                 [see(b[min(i - len(c), len(b) - 1)]) if b and i >= len(c) else t.to_img(ball)], None, 14.0)
        for key in ("bounce_inset", "contact", "rebound"):
            getattr(prof, key).extend((got or {}).get(key, []))
    return prof


def test_learns_from_a_ball_seen_every_few_widths():
    for step in (12, 55):                       # an idle PC, and a busy one: 4 ball radii between looks
        p = learn(1.3, 2.1, 0.8, step)
        assert abs(p.value("bounce_inset", 0) - 1.3) < 0.05
        assert abs(p.value("contact", 0) - 2.1) < 0.06
        assert abs(p.value("rebound", 0) - 0.8) < 0.03


def test_shots_that_disagree_teach_nothing():
    t, p = table_from_quad(QUAD, 14.0), Profile(rebound=[0.6, 1.3, 0.9, 1.5, 0.7])
    apply_profile(t, p)
    assert t.rebound == 1.0
    p.rebound = [0.8, 0.82, 0.79, 0.81, 1.4]
    apply_profile(t, p)
    assert abs(t.rebound - 0.81) < 1e-6


def test_a_touchy_cut_ranks_below_a_plain_shot():
    """A ball nearly against the cue ball forgives a lot of aim but no error in where it is."""
    t = table_from_quad(QUAD, 14.0)
    cue = np.array([743.0, 316.0])
    near, plain = np.array([771.0, 331.0]), np.array([825.0, 190.0])
    s = find_shots(t, cue, [near, plain], [0, 1], banks=False)
    assert s and s[0].target == 1
    assert max(q.margin for q in s if q.target == 0) > s[0].margin
