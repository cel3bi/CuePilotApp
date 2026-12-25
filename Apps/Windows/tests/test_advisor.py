import math

import numpy as np

from cuepilot.advisor import advise, find_shots, legal_targets
from cuepilot.geometry import predict_shot, table_from_quad


def table(L=1000.0, W=500.0, R=12.0):
    return table_from_quad(np.array([[0, 0], [L, 0], [L, W], [0, W]], float), R)


def test_legal_targets_follow_side_and_move_to_eight():
    kinds = ["solid", "stripe", "eight", "solid"]
    assert legal_targets(kinds, "solids")[0] == [0, 3]
    assert legal_targets(kinds, "stripes")[0] == [1]
    assert legal_targets(kinds, "open")[0] == [0, 1, 3]
    assert legal_targets(["stripe", "eight"], "solids")[0] == [1]  # group cleared: the 8 is on
    assert legal_targets(kinds, "any")[0] == [0, 1, 2, 3]


def test_every_direct_shot_found_really_pots():
    """Aiming where the advisor says must pot that ball in that pocket."""
    rng = np.random.default_rng(4)
    t, n = table(), 0
    for _ in range(200):
        pts = []
        while len(pts) < 6:
            p = rng.uniform((40, 40), (960, 460))
            if all(np.hypot(*(p - q)) > 26 for q in pts):
                pts.append(p)
        cue, balls = pts[0], pts[1:]
        for s in find_shots(t, cue, balls, range(5), banks=False):
            pr = predict_shot(t, cue, (math.cos(s.angle), math.sin(s.angle)), balls)
            assert pr.target == s.target and pr.object_path.pocket == s.pocket
            n += 1
    assert n > 300


def test_banks_pot_after_one_rail():
    rng = np.random.default_rng(5)
    t, n, ok = table(), 0, 0
    for _ in range(150):
        cue, b = rng.uniform((60, 60), (940, 440)), rng.uniform((60, 60), (940, 440))
        if np.hypot(*(cue - b)) < 40:
            continue
        for s in find_shots(t, cue, [b], [0], limit=50):
            if s.rail:
                pr = predict_shot(t, cue, (math.cos(s.angle), math.sin(s.angle)), [b])
                n += 1
                ok += pr.object_path.pocket == s.pocket and pr.object_path.bounces == 1
    assert n > 50 and ok == n


def test_margin_is_the_real_tolerance():
    t = table()
    cue, ball = np.array([300.0, 250.0]), np.array([700.0, 250.0])
    s = max((q for q in find_shots(t, cue, [ball], [0], banks=False)), key=lambda q: q.margin)
    pots = lambda e: predict_shot(t, cue, (math.cos(s.angle + math.radians(e)), math.sin(s.angle + math.radians(e))), [ball]).object_path
    assert pots(0.6 * s.margin).pocket == s.pocket and pots(-0.6 * s.margin).pocket == s.pocket
    far = pots(3.5 * s.margin)
    assert far.pocket != s.pocket or far.bounces > 0


def test_status_and_turn():
    t = table()
    cue, balls, kinds = np.array([300.0, 250.0]), [np.array([600.0, 250.0]), np.array([300.0, 100.0])], ["solid", "stripe"]
    adv, _ = advise(t, cue, balls, kinds, "stripes", aim=np.array([1.0, 0.0]))
    assert adv.status == "wrong ball"
    adv, _ = advise(t, cue, balls, kinds, "solids", aim=np.array([math.cos(0.02), math.sin(0.02)]))
    s = adv.shots[0]
    assert abs(math.degrees(s.angle - 0.02) - adv.turn) < 1e-6
    a = math.radians(adv.turn) + 0.02
    adv, _ = advise(t, cue, balls, kinds, "solids", aim=np.array([math.cos(a), math.sin(a)]))
    assert adv.status in ("pot", "scratch") and abs(adv.turn) < 1e-6
