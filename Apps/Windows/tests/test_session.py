"""The live loop's logic, without a screen: a fake reader stands in for the model."""
import math
import types

import numpy as np

from cuepilot.advisor import choose, judge
from cuepilot.geometry import predict_shot, table_from_quad
from cuepilot.session import Options, Session, pocket_name
from cuepilot.vision import Ball, Board


def make_board(kinds):
    t = table_from_quad(np.array([[100, 100], [900, 100], [900, 500], [100, 500]], float), 12.0)
    pts = [(300, 300), (500, 200), (650, 400), (700, 180), (420, 420)][: len(kinds)]
    balls = [Ball(np.array(p, float), 12.0, k) for p, k in zip(pts, kinds)]
    return Board(t, t.corners_px, balls, 0, 12.0, None, list(kinds), {"solids": "Solids", "stripes": "Stripes"}, (600, 1000, 3))


def session(opt):
    tgt = types.SimpleNamespace(key="test", hwnd=1, bounds=lambda: (50, 60, 1050, 660))
    return Session(tgt, opt, analyzer=types.SimpleNamespace(leans=[], tilt=0.0))


def test_plan_only_suggests_your_balls():
    b = make_board(["cue", "solid", "stripe", "eight", "stripe"])
    for side, kind in (("solids", {"solid"}), ("stripes", {"stripe"}), ("open", {"solid", "stripe"}), ("any", {"solid", "stripe", "eight"})):
        p = session(Options(side=side, learn=False))._make_plan(b)
        assert {b.kinds[i] for i in p.legal} == kind
        assert p.shots and {b.kinds[s.target] for s in p.shots} <= kind
        assert len(p.paths) == len(p.shots)


def test_eight_ball_is_last():
    p = session(Options(side="solids", learn=False))._make_plan(make_board(["cue", "eight", "stripe"]))
    assert p.legal == [1]


def test_pin_a_ball_with_the_mouse():
    b = make_board(["cue", "solid", "stripe", "eight", "solid"])
    p = session(Options(side="solids", learn=False, pin=(50 + 420, 60 + 420)))._make_plan(b)
    assert p.shots and all(s.target == 4 for s in p.shots)


def test_following_the_suggestion_pots():
    b = make_board(["cue", "solid", "stripe", "eight", "solid"])
    t = b.table
    p = session(Options(side="open", learn=False))._make_plan(b)
    c, objs = t.to_table(b.balls[0].center), [t.to_table(x.center) for x in b.balls[1:]]
    aim = (math.cos(1.0), math.sin(1.0))
    s, turn = choose(p.shots, aim)
    a = 1.0 + math.radians(turn)
    pr = predict_shot(t, c, (math.cos(a), math.sin(a)), objs)
    assert judge(pr, [i - 1 for i in p.legal]) in ("pot", "scratch")
    assert pr.target == s.target - 1


def test_pocket_names():
    t = make_board(["cue"]).table
    assert pocket_name(t, "tl") == "top left" and pocket_name(t, "bc") == "bottom middle"
