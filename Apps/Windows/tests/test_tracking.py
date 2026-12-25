import math

import numpy as np

from cuepilot.tracking import CursorAimLearner, SnapAngle, wrap


def test_snap_follows_moves_and_irons_jitter():
    f = SnapAngle(snap_deg=0.15)
    a = f(0.0)
    assert a == 0.0
    big = math.radians(5)
    assert f(big) == big  # real move: no lag
    jitter = big + math.radians(0.05)
    assert abs(f(jitter) - big) < math.radians(0.05)  # small change is damped


def test_cursor_learner_finds_toward_and_away():
    for mode, sign in (("toward", 0.0), ("away", math.pi)):
        L = CursorAimLearner()
        cue = (500.0, 400.0)
        for k in range(20):
            t = k * 0.02
            a = -1.0 + 0.1 * k
            cx, cy = cue[0] + 300 * math.cos(a), cue[1] + 300 * math.sin(a)
            L.add_cursor(t, cx, cy)
            L.observe(t + 0.001, cue, wrap(a + sign), 30)
        assert L.mode == mode
        got = L.angle(cue, (cue[0] + 100, cue[1]))
        assert abs(wrap(got - wrap(0.0 + sign))) < 1e-9


def test_cursor_learner_stays_off_when_aim_ignores_mouse():
    L = CursorAimLearner()
    cue = (500.0, 400.0)
    for k in range(20):
        t = k * 0.02
        L.add_cursor(t, cue[0] + 300 * math.cos(0.3 * k), cue[1] + 300 * math.sin(0.3 * k))
        L.observe(t + 0.001, cue, 1.0, 30)  # drag-to-rotate games: aim unrelated to the cursor
    assert L.mode is None


def test_learns_how_a_game_bounces():
    from cuepilot.calibrate import Profile, ShotObserver, apply_profile
    from cuepilot.geometry import predict_shot, table_from_quad

    rng = np.random.default_rng(3)
    t = table_from_quad(np.array([[100, 80], [1100, 80], [1100, 580], [100, 580]], float), 14.0)
    got = Profile()
    for _ in range(40):
        t.bounce_inset, t.contact, t.rebound = 1.25 * t.R, 2.08 * t.R, 0.82
        cue, a = rng.uniform((200, 100), (800, 400)), rng.uniform(-math.pi, math.pi)
        path = predict_shot(t, cue, (math.cos(a), math.sin(a)), [], cue_bounces=2).cue
        if path.pocket:
            continue
        p = np.array(path.points)
        d = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
        s = np.arange(0, d[-1], 22.0)
        walk = np.c_[np.interp(s, d, p[:, 0]), np.interp(s, d, p[:, 1])] + rng.normal(0, 0.15, (len(s), 2))
        apply_profile(t, None)
        ob, r = ShotObserver(), None
        ob.feed(t, t.to_img(walk[0]), [], a, t.R)
        for q in [*walk[1:], *[walk[-1]] * 12]:
            r = r or ob.feed(t, t.to_img(q), [], None, t.R)
        for k in ("bounce_inset", "rebound"):
            getattr(got, k).extend(r[k])
    assert len(got.rebound) > 15
    assert abs(got.value("rebound", 1.0) - 0.82) < 0.02 and abs(got.value("bounce_inset", 1.0) - 1.25) < 0.04
    apply_profile(t, got)
    assert abs(t.rebound - 0.82) < 0.02
