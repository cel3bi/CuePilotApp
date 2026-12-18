import math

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
