import math

import numpy as np

from cuepilot.geometry import Table, homography, predict_shot, table_from_quad, trace


def flat_table(L=1000.0, W=500.0, R=12.0):
    t = table_from_quad(np.array([[0, 0], [L, 0], [L, W], [0, W]], float), R)
    t.pockets = []
    return t


def test_quad_ordering_and_long_axis():
    q = np.array([[100, 50], [100, 1050], [600, 1050], [600, 50]], float)  # portrait table
    t = table_from_quad(q)
    assert abs(t.L - 1000) < 1e-6 and abs(t.W - 500) < 1e-6
    for p in ([0, 0], [t.L, t.W], [t.L / 2, 0]):
        back = t.to_table(t.to_img(np.array(p, float)))
        assert np.allclose(back, p, atol=1e-6)


def test_mirror_bounce_is_symmetric():
    t = flat_table()
    tr = trace(t, (200, 250), (1, -1), max_bounces=1, max_length=600)
    bounce = np.array(tr.points[1])
    assert abs(bounce[1] - t.R) < 1e-9  # reflects R from the cushion nose
    d_in = bounce - np.array(tr.points[0])
    d_out = np.array(tr.points[2]) - bounce
    u_in, u_out = d_in / np.linalg.norm(d_in), d_out / np.linalg.norm(d_out)
    assert np.allclose(u_out, (u_in[0], -u_in[1]))


def test_learned_bounce_inset_moves_the_rail_line():
    t = flat_table()
    t.bounce_inset = 1.3 * t.R
    tr = trace(t, (200, 250), (0, -1), max_bounces=1, max_length=600)
    assert abs(tr.points[1][1] - 1.3 * t.R) < 1e-9


def test_ghost_ball_straight_and_cut():
    t = flat_table()
    cue, obj = np.array([200.0, 250.0]), np.array([600.0, 250.0])
    p = predict_shot(t, cue, (1, 0), [obj])
    assert np.allclose(p.ghost, obj - (2 * t.R, 0))
    assert p.cue_after is None  # dead straight: no tangent line
    off = 1.0 * t.R  # half-ball hit
    p = predict_shot(t, cue, (1, 0), [obj + (0, off)])
    gx = obj[0] - math.sqrt((2 * t.R) ** 2 - off ** 2)
    assert np.allclose(p.ghost, (gx, 250.0))
    d = np.asarray(p.object_path.points[1]) - np.asarray(p.object_path.points[0])
    assert abs(math.degrees(math.atan2(d[1], d[0])) - 30.0) < 1e-6  # half-ball = 30 deg cut
    t2 = np.asarray(p.cue_after.points[1]) - np.asarray(p.cue_after.points[0])
    assert abs(float(t2 @ d) / (np.linalg.norm(t2) * np.linalg.norm(d))) < 1e-9  # 90 deg rule


def test_homography_roundtrip():
    src = np.array([[0, 0], [10, 0], [10, 5], [0, 5]], float)
    dst = np.array([[3, 4], [103, 8], [98, 57], [1, 52]], float)
    H = homography(src, dst)
    q = np.c_[src, np.ones(4)] @ H.T
    assert np.allclose(q[:, :2] / q[:, 2:], dst, atol=1e-9)


def test_touching_ball_is_hit_at_once():
    from cuepilot.geometry import predict_shot, table_from_quad
    t = table_from_quad(np.array([[100, 100], [900, 100], [900, 500], [100, 500]], float), 12.0)
    c = np.array([t.L / 2, t.W / 2])
    for gap in (0.985, 1.0, 1.01):
        b = c + 2 * t.R * gap * np.array([1.0, 0.0])
        into, along, away = (np.array([math.cos(math.radians(a)), math.sin(math.radians(a))]) for a in (60, 90, 120))
        p = predict_shot(t, c, into, [b])
        assert p.target == 0 and abs(p.cut_angle_deg - 60) < 6
        assert p.cue_after is not None and p.cue_after.points[-1][1] > c[1]
        assert predict_shot(t, c, along, [b]).target is None
        assert predict_shot(t, c, away, [b]).target is None
