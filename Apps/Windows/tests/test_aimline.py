import math

import cv2
import numpy as np

from cuepilot.aimline import fit_aim, lean, tilt_from

QUAD = np.array([[100, 80], [1100, 80], [1100, 580], [100, 580]], float)


def frame(c, a, stick_off=0.0, guide=True, S=4):
    img = np.full((660 * S, 1200 * S, 3), (70, 130, 50), np.uint8)
    p = lambda t, ang: tuple(int(round((c[i] + 0.5 + t * v) * S * 8)) for i, v in enumerate((math.cos(ang), math.sin(ang))))
    cv2.line(img, p(-30, a + stick_off), p(-420, a + stick_off), (120, 190, 235), 7 * S, cv2.LINE_AA, 3)
    if guide:
        cv2.line(img, p(20, a), p(300, a), (255, 255, 255), 3 * S, cv2.LINE_AA, 3)
    cv2.circle(img, p(0, a), 12 * S * 8, (245, 245, 245), -1, cv2.LINE_AA, 3)
    return cv2.resize(img, (1200, 660), interpolation=cv2.INTER_AREA)


def err(a, b):
    return abs(math.degrees(math.atan2(math.sin(a - b), math.cos(a - b))))


def test_plain_stick_and_guide():
    c = (520.3, 300.8)
    for deg in (12, 100, 200, 333):
        a = math.radians(deg)
        assert err(fit_aim(frame(c, a), c, 12, a + 0.03)[0], a) < 0.06
        assert err(fit_aim(frame(c, a, guide=False), c, 12, a - 0.03)[0], a) < 0.06


def test_guide_beats_a_leaning_stick():
    c, a = (420.0, 260.0), math.radians(25)
    r = fit_aim(frame(c, a, stick_off=math.radians(1.0)), c, 12, a + 0.02)
    assert r[1] == "guide" and err(r[0], a) < 0.06


def test_lean_is_learned_and_removed():
    k, seen = -0.064, []
    rng = np.random.default_rng(3)
    for _ in range(6):
        c, a = rng.uniform((200, 160), (1000, 500)), rng.uniform(-3, 3)
        x = lean(c, a, QUAD)
        seen.append((x, k * x + rng.normal(0, 0.0005)))
    t = tilt_from(seen)
    assert abs(t - k) < 0.006
    c, a = (300.0, 200.0), math.radians(60)
    img = frame(c, a, stick_off=k * lean(c, a, QUAD), guide=False)
    assert err(fit_aim(img, c, 12, a + 0.02)[0], a) > 0.5
    assert err(fit_aim(img, c, 12, a + 0.02, quad=QUAD, tilt=t)[0], a) < 0.1


def test_flat_games_learn_nothing():
    rng = np.random.default_rng(4)
    assert tilt_from([(rng.uniform(-0.4, 0.4), rng.normal(0, 0.0004)) for _ in range(20)]) == 0.0
    assert tilt_from([(0.3, 0.01)]) == 0.0
