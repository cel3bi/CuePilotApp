import math

import cv2
import numpy as np

from cuepilot.aimline import Strip, after_hit, dashed, ends_at_ball, fit_aim, good_guide, guide_is_centred, lean, on_guide, tilt_from
from cuepilot.vision import edge_radius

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


def test_guide_corrects_a_ball_read_off_centre():
    c, a = np.array((520.3, 300.8)), math.radians(33)
    read = c + 0.9 * np.array([-math.sin(a), math.cos(a)])       # 0.9 px to the side
    r = fit_aim(frame(c, a), read, 12, a + 0.02)
    assert good_guide(r[3], 12)
    assert np.hypot(*(read + on_guide(r, 12) - c)) < 0.15


def test_guide_below_the_balls_is_not_trusted_for_position():
    rng = np.random.default_rng(5)
    x = rng.uniform(-0.5, 0.5, 30)
    assert guide_is_centred([(v, rng.normal(0.01, 0.005)) for v in x])
    assert not guide_is_centred([(v, -0.8 * v + rng.normal(0, 0.005)) for v in x])      # 3D view
    assert not guide_is_centred([(0.3, 0.0)] * 3)                                       # too little to go on


def test_ball_size():
    S, R = 8, 13.4
    C = [(100.3, 90.6), (220.7, 130.2), (330.1, 70.9), (240.2, 142.8)]                  # two of them close together
    def draw(ring):
        img = np.full((240 * S, 440 * S, 3), (70, 130, 50), np.uint8)
        for i, (x, y) in enumerate(C):
            p = int(round((x + 0.5) * S * 8)), int(round((y + 0.5) * S * 8))
            if ring:
                cv2.circle(img, p, int(R * 1.3 * S * 8), (240, 240, 240), -1, cv2.LINE_AA, 3)
            cv2.circle(img, p, int(R * S * 8), [(245, 245, 245), (30, 30, 200), (20, 20, 20), (200, 120, 20)][i], -1, cv2.LINE_AA, 3)
        return cv2.resize(img, (440, 240), interpolation=cv2.INTER_AREA)
    for guess in (12.8, 13.4, 13.9):
        assert abs(edge_radius(draw(False), C, guess) - R) < 0.12
    assert edge_radius(draw(True), C, R) is None
    assert edge_radius(draw(False), [], R) is None


def test_dashed_guide_with_a_backwards_hint():
    c, a, S = (420.0, 260.0), math.radians(25), 4
    img = np.full((660 * S, 1200 * S, 3), (70, 130, 50), np.uint8)
    p = lambda t: tuple(int(round((c[i] + 0.5 + t * v) * S * 8)) for i, v in enumerate((math.cos(a), math.sin(a))))
    for t in range(16, 320, 12):
        cv2.line(img, p(t), p(t + 6), (255, 255, 255), 2 * S, cv2.LINE_AA, 3)
    cv2.circle(img, p(0), 12 * S * 8, (245, 245, 245), -1, cv2.LINE_AA, 3)
    img = cv2.resize(img, (1200, 660), interpolation=cv2.INTER_AREA)
    for hint in (a + 0.02, a + math.pi - 0.02):
        r = fit_aim(img, c, 12, hint)
        assert r[1] == "guide" and dashed(r[3], 12) and err(r[0], a) < 0.1


def strip(a, far, near=1.2 * 12, width=4.0, ahead=True):
    return Strip(a, 0.0, width, 1.0, far - near, ahead, far)


def test_line_that_stops_at_a_ball_is_a_guide():
    c, R, a = np.array([300.0, 300.0]), 12.0, 0.7
    u = np.array([math.cos(a), math.sin(a)])
    ball = [c + 200 * u + 2 * R * np.array([math.cos(a + 0.6), math.sin(a + 0.6)])]
    assert ends_at_ball(strip(a, 188), c, R, ball)                               # stops a ball's width short of touching
    assert ends_at_ball(strip(a + math.pi, 188, ahead=False), c, R, ball)        # same line, read back to front
    assert not ends_at_ball(strip(a, 120), c, R, ball)
    assert not ends_at_ball(strip(a, 188, width=8.0), c, R, ball)                # as thick as a stick
    assert not ends_at_ball(strip(a, 188), c, R, [c - 200 * u])


def test_lines_drawn_for_after_the_hit_are_not_the_aim():
    c, R = np.array([300.0, 300.0]), 12.0
    ball = [c + 2 * R * np.array([1.0, 0.0])]
    assert after_hit(strip(0.0, 90), c, R, ball)                                 # the touching ball's path
    assert after_hit(strip(math.pi / 2, 40), c, R, ball)                         # the cue ball's, square to it
    assert not after_hit(strip(math.pi / 2, 200), c, R, ball)                    # long: a real aim past it
    assert not after_hit(strip(1.0, 90), c, R, ball)
    assert not after_hit(strip(0.0, 90), c, R, [c + 5 * R * np.array([1.0, 0.0])])
