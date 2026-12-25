"""Ball placement, cushion ends, pockets and the cue-ball pick, on small drawn pictures."""
import math

import cv2
import numpy as np

from cuepilot.boardnet import _plain_rim, _white
from cuepilot.geometry import CLEAR, table_from_quad, trace
from cuepilot.vision import find_jaws, place_balls

S = 8                                                   # drawn this much larger, then shrunk, for soft edges


def draw(h, w, bed, paint):
    img = np.full((h * S, w * S, 3), bed, np.uint8)
    paint(img, lambda x, y: (int(round((x + 0.5) * S)), int(round((y + 0.5) * S))))
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)


def test_balls_are_placed_exactly_despite_shading_shadow_and_ring():
    at, R = [(60.3, 50.7), (140.6, 58.2)], 11.0

    def paint(img, p):
        for c in at:
            cv2.circle(img, p(c[0] + 3, c[1] + 4), int(R * S), (20, 60, 18), -1)           # shadow
        for c in at:
            cv2.circle(img, p(*c), int(1.3 * R * S), (190, 215, 190), int(1.5 * S))         # the game's ring
            for i in range(20, 0, -1):                                                      # dark edge, bright middle
                f = i / 20
                cv2.circle(img, p(c[0] - 2 * (1 - f), c[1] - 3 * (1 - f)), int(f * R * S), (12, 12, int(35 + 190 * (1 - f))), -1)

    img = draw(110, 200, (45, 120, 38), paint)
    got = place_balls(img, [(c[0] + 1.6, c[1] + 1.2) for c in at], R)
    assert np.hypot(*(got - at).T).max() < 0.6              # from 2 px off


def test_touching_balls_do_not_pull_each_other():
    at, R = [(60.0, 50.0), (82.0, 50.0), (71.0, 69.05)], 11.0
    img = draw(110, 160, (45, 120, 38), lambda im, p: [cv2.circle(im, p(*c), int(R * S), k, -1) for c, k in zip(at, ((30, 40, 200), (200, 80, 40), (40, 200, 230)))])
    got = place_balls(img, np.array(at) + (0.9, -0.8), R)
    assert np.hypot(*(got - at).T).max() < 0.25


def test_cushion_ends_are_measured():
    R, L, W, x0, y0 = 10.0, 500.0, 250.0, 50, 50
    corner, middle = 22.0, 19.0

    def paint(img, p):
        cv2.rectangle(img, (0, 0), (img.shape[1], img.shape[0]), (25, 40, 70), -1)
        cv2.rectangle(img, p(x0, y0), p(x0 + L, y0 + W), (45, 120, 38), -1)
        d = 14.0
        for y, s in ((y0, -1), (y0 + W, 1)):
            for a, b in ((corner, L / 2 - middle), (L / 2 + middle, L - corner)):
                cv2.fillPoly(img, [np.array([p(x0 + a, y), p(x0 + b, y), p(x0 + b + 5, y + s * d), p(x0 + a - 5, y + s * d)])], (30, 80, 25))
        for x, s in ((x0, -1), (x0 + L, 1)):
            cv2.fillPoly(img, [np.array([p(x, y0 + corner), p(x, y0 + W - corner), p(x + s * d, y0 + W - corner + 5), p(x + s * d, y0 + corner - 5)])], (30, 80, 25))
        for c in ((x0 - 5, y0 - 5), (x0 + L + 5, y0 - 5), (x0 - 5, y0 + W + 5), (x0 + L + 5, y0 + W + 5), (x0 + L / 2, y0 - 9), (x0 + L / 2, y0 + W + 9)):
            cv2.circle(img, p(*c), int(17 * S), (5, 5, 5), -1)

    img = draw(350, 600, (0, 0, 0), paint)
    t = table_from_quad(np.array([[x0, y0], [x0 + L, y0], [x0 + L, y0 + W], [x0, y0 + W]], float), R)
    for k in t.pockets:
        k.hole = 1.9 * R
    find_jaws(img, t)
    for k in t.pockets:
        assert abs(k.tip - (middle if k.id[1] == "c" else corner)) < 2.5, k


def test_ball_drops_only_when_it_clears_both_cushion_ends():
    t = table_from_quad(np.array([[0, 0], [1000, 0], [1000, 500], [0, 500]], float), 12.0)
    tc = next(k for k in t.pockets if k.id == "tc")
    a, b = t.jaws(tc)
    edge = b[0] - CLEAR * t.R
    assert trace(t, (edge - 1, 250), (0, -1)).pocket == "tc"
    out = trace(t, (edge + 1.5, 250), (0, -1), max_bounces=1)
    assert out.pocket is None and out.bounces == 1
    corner = next(k for k in t.pockets if k.id == "tl")
    m = np.mean(t.jaws(corner), axis=0)
    assert trace(t, m + (200, 200), (-1, -1)).pocket == "tl"
    assert trace(t, m + (200, 200 + 1.2 * corner.tip * math.sqrt(2)), (-1, -1), max_bounces=1).pocket is None


def test_a_stripe_seen_end_on_is_not_a_cue_ball():
    R = 12.0

    def paint(img, p):
        cv2.circle(img, p(40, 40), int(R * S), (245, 245, 245), -1)
        cv2.circle(img, p(100, 40), int(R * S), (190, 60, 30), -1)
        cv2.circle(img, p(100, 40), int(0.68 * R * S), (245, 245, 245), -1)

    img = draw(80, 140, (45, 120, 38), paint)
    assert _white(img, (40, 40), R) and _white(img, (100, 40), R)
    assert _plain_rim(img, (40, 40), R) > 0.9 and _plain_rim(img, (100, 40), R) < 0.3
