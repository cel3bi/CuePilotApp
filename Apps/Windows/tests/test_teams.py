import cv2
import numpy as np

from cuepilot.teams import Teams
from cuepilot.vision import Ball


def board(cols, kinds):
    img = np.full((300, 800, 3), (60, 120, 40), np.uint8)
    balls = []
    for i, (c, k) in enumerate(zip(cols, kinds)):
        p = (50 + 90 * i, 150)
        cv2.circle(img, p, 15, c, -1, cv2.LINE_AA)
        cv2.circle(img, (p[0] - 4, p[1] - 5), 3, (255, 255, 255), -1, cv2.LINE_AA)
        balls.append(Ball(np.array(p, float), 15.0, k))
    return img, balls


RED, YEL, BLU, BLK, WHT = (30, 30, 200), (30, 205, 240), (200, 60, 20), (15, 15, 15), (245, 245, 245)


def test_red_and_yellow_become_sides():
    t = Teams()
    k = t(*board([WHT, RED, YEL, RED, YEL, YEL, BLK], ["cue", "solid", "solid", "solid", "solid", "solid", "eight"]))
    assert t.names == {"solids": "Red", "stripes": "Yellow"}
    assert k == ["cue", "solid", "stripe", "solid", "stripe", "stripe", "eight"]
    assert t(*board([WHT, YEL, BLK], ["cue", "solid", "eight"])) == ["cue", "stripe", "eight"]   # remembered


def test_normal_sets_are_left_alone():
    t = Teams()
    kinds = ["cue", "solid", "solid", "solid", "eight"]
    assert t(*board([WHT, RED, YEL, BLU, BLK], kinds)) == kinds
    kinds = ["cue", "solid", "stripe", "stripe"]
    assert t(*board([WHT, RED, RED, YEL], kinds)) == kinds
    assert t.names["solids"] == "Solids"
