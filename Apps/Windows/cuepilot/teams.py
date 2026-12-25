"""Who plays what.

Most games use solids and stripes. Some (UK pool, simple browser games) use
two plain colours, say red and yellow. Those are told apart by the balls
themselves: no stripes, and only two colours, at least one of them twice
(numbered solids all differ). The two colours then take the
places of solids and stripes, so the rest of the program needn't care.
"""
from __future__ import annotations

import cv2
import numpy as np

STANDARD = {"solids": "Solids", "stripes": "Stripes"}
_HUES = ((12, "Red"), (22, "Orange"), (38, "Yellow"), (85, "Green"), (100, "Cyan"), (130, "Blue"), (155, "Purple"), (172, "Pink"), (181, "Red"))


def ball_colour(img: np.ndarray, c, r: float) -> np.ndarray:
    """Typical paint colour (BGR), ignoring the highlight."""
    x0, y0 = max(0, int(c[0] - r)), max(0, int(c[1] - r))
    p = img[y0:int(c[1] + r) + 1, x0:int(c[0] + r) + 1].astype(np.float32)
    if p.size == 0:
        return np.zeros(3, np.float32)
    gy, gx = np.mgrid[y0:y0 + p.shape[0], x0:x0 + p.shape[1]]
    q = p[(gx - c[0]) ** 2 + (gy - c[1]) ** 2 <= (0.75 * r) ** 2]
    if len(q) < 3:
        return p.reshape(-1, 3).mean(0)
    v = q.sum(1)
    return np.median(q[v <= np.quantile(v, 0.8)], axis=0)


def _lab(bgr) -> np.ndarray:
    lab = cv2.cvtColor(np.asarray(bgr, np.float32).reshape(1, -1, 3) / 255, cv2.COLOR_BGR2LAB)[0]
    return lab * (0.5, 1, 1)


def colour_name(bgr) -> str:
    h, s, v = cv2.cvtColor(np.uint8([[np.clip(bgr, 0, 255)]]), cv2.COLOR_BGR2HSV)[0, 0]
    if v < 45:
        return "Black"
    if s < 50:
        return "White" if v > 170 else "Grey"
    return next(n for lim, n in _HUES if h < lim)


class Teams:
    """Remembers which kind of set is on the table until it's reset."""

    def __init__(self):
        self.pair = None          # Lab centres of the two colours
        self.names = STANDARD
        self.standard = 0

    def __call__(self, img, balls):
        """Kinds per ball, with two-colour sets mapped onto solid/stripe."""
        kinds = [b.kind for b in balls]
        ids = [i for i, k in enumerate(kinds) if k in ("solid", "stripe", "ball")]
        if not ids or self.standard >= 5:
            return kinds
        col = np.array([ball_colour(img, balls[i].center, balls[i].radius) for i in ids])
        lab = _lab(col)
        if self.pair is None:
            self._learn(col, lab, sum(kinds[i] == "stripe" for i in ids))
        if self.pair is not None:
            d = np.linalg.norm(lab[:, None] - self.pair[None], axis=2)
            for i, k in zip(ids, d.argmin(1)):
                kinds[i] = ("solid", "stripe")[k]
        return kinds

    def _learn(self, col, lab, stripes):
        if stripes:                                             # a normal set; be sure after a few looks
            self.standard += 1
            return
        if len(lab) < 3:
            return
        a = lab[0]
        far = np.linalg.norm(lab - a, axis=1)
        b = lab[far.argmax()]
        near_a = np.linalg.norm(lab - a, axis=1) <= np.linalg.norm(lab - b, axis=1)
        if near_a.all() or min(near_a.sum(), (~near_a).sum()) < 1:
            return
        cs = [np.median(lab[m], axis=0) for m in (near_a, ~near_a)]
        spread = max(np.linalg.norm(lab[m] - c, axis=1).max() for m, c in zip((near_a, ~near_a), cs))
        if spread < 14 and np.linalg.norm(cs[0] - cs[1]) > 30 and max(near_a.sum(), (~near_a).sum()) >= 2:
            names = [colour_name(np.median(col[m], axis=0)) for m in (near_a, ~near_a)]
            if names[0] == names[1] or "White" in names:
                return
            o = [0, 1] if names[0] < names[1] else [1, 0]      # same order every time
            self.pair = np.array([cs[k] for k in o])
            self.names = {"solids": names[o[0]], "stripes": names[o[1]]}
