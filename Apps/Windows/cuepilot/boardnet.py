"""Board recognition with the trained model (Recognition/), run by OpenCV.

find   whole window   -> where the table is
read   straightened   -> cushion noses, balls and kinds, pockets, ghost, aim

The model says what everything is; sub-pixel positions then come from the
full-resolution pixels (see vision.py).
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field

import cv2
import numpy as np

FIND = 384
READ_W, READ_H = 576, 320
BOX = (48, 40, 480, 240)
ST = 4
KINDS = ("cue", "eight", "solid", "stripe")
MODEL_DIRS = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "model"),
              os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "Recognition", "model"))]


def model_dir() -> str | None:
    env = os.environ.get("CUEPILOT_MODEL")
    for d in ([env] if env else []) + MODEL_DIRS:
        if os.path.exists(os.path.join(d, "read.onnx")) and os.path.exists(os.path.join(d, "find.onnx")):
            return d
    return None


@dataclass
class Read:
    quad: np.ndarray                 # nose corners, image px, first side long
    line_conf: float
    balls: list = field(default_factory=list)    # (centre px, radius px, kind, score, kind probs)
    pockets: list = field(default_factory=list)  # (px, score)
    ghost: tuple | None = None       # (px, score)
    aim: float | None = None         # image radians
    aim_conf: float = 0.0


def hmap(H, p):
    p = np.atleast_2d(np.asarray(p, float))
    q = np.c_[p, np.ones(len(p))] @ H.T
    return q[:, :2] / q[:, 2:3]


def _sig(x):
    return 1 / (1 + np.exp(-np.clip(x, -30, 30)))


def _warp(img, M, size, scale):
    if scale < 0.6:
        k = max(scale * 1.25, 0.05)
        img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        M = M @ np.array([[1 / k, 0, 0.5 / k - 0.5], [0, 1 / k, 0.5 / k - 0.5], [0, 0, 1.0]])
    return cv2.warpPerspective(img, M, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(114, 114, 114))


def long_first(q):
    q = np.asarray(q, float)
    a = np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[3] - q[2])
    b = np.linalg.norm(q[2] - q[1]) + np.linalg.norm(q[0] - q[3])
    return q if a >= b else np.roll(q, -1, 0)


def hull_quad(pts):
    """Largest four-corner polygon on a convex hull, clockwise on screen."""
    h = cv2.convexHull(pts.astype(np.float32))[:, 0].astype(float)
    if len(h) < 4:
        return None
    if len(h) > 36:
        h = h[np.linspace(0, len(h), 36, endpoint=False).astype(int)]
    n = len(h)
    cr = lambda a, b, c: abs((b[..., 0] - a[..., 0]) * (c[..., 1] - a[..., 1]) - (b[..., 1] - a[..., 1]) * (c[..., 0] - a[..., 0]))
    best = (0, None)
    for i in range(n):
        for k in range(i + 2, n):
            A = cr(h[i], h[k], h[i + 1:k])
            rest = np.r_[np.arange(k + 1, n), np.arange(0, i)]
            if len(rest) == 0:
                continue
            B = cr(h[i], h[k], h[rest])
            v = A.max() + B.max()
            if v > best[0]:
                best = (v, (i, i + 1 + int(A.argmax()), k, int(rest[B.argmax()])))
    if best[1] is None:
        return None
    q = h[list(best[1])]
    x, y = q[:, 0], q[:, 1]
    return q if (x * np.roll(y, -1) - np.roll(x, -1) * y).sum() > 0 else q[::-1]


def _fit(t, v, w):
    """Weighted straight line v(t), shrugging off outliers."""
    k = np.array([0.0, np.average(v, weights=w)])
    wt = w.copy()
    for _ in range(8):
        A = np.c_[t, np.ones(len(t))] * wt[:, None]
        k = np.linalg.lstsq(A, v * wt, rcond=None)[0]
        r = np.abs(v - (k[0] * t + k[1]))
        wt = w / np.maximum(1.0, r / 0.25) ** 1.5
    r = np.abs(v - (k[0] * t + k[1]))
    return k, float(np.average(r < 0.6, weights=w))


def _white(img, c, r) -> bool:
    """Is a plain white ball there?"""
    x, y, k = int(round(c[0])), int(round(c[1])), max(1, int(0.55 * r))
    p = img[max(0, y - k):y + k + 1, max(0, x - k):x + k + 1].reshape(-1, 3).astype(np.float32)
    if len(p) == 0:
        return False
    hi, lo = p.max(1), p.min(1)
    return bool(np.mean((hi > 130) & (lo > 0.68 * hi)) > 0.8)


def _pale(img, c, r) -> float:
    """How far from any strong colour the ball is: the lowest channel, taken over its middle."""
    x, y, k = int(round(c[0])), int(round(c[1])), max(1, int(0.55 * r))
    p = img[max(0, y - k):y + k + 1, max(0, x - k):x + k + 1].reshape(-1, 3)
    return float(np.median(p.min(1))) if len(p) else 0.0


def _plain_rim(img, c, r) -> float:
    """How much of the ball's outer part has no colour. A stripe seen end-on
    is white in the middle too, but it has a coloured rim."""
    a = np.arange(32) * 2 * np.pi / 32
    q = np.concatenate([np.c_[c[0] + k * r * np.cos(a), c[1] + k * r * np.sin(a)] for k in (0.72, 0.82)])
    p = img[np.clip(np.floor(q[:, 1] + 0.5).astype(int), 0, img.shape[0] - 1), np.clip(np.floor(q[:, 0] + 0.5).astype(int), 0, img.shape[1] - 1)].astype(float)
    return float(np.mean(p.min(1) > 0.6 * p.max(1)))


def _solid(img, c, r) -> bool:
    """A white or cream ball rather than an empty ring with the cloth showing through."""
    return _white(img, c, r) or _pale(img, c, r) > 110 and not _hollow(img, c, r)


def _handle(img, cue, c, r) -> bool:
    """One of the four arrows some games put round a cue ball you can move:
    the same thing sits at all four corners."""
    d = np.asarray(c, float) - cue
    if not 1.5 * r < np.hypot(*d) < 4 * r:
        return False
    k = max(1, int(0.4 * r))
    look = lambda p: np.median(img[max(0, int(p[1]) - k):int(p[1]) + k + 1, max(0, int(p[0]) - k):int(p[0]) + k + 1].reshape(-1, 3).astype(float), 0)
    s = np.sign(d) * np.abs(d).mean()                   # the arrows sit on the diagonals
    p = [look(cue + s * m + 0.5) for m in ((1, 1), (-1, 1), (1, -1), (-1, -1))]
    bed = look(cue + (d / np.hypot(*d)) * 5 * r + 0.5)
    return all(np.isfinite(q).all() and np.abs(q - p[0]).max() < 40 and np.abs(q - bed).max() > 24 for q in p)


def _stick_end(img, cue, c, r, aim, bed) -> bool:
    """The end of the stick, taken for a ball: it's behind the cue ball, and
    the bed shows right beside it, where a ball would still be."""
    d = np.asarray(c, float) - cue
    n = np.hypot(*d)
    if n < 1.2 * r or math.cos(math.atan2(-d[1], -d[0]) - aim) < math.cos(math.radians(14)):
        return False
    d /= n
    s = np.array([-d[1], d[0]])
    at = lambda a, b: img[int(np.clip(round(c[1] + r * (a * s[1] + b * d[1])), 0, img.shape[0] - 1)),
                          int(np.clip(round(c[0] + r * (a * s[0] + b * d[0])), 0, img.shape[1] - 1))].astype(float)
    near = [q for q in (at(a, 0) for a in (1.8, 2.3, -1.8, -2.3)) if np.abs(q - bed).max() < 60] or [bed]
    return sum(min(np.abs(at(a, b) - q).max() for q in near) < 24 for a in (0.75, -0.75) for b in (-0.3, 0, 0.3)) >= 2


def _hollow(img, c, r) -> bool:
    """Same colour inside as around it: a ring drawn on the cloth, not a ball."""
    x, y, k = int(round(c[0])), int(round(c[1])), int(math.ceil(1.8 * r))
    y0, x0 = max(0, y - k), max(0, x - k)
    p = img[y0:y + k + 1, x0:x + k + 1].astype(np.float32)
    if p.size == 0:
        return True
    gy, gx = np.mgrid[y0:y0 + p.shape[0], x0:x0 + p.shape[1]]
    d = np.hypot(gx - c[0], gy - c[1])
    a, b = p[d < 0.65 * r], p[(d > 1.25 * r) & (d < 1.8 * r)]
    return len(a) == 0 or len(b) == 0 or np.abs(np.median(a, 0) - np.median(b, 0)).max() < 24


def _split(img, out, got, M, Mi, o, heat, med):
    """Touching balls can melt into one spot on the model's map. Where the map
    says "ball" but none was taken, look for a ball's outline in the picture."""
    from .vision import fit_ball
    R = float(np.median([b[1] for b in out.balls]))
    if R < 3.5:
        return
    ys, xs = np.nonzero(heat > 0.2)
    P = hmap(Mi, np.stack([(xs + 0.5) * ST - 0.5, (ys + 0.5) * ST - 0.5], 1)) if len(ys) else np.zeros((0, 2))
    H = heat[ys, xs]
    apart = lambda k: min(np.hypot(*(b[0] - P[k])) for b in out.balls)
    if not any(apart(k) > 1.15 * R for k in range(len(P))):
        return
    true = [f[1] for f in (fit_ball(img, b[0], R) for b in out.balls) if f is not None]
    R = float(np.median(true)) if true else R                # the model's own sizes run large
    fits = {}

    def look(c):
        k = (round(c[0]), round(c[1]))
        if k not in fits:
            fits[k] = fit_ball(img, np.asarray(c, float), R)
        return fits[k]

    def clear(c, skip=-1):
        return all(np.hypot(*(b[0] - c)) > 1.75 * R for i, b in enumerate(out.balls) if i != skip)

    loose = [k for k in range(len(P)) if apart(k) > 1.25 * R]
    if not loose:
        return
    for i, b in enumerate(out.balls):                    # first put merged spots onto a real ball
        if min(np.hypot(*(P[k] - b[0])) for k in loose) > 3 * R or look(b[0]) is not None:
            continue
        near = [k for k in range(len(P)) if np.hypot(*(P[k] - b[0])) < 1.2 * R]
        f = [f for f in (look(P[k]) for k in near) if f is not None and clear(f[0], i)]
        if f:
            c = min(f, key=lambda f: f[3])[0]
            out.balls[i], got[i] = (c, *b[1:]), (*hmap(M, [c])[0], got[i][2])
    g = out.ghost
    for k in sorted(loose, key=lambda k: -H[k])[:40]:
        if g is not None and g[1] > 0.5 and H[k] < 0.55 and np.hypot(*(P[k] - g[0])) < 0.6 * R and not _solid(img, P[k], R):       # the ghost ring, already known
            continue
        q = min(out.balls, key=lambda b: np.hypot(*(b[0] - P[k])))[0]
        d = P[k] - q
        n = np.hypot(*d)
        if n < 1.2 * R:
            continue
        f = [f for f in map(look, ([q + d / n * 2.03 * R, P[k] + 0.4 * R * d / n] if n < 2.6 * R else []) + [P[k]])
             if f is not None and clear(f[0]) and not _hollow(img, f[0], f[1])]
        if not f:
            continue
        f = min(f, key=lambda f: f[3])
        u, v = hmap(M, [f[0]])[0]
        x, y = np.clip([int((u + 0.5) / ST), int((v + 0.5) / ST)], 0, [heat.shape[1] - 1, heat.shape[0] - 1])
        if heat[y, x] < 0.2:
            continue
        z = o[1:5, y, x]
        z = np.exp(z - z.max())
        out.balls.append((f[0], R, KINDS[int(z.argmax())], float(heat[y, x]), z / z.sum()))
        got.append((u, v, med))


class BoardNet:
    def __init__(self, path: str | None = None):
        d = path or model_dir()
        if d is None:
            raise FileNotFoundError("recognition model not found (Recognition/model)")
        self.f = cv2.dnn.readNetFromONNX(os.path.join(d, "find.onnx"))
        self.r = cv2.dnn.readNetFromONNX(os.path.join(d, "read.onnx"))

    def _run(self, net, x):
        net.setInput(((x.astype(np.float32) / 255 - 0.45) / 0.25).transpose(2, 0, 1)[None])
        return net.forward()[0]

    # -------------------------------------------------------------- find
    def find(self, img):
        """(quad, score) of the most table-like region, or None."""
        h, w = img.shape[:2]
        s = min(FIND / w, FIND / h)
        M = np.array([[s, 0, (FIND - w * s) / 2], [0, s, (FIND - h * s) / 2], [0, 0, 1.0]])
        o = self._run(self.f, _warp(img, M, (FIND, FIND), s))
        p = _sig(o[0])
        n, cc, st, _ = cv2.connectedComponentsWithStats((p > 0.5).astype(np.uint8), connectivity=4)
        if n < 2:
            return None
        j = 1 + int(np.argmax([p[cc == i].sum() for i in range(1, n)]))
        if st[j, cv2.CC_STAT_AREA] < 40:
            return None
        ys, xs = np.nonzero(cc == j)
        # cell outlines, so the quad spans whole cells
        pts = np.concatenate([np.c_[xs + dx, ys + dy] for dx in (0, 1) for dy in (0, 1)])
        q = hull_quad(pts)
        if q is None:
            return None
        return long_first(hmap(np.linalg.inv(M), q * ST - 0.5)), float(p[cc == j].mean())

    # -------------------------------------------------------------- read
    def _raw(self, img, quad):
        quad = long_first(quad)
        x, y, w, h = BOX
        dst = np.float32([(x, y), (x + w, y), (x + w, y + h), (x, y + h)])
        M = cv2.getPerspectiveTransform(quad.astype(np.float32), dst).astype(float)
        side = (np.linalg.norm(quad[1] - quad[0]) + np.linalg.norm(quad[2] - quad[3])) / 2
        return self._run(self.r, _warp(img, M, (READ_W, READ_H), w / side)), M

    def _lines(self, o):
        """Nose corners in the straightened view, and how sure the lines are."""
        H4, W4 = o.shape[1:]
        x, y, w, h = BOX
        fits, conf = [], []
        for ch, along in ((10, 0), (11, 0), (12, 1), (13, 1)):
            z = o[ch] if along == 0 else o[ch].T                 # across, along
            e = np.exp(z - z.max(0))
            p = e / e.sum(0)
            k = p.argmax(0)
            idx = np.arange(p.shape[0])[:, None]
            near = np.abs(idx - k[None]) <= 2
            pw = p * near
            mass = pw.sum(0)
            pos = (pw * (idx + 0.5)).sum(0) / mass
            t = np.arange(p.shape[1]) + 0.5
            a, b = ((x / ST + 6, (x + w) / ST - 6) if along == 0 else (y / ST + 5, (y + h) / ST - 5))
            m = (t > a) & (t < b)
            f, ok = _fit(t[m], pos[m], mass[m] ** 2 + 1e-3)
            fits.append(f)
            conf.append(ok * float(np.median(mass[m])))
        (a1, b1), (a2, b2), (c1, d1), (c2, d2) = fits              # y = a x + b ; x = c y + d
        X = lambda a, b, c, d: ((c * b + d) / (1 - a * c), a * (c * b + d) / (1 - a * c) + b)
        q = np.array([X(a1, b1, c1, d1), X(a1, b1, c2, d2), X(a2, b2, c2, d2), X(a2, b2, c1, d1)])
        return q * ST - 0.5, min(conf)

    def read(self, img, quad, passes: int = 3) -> Read | None:
        """Read the board inside `quad`, re-straightening until it settles."""
        for i in range(passes):
            o, M = self._raw(img, quad)
            Mi = np.linalg.inv(M)
            qc, conf = self._lines(o)
            new = hmap(Mi, qc)
            side = np.linalg.norm(new[1] - new[0])
            if not np.isfinite(new).all() or side < 40 or not cv2.isContourConvex(new.astype(np.float32)):
                return None
            moved = np.abs(new - long_first(quad)).max() / side
            quad = new
            if moved < 0.012:
                break
        return self._decode(img, o, M, Mi, quad, conf)

    def _decode(self, img, o, M, Mi, quad, conf):
        out = Read(quad, conf)
        heat = _sig(o[0])
        pk = (heat >= cv2.dilate(heat, np.ones((3, 3), np.uint8))) & (heat > 0.3)
        ys, xs = np.nonzero(pk)
        got = []
        for y, x in sorted(zip(ys, xs), key=lambda t: -heat[t]):
            cx, cy = (x + float(np.clip(o[5, y, x], -0.5, 1.5))) * ST - 0.5, (y + float(np.clip(o[6, y, x], -0.5, 1.5))) * ST - 0.5
            r = math.exp(float(np.clip(o[7, y, x], -1.5, 3))) * ST
            if any((cx - g[0]) ** 2 + (cy - g[1]) ** 2 < (1.1 * min(r, g[2])) ** 2 for g in got):
                continue
            got.append((cx, cy, r))
            c = hmap(Mi, [(cx, cy)])[0]
            e = hmap(Mi, [(cx + r, cy), (cx, cy + r)]) - c
            z = o[1:5, y, x]
            z = np.exp(z - z.max())
            z /= z.sum()
            out.balls.append((c, math.sqrt(abs(e[0, 0] * e[1, 1] - e[0, 1] * e[1, 0])), KINDS[int(z.argmax())], float(heat[y, x]), z))
        for ch, name, thr in ((8, "ghost", 0.35), (9, "pockets", 0.3)):
            z = _sig(o[ch])
            m = (z >= cv2.dilate(z, np.ones((3, 3), np.uint8))) & (z > thr)
            found = []
            for y, x in zip(*np.nonzero(m)):
                y0, y1, x0, x1 = max(0, y - 1), y + 2, max(0, x - 1), x + 2
                q = z[y0:y1, x0:x1]
                gy, gx = np.mgrid[y0:y0 + q.shape[0], x0:x0 + q.shape[1]] + 0.5
                found.append((hmap(Mi, [((q * gx).sum() / q.sum() * ST - 0.5, (q * gy).sum() / q.sum() * ST - 0.5)])[0], float(z[y, x])))
            found.sort(key=lambda t: -t[1])
            if name == "ghost":
                out.ghost = found[0] if found else None
            else:
                out.pockets = found[:6]
        # printed spots are smaller than the balls; a game's own ghost ring isn't a ball
        if out.balls:
            med = float(np.median([g[2] for g in got]))
            g = out.ghost
            keep = [i for i, b in enumerate(out.balls) if got[i][2] > 0.72 * med and not (b[3] < 0.6 and _hollow(img, b[0], b[1])) and not (
                g is not None and b[3] < 0.55 and b[3] < g[1] + 0.15 and np.hypot(*(b[0] - g[0])) < 0.5 * b[1] and not _solid(img, b[0], b[1]))]
            out.balls, got = [out.balls[i] for i in keep], [got[i] for i in keep]
            _split(img, out, got, M, Mi, o, heat, med)
        # one cue ball: the most cue-like, if any ball is
        cues = [i for i, b in enumerate(out.balls) if b[2] == "cue"]
        if len(cues) > 1:
            keep = max(cues, key=lambda i: out.balls[i][4][0] * out.balls[i][3] + 0.5 * _white(img, *out.balls[i][:2]))
            for i in cues:
                if i != keep:
                    b = out.balls[i]
                    out.balls[i] = (b[0], b[1], KINDS[1 + int(b[4][1:].argmax())], b[3], b[4])
        ci = next((i for i, b in enumerate(out.balls) if b[2] == "cue"), None)
        if ci is None and out.balls:
            likely = max(range(len(out.balls)), key=lambda i: out.balls[i][4][0])
            pale = [_white(img, b[0], b[1]) for b in out.balls]
            g, r = out.ghost, float(np.median([b[1] for b in out.balls]))
            if out.balls[likely][4][0] > 0.25:
                ci = likely
            elif g is not None and g[1] > 0.5 and _white(img, g[0], r):   # touching shot: the ghost ring is drawn over the cue ball
                near = [i for i, b in enumerate(out.balls) if np.hypot(*(b[0] - g[0])) > 0.7 * b[1]]
                out.balls, got = [out.balls[i] for i in near], [got[i] for i in near]
                got.append((*hmap(M, [g[0]])[0], med))
                out.balls.append((g[0], r, "cue", g[1], np.array([1.0, 0, 0, 0])))
                ci = len(out.balls) - 1
            elif sum(pale) == 1:
                ci = pale.index(True)
            elif not any(pale):                                  # a cream cue ball: clearly the palest of them
                v = [_pale(img, b[0], b[1]) for b in out.balls]
                k = int(np.argmax(v))
                if out.balls[k][4][0] > 0.05 and v[k] > 110 and v[k] > 1.35 * max(v[:k] + v[k + 1:], default=0):
                    ci = k
            if ci is not None:
                b = out.balls[ci]
                out.balls[ci] = (b[0], b[1], "cue", b[3], b[4])
        if ci is not None:                                       # is there a ball that's white all over instead?
            rim = [_plain_rim(img, b[0], b[1]) for b in out.balls]
            k = max((i for i, b in enumerate(out.balls) if _white(img, b[0], b[1])), key=lambda i: rim[i], default=ci)
            if rim[k] > 0.9 and rim[ci] < 0.75:
                b, w = out.balls[k], out.balls[ci]
                out.balls[k] = (b[0], b[1], "cue", b[3], b[4])
                out.balls[ci] = (w[0], w[1], KINDS[1 + int(w[4][1:].argmax())], w[3], w[4])
                ci = k
            q = out.balls[ci]
            keep = [i for i, b in enumerate(out.balls) if i == ci or b[3] > 0.7 or not _handle(img, q[0], b[0], q[1])]
            out.balls, got, ci = [out.balls[i] for i in keep], [got[i] for i in keep], keep.index(ci)
            c, r = hmap(M, [out.balls[ci][0]])[0], None
            c = (c + 0.5) / ST
            r = max(1.2, got[ci][2] / ST)
            gy, gx = np.mgrid[0:o.shape[1], 0:o.shape[2]] + 0.5
            m = (gx - c[0]) ** 2 + (gy - c[1]) ** 2 <= r * r
            seen = _sig(o[16][m])
            v = np.array([(o[14][m]).sum(), (o[15][m]).sum()]) if m.any() else np.zeros(2)
            if m.any() and np.hypot(*v) > 1e-6:
                v /= np.hypot(*v)
                p0 = hmap(M, [out.balls[ci][0]])[0]
                d = hmap(Mi, [p0 + 3 * v])[0] - hmap(Mi, [p0 - 3 * v])[0]
                out.aim, out.aim_conf = math.atan2(d[1], d[0]), float(seen.mean())
                if out.ghost is not None and out.ghost[1] > 0.45:     # the game's ghost ball pins the direction down
                    g = out.ghost[0] - out.balls[ci][0]
                    a = math.atan2(g[1], g[0])
                    if np.hypot(*g) > 2.5 * out.balls[ci][1] and abs(math.atan2(math.sin(a - out.aim), math.cos(a - out.aim))) < 0.6:
                        out.aim, out.aim_conf = a, max(out.aim_conf, out.ghost[1])
                if out.aim_conf > 0.4:
                    q = out.balls[ci]
                    gx, gy = np.meshgrid((np.arange(12) + 0.5) / 12 * o.shape[2] * ST, (np.arange(8) + 0.5) / 8 * o.shape[1] * ST)
                    p = np.round(hmap(Mi, np.c_[gx.ravel(), gy.ravel()])).astype(int)
                    bed = np.median(img[np.clip(p[:, 1], 0, img.shape[0] - 1), np.clip(p[:, 0], 0, img.shape[1] - 1)].astype(float), 0)
                    out.balls = [b for b in out.balls if b is q or b[3] > 0.78 or not _stick_end(img, q[0], b[0], b[1], out.aim, bed)]
        return out

    def __call__(self, img):
        f = self.find(img)
        return None if f is None else self.read(img, f[0])
