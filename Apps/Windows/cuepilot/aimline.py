"""Exact aim angle from the pixels, given a rough direction.

A cue or a guide line is a long strip with two straight edges of opposite
sign. Behind the ball (cue) and ahead of it (guide), the strip is searched
for in a patch turned to the rough direction, by summing the signed
sideways gradient along every candidate line. The pair of edges with the
strongest sums gives the strip; its middle line is the aim.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import cv2
import numpy as np


@dataclass
class Strip:
    angle: float      # image radians, the way the ball will travel
    offset: float     # px the strip misses the ball centre by
    width: float
    score: float      # 0..1, share of the strip's length with both edges seen
    span: float       # px
    ahead: bool
    far: float = 0.0  # px from the ball's centre to its far end


PLANES = np.float32([(0.114, 0.587, 0.299), (-0.7, 0, 0.7)])      # grey, red minus blue


def _sample(img, X, Y):
    """Grey and red-blue values at image points: (2, stations, across)."""
    P = cv2.remap(img, X.astype(np.float32), Y.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return np.moveaxis(P.astype(np.float32) @ PLANES.T, 2, 0)


def _inside(c, d, t, shape):
    p = c + t[:, None] * d
    ok = (p[:, 0] > 1) & (p[:, 0] < shape[1] - 2) & (p[:, 1] > 1) & (p[:, 1] < shape[0] - 2)
    return t if ok.all() else t[: int(np.argmin(ok))]


def _search(img, c, d, n, R, reach, slop, wide=1.9, keep=4):
    """Coarse: likely pairs of opposite edges, best first: (score, plane, (m, o), (m, o), sign)."""
    t0, t1 = 1.25 * R, max(1.25 * R + 24, reach * R)
    t = _inside(c, d, np.linspace(t0, t1, 48), img.shape)
    if len(t) < 10:
        return []
    mm = math.tan(math.radians(slop))
    ds = max(0.5, R / 16)
    S = R + 3 * ds + t[-1] * mm
    s = np.arange(-S, S + ds, ds)
    both = _sample(img, c[0] + t[:, None] * d[0] + s[None] * n[0], c[1] + t[:, None] * d[1] + s[None] * n[1])
    ms = np.linspace(-mm, mm, 2 * int(math.ceil(mm * t[-1] / (1.3 * ds))) + 1)
    o = np.arange(-R, R + ds / 2, ds)
    i = np.rint((o[None, :, None] + ms[:, None, None] * t + S) / ds).astype(np.intp)
    np.clip(i, 0, len(s) - 1, out=i)
    i += np.arange(len(t)) * len(s)
    tm, dm = t[len(t) // 2], ms[1] - ms[0]
    rm = 2 + int(0.02 / dm)
    # a strip that points at the ball beats one that merely passes near it
    prior = (1 - 0.6 * (o[None] / R) ** 2) * (1 - 0.25 * (ms[:, None] / mm) ** 2)
    out = []
    for k, P in enumerate(both):
        P = cv2.GaussianBlur(P, (3, 1), 0.7)
        D = np.zeros_like(P)
        D[:, 1:-1] = P[:, 2:] - P[:, :-2]
        noise = float(np.median(np.abs(D))) * 1.5 + 1.0
        cap = 4 * noise + 5
        D = np.clip(D, -cap, cap)
        D[np.abs(D) < 1.5 * noise] = 0
        A = D.ravel()[i].sum(2) / (cap * len(t))
        for sg in (1, -1):
            e1, e2 = np.maximum(sg * A, 0), np.maximum(-sg * A, 0)
            for q in np.argpartition(e1, -12, axis=None)[-12:]:
                mi, oi = divmod(int(q), e1.shape[1])
                lo, hi = max(0, mi - rm), min(len(ms), mi + rm + 1)
                gap = o[None] + ms[lo:hi, None] * tm - (o[oi] + ms[mi] * tm)
                z = np.where((gap > 0.8) & (gap < wide * R), e2[lo:hi], 0)
                j = int(np.argmax(z))
                x, y = e1[mi, oi], z.flat[j]
                mj, oj = divmod(j, z.shape[1])
                v = (min(x, y) + 0.3 * max(x, y)) * prior[(mi + lo + mj) // 2, (oi + oj) // 2]
                if v > 0.1:
                    out.append((v, k, (ms[mi], o[oi]), (ms[lo + mj], o[oj]), sg))
    out.sort(key=lambda q: -q[0])
    pick = []
    for q in out:
        axis = lambda q: ((q[2][0] + q[3][0]) / 2, (q[2][1] + q[3][1]) / 2)
        if all(abs((axis(q)[0] - axis(r)[0]) * tm + axis(q)[1] - axis(r)[1]) > 0.12 * R or q[1] != r[1] for r in pick):
            pick.append(q)
            if len(pick) >= keep:
                break
    return pick


def _side(img, c, hint, R, ahead, reach, slop):
    d = np.array([math.cos(hint), math.sin(hint)]) * (1 if ahead else -1)
    n = np.array([-d[1], d[0]])
    best = None
    for cand in _search(img, c, d, n, R, reach, slop, 2.3 if ahead else 1.9):
        st = _refine(img, c, d, n, R, ahead, reach, slop, *cand[1:])
        if st is not None:
            q = st.score * min(st.span, 14 * R) * (1 - 0.6 * (st.offset / R) ** 2)
            if best is None or q > best[0]:
                best = (q, st)
        if best is not None and best[1].score > 0.9 and abs(best[1].offset) < 0.15 * R:
            break
    return None if best is None else best[1]


def _refine(img, c, d, n, R, ahead, reach, slop, k, e1, e2, sg):
    """Follow both edges with sub-pixel steps for as far as they run."""
    ds = 0.25
    t = _inside(c, d, np.arange(1.2 * R, 45 * R, max(1.0, R / 6)), img.shape)
    lines, seen = [], []
    lim = reach * R                                   # trust the coarse fit this far, then extend
    for (m, o_), sgn in ((e1, sg), (e2, -sg)):
        hit = None
        for win, far in ((max(1.6, R / 10), lim), (1.4, 1.6 * lim), (1.2, 1e9), (1.0, 1e9)):
            s = np.arange(-win - 1.0, win + 1.01, ds)
            # sample around the current line itself
            X = c[0] + t[:, None] * (d[0] + m * n[0]) + (o_ + s[None]) * n[0]
            Y = c[1] + t[:, None] * (d[1] + m * n[1]) + (o_ + s[None]) * n[1]
            P = _sample(img, X, Y)[k]
            D = np.maximum(sgn * (P[:, 4:] - P[:, :-4]), 0)       # step across 1 px
            top = D.max(1)
            ref = np.median(top[t < lim]) if (t < lim).any() else 0
            hit = (top > max(5.0, 0.35 * ref)) & (t < far)
            if hit.sum() < 8:
                return None
            # stop where the strip has clearly ended; the gaps in a dashed line are shorter
            miss = np.convolve((~hit).astype(float), np.ones(13) / 13, "valid")
            on = np.nonzero(miss < 0.35)[0]           # the strip may start after a gap
            if len(on):
                gone = np.nonzero(miss[on[0]:] > 0.8)[0]
                if len(gone):
                    hit[on[0] + gone[0]:] = False
            if hit.sum() < 8:
                return None
            w = np.where(D > 0.5 * top[:, None], D, 0)
            x = o_ + m * t + (w * s[2:-2]).sum(1) / np.maximum(w.sum(1), 1e-6)
            wt = hit * np.minimum(top / max(ref, 1), 1.5)
            for _ in range(4):
                A = np.c_[t, np.ones(len(t))] * wt[:, None]
                q = np.linalg.lstsq(A, x * wt, rcond=None)[0]
                wt = hit * np.minimum(top / max(ref, 1), 1.5) / np.maximum(1, np.abs(x - q[0] * t - q[1]) / 0.3)
            m, o_ = q
        lines.append((m, o_))
        seen.append(hit & (np.abs(x - m * t - o_) < 1.0))
    m, o_ = (lines[0][0] + lines[1][0]) / 2, (lines[0][1] + lines[1][1]) / 2
    both = seen[0] & seen[1]
    if both.sum() < 8 or abs(o_) > 0.75 * R or abs(m) > 1.4 * math.tan(math.radians(slop)):
        return None
    tt = t[both]
    a = math.atan2(*(d + m * n)[::-1]) + (0 if ahead else math.pi)
    near = (t >= tt[0]) & (t <= tt[-1])
    return Strip(math.atan2(math.sin(a), math.cos(a)), o_, abs((lines[1][0] - lines[0][0]) * tt.mean() + lines[1][1] - lines[0][1]),
                 float(both[near].mean()), float(tt[-1] - tt[0]), ahead, float(tt[-1]))


def lean(c, angle, quad) -> float:
    """How much a raised stick's picture turns away from the shot, per unit of
    tilt. Seen from above, whatever is higher than the table is pushed out
    from the middle of the picture, and a stick's butt is higher than its tip."""
    q = np.asarray(quad, float)
    p = (np.asarray(c, float) - q.mean(0)) / max(np.linalg.norm(q[1] - q[0]), 1e-6)
    return math.cos(angle) * p[1] - math.sin(angle) * p[0]


def dashed(s: Strip, R: float) -> bool:
    """A thin broken line. That's a guide the game drew, never a stick, so it
    always points away from the cue ball."""
    return s.width < 0.3 * R and 0.35 < s.score < 0.75


def ends_at_ball(s: Strip, c, R: float, balls) -> bool:
    """A thin line from the cue ball that stops where a ball would touch the
    first one in its way. That's a guide, so it points away from the cue ball."""
    if s.width > 0.42 * R or s.far - s.span > 1.9 * R or not len(balls):
        return False
    u = np.array([math.cos(s.angle), math.sin(s.angle)]) * (1 if s.ahead else -1)
    q = np.asarray(balls, float).reshape(-1, 2) - np.asarray(c, float)
    x, y = q @ u, np.abs(q @ [-u[1], u[0]] - s.offset)
    x = x[(x > 0) & (y < 1.95 * R)] - np.sqrt(4 * R * R - y[(x > 0) & (y < 1.95 * R)] ** 2)
    return len(x) > 0 and -0.3 * R < x.min() - s.far < 1.8 * R


def after_hit(s: Strip, c, R: float, balls) -> bool:
    """With a ball touching the cue ball, a thin line through that ball's middle
    shows where it goes, and a short one square to it shows where the cue ball
    goes. Neither says how you're aiming."""
    if s.width > 0.42 * R or not len(balls):
        return False
    u = np.array([math.cos(s.angle), math.sin(s.angle)]) * (1 if s.ahead else -1)
    q = np.asarray(balls, float).reshape(-1, 2) - np.asarray(c, float)
    x, y = q @ u, np.abs(q @ [-u[1], u[0]])
    return bool(((np.hypot(x, y) < 2.3 * R) & ((x > 0) & (y < 0.35 * R) | (np.abs(x) < 0.25 * R) & (s.far < 6 * R))).any())


def _turned(s: Strip) -> Strip:
    a = s.angle + math.pi
    return replace(s, angle=math.atan2(math.sin(a), math.cos(a)), ahead=not s.ahead)


def over_rail(s: Strip, c, R: float, quad) -> bool:
    """Does the strip run on past the cushion? A stick can; a guide drawn on
    the table rarely does."""
    if dashed(s, R):
        return False
    q = np.asarray(quad, float)
    e = np.asarray(c, float) + (s.far if s.ahead else -s.far) * np.array([math.cos(s.angle), math.sin(s.angle)])
    d = np.roll(q, -1, 0) - q
    n = np.c_[d[:, 1], -d[:, 0]] / np.linalg.norm(d, axis=1)[:, None]
    n *= np.where(((q.mean(0) - q) * n).sum(1) > 0, -1, 1)[:, None]          # outward
    return bool((((e - q) * n).sum(1)).max() > 1.5 * R)


def fit_aim(img, c, R, hint, reach: float = 16.0, slop: float = 7.0, quad=None, tilt: float = 0.0, touching: bool = True, balls=()):
    """(angle, source, score, guide strip, stick strip) or None.
    img: BGR; c: cue-ball centre; hint: rough angle; tilt: see lean();
    touching: is a ball right against the cue ball? balls: centres of the others"""
    o = np.asarray(c, float)
    a, b = (s if s is None or not after_hit(s, o, R, balls) else None
            for s in (_side(img, o, hint, R, True, reach, slop), _side(img, o, hint, R, False, reach, slop)))
    if a is None and b is None:
        return None
    wrap = lambda v: math.atan2(math.sin(v), math.cos(v))
    # the hint was back to front?
    if b is None and quad is not None and over_rail(a, o, R, quad):
        a, b = None, _turned(a)
    elif b is not None and dashed(b, R) and (a is None or a.width > 0.3 * R and strength(b, R) > 2):
        a, b = _turned(b), None if a is None else _turned(a)
    elif b is not None and (a is None or a.width > 1.3 * b.width) and ends_at_ball(b, o, R, balls) and not (quad is not None and over_rail(b, o, R, quad)):
        a, b = _turned(b), None if a is None else _turned(a)
    stick = None if b is None else wrap(b.angle - (tilt * lean(o, b.angle, quad) if tilt and quad is not None else 0.0))
    if a is not None and b is not None:
        d = abs(math.degrees(wrap(stick - a.angle)))
        # The game drew the guide on the table, so it has no lean. But with a ball
        # touching, a line from the cue ball can be where it goes after the hit.
        if d > 0.15 and (d < 4 or not touching) and good_guide(a, R):
            return a.angle, "guide", a.score, a, b
        if d >= 4 and stick_beats(b, a, R):
            return stick, "stick", b.score, a, b
        if d < 1.2:
            wa, wb = (a.score * a.span) ** 2, (b.score * b.span) ** 2
            return wrap(a.angle + wrap(stick - a.angle) * wb / (wa + wb)), "stick+guide", max(a.score, b.score), a, b
    q = lambda s: 0.0 if s is None else s.score * s.span * (1 - 0.6 * abs(s.offset) / R)
    if q(a) >= q(b):
        return a.angle, "guide", a.score, a, b
    return stick, "stick", b.score, a, b


def strength(s: Strip | None, R: float) -> float:
    """How surely this is the stick or guide: long, unbroken and through the ball's centre. 14 is the most."""
    return 0.0 if s is None else s.score * min(s.span, 14 * R) / R * math.exp(-0.5 * (s.offset / (0.15 * R)) ** 2)


def chosen(r, R: float) -> float:
    """Strength behind a fit_aim answer."""
    g, s = strength(r[3], R), strength(r[4], R)
    return g if r[1] == "guide" else s if r[1] == "stick" else g + s


def stick_beats(b: Strip, a: Strip, R: float) -> bool:
    return b.width > a.width and strength(b, R) > max(5.0, 0.6 * strength(a, R))


def _printed(s: Strip, out, R: float, axis: float) -> bool:
    """A thin line running straight through the ball, square to the table: the
    head line, not an aim."""
    t = math.degrees(s.angle - axis) % 90
    return min(t, 90 - t) < 1 and s.width < 0.42 * R and any(
        math.cos(q.angle - s.angle) < -0.9998 and abs(q.width - s.width) < 0.12 * R for _, q in out)


def sweep(img, c, R, hint=None, quad=None, balls=()):
    """Look all the way round the ball for a stick or guide through its centre.
    quad: the table's corners, to leave out lines printed on it.
    Returns (rough aim, strength) or None. The strip gives the line; which
    way along it comes from the stick lying over the rail or being the wider
    one, or else from the hint."""
    o, cand, out = np.asarray(c, float), [], []
    for h in np.arange(0, 2 * math.pi, math.radians(12)):
        d = -np.array([math.cos(h), math.sin(h)])
        n = np.array([-d[1], d[0]])
        cand += [(q[0], d, n, q[1:]) for q in _search(img, o, d, n, R, 16.0, 7.0, 1.3, keep=2)]
    cand.sort(key=lambda q: -q[0])
    for _, d, n, q in cand[:14]:
        s = _refine(img, o, d, n, R, False, 16.0, 7.0, *q)
        if s is not None and not after_hit(s, o, R, balls):
            out.append((strength(s, R), s))
    if quad is not None:
        axis = math.atan2(*(quad[1] - quad[0])[::-1])
        out = [q for q in out if not _printed(q[1], out, R, axis)]
    if not out:
        return None
    v, s = max(out, key=lambda q: q[0])
    if quad is not None:
        w, k = max(((w, q) for w, q in out if w > max(5.0, 0.5 * v) and over_rail(q, o, R, quad)), key=lambda q: q[0], default=(0, None))
        if k is not None:
            return k.angle, w
    # a game may draw several thin lines from the ball; the stick is the thick one
    w, k = max(((w, q) for w, q in out if w > max(5.0, 0.5 * v)), key=lambda q: q[1].width, default=(v, s))
    if k.width > 0.42 * R and k.width > 1.3 * s.width:
        return k.angle, w
    if dashed(s, R) or ends_at_ball(s, o, R, balls):
        return s.angle + math.pi, v
    if hint is not None:
        return (s.angle if math.cos(s.angle - hint) > 0 else s.angle + math.pi), v
    if v < 5:
        return None
    other = [q for w, q in out if w > 0.4 * v and math.cos(q.angle - s.angle) < -0.998]
    if other:
        return (s.angle if s.width > other[0].width else other[0].angle), v
    return (s.angle, v) if s.width > 0.42 * R else None


def good_guide(s: Strip | None, R: float) -> bool:
    if s is None:
        return False
    if s.score > 0.8 and s.span > 10 * R and abs(s.offset) < 0.3 * R:
        return True
    if dashed(s, R) and s.score > 0.45 and s.span > 8 * R and abs(s.offset) < 0.08 * R:
        return True
    if s.score > 0.9 and s.span > 5 * R and s.width < 0.42 * R and abs(s.offset) < 0.12 * R:      # short, but clean
        return True
    # a faint beam exactly as wide as the ball
    return s.score > 0.33 and s.span > 4 * R and abs(s.width - 2 * R) < 0.1 * R and abs(s.offset) < 0.06 * R


def on_guide(r, R: float) -> np.ndarray:
    """How far to move the cue ball sideways so it sits on the game's own guide
    line, for games where the line starts at the ball's true centre."""
    g = r[3]
    if r[1] == "stick" or not good_guide(g, R) or abs(g.offset) > 0.12 * R:
        return np.zeros(2)
    return g.offset * np.array([-math.sin(g.angle), math.cos(g.angle)])


def guide_is_centred(seen) -> bool:
    """seen: (lean, guide offset in R), one per place the ball has been. In 3D
    games the guide lies below the balls and looks pushed to one side, more so
    further from the middle; then the ball is the better measure. False until
    there's enough to tell."""
    q = np.array(seen, float).reshape(-1, 2)
    if len(q) < 5 or np.abs(q[:, 0]).sum() < 0.4:
        return False
    return abs((q[:, 0] * q[:, 1]).sum() / (q[:, 0] ** 2).sum()) < 0.2


def tilt_from(seen, least: int = 3) -> float:
    """seen: (lean, stick angle minus true angle) pairs. 0 until it's clear."""
    q = np.array([s for s in seen[-60:] if abs(s[0]) > 0.04], float).reshape(-1, 2)
    if len(q) < least or np.abs(q[:, 0]).sum() < 0.3:
        return 0.0
    k, w = q[:, 1] / q[:, 0], np.abs(q[:, 0])
    o = np.argsort(k)
    k = float(k[o][np.searchsorted(np.cumsum(w[o]), w.sum() / 2)])          # weighted median
    left, before = np.median(np.abs(q[:, 1] - k * q[:, 0])), np.median(np.abs(q[:, 1]))
    return k if left < 0.6 * before and abs(k) < 0.5 else 0.0
