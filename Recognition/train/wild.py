"""Randomised pool boards for training the recogniser.

Every frame draws a different table: cloth, cushion layers, rails, pockets,
ball art, cue, guide line, on-table graphics, window furniture and camera
tilt are all sampled independently, so the model has to learn what a board
is, not what one game looks like. Labels are exact.

Table space: the cushion-nose rectangle is [0, L] x [0, W], L = 100.
Labels per frame (image px): nose corners, balls (centre, radius, kind),
pockets, aim angle, ghost-ball centre.
"""
from __future__ import annotations

import colorsys
import math

import cv2
import numpy as np

SH = 4
ONE = 1 << SH
FONTS = (cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX, cv2.FONT_HERSHEY_TRIPLEX, cv2.FONT_HERSHEY_COMPLEX)
CLASSIC = {1: (240, 195, 25), 2: (25, 65, 190), 3: (215, 35, 35), 4: (105, 40, 145), 5: (240, 120, 25),
           6: (20, 120, 60), 7: (125, 25, 35), 8: (18, 18, 18)}
SNOOKER = [(170, 20, 25), (235, 205, 30), (20, 110, 60), (110, 60, 25), (25, 70, 185), (235, 130, 160)]


def _p(v):
    return tuple(int(round(float(c) * ONE)) for c in v)


def _c(col):
    return tuple(float(np.clip(v, 0, 255)) for v in np.atleast_1d(col))


def line(img, a, b, col, th):
    cv2.line(img, _p(a), _p(b), _c(col), max(1, int(round(th))), cv2.LINE_AA, SH)


def disc(img, c, r, col, th=-1):
    if r > 0.3:
        cv2.circle(img, _p(c), int(round(r * ONE)), _c(col), th if th < 0 else max(1, int(round(th))), cv2.LINE_AA, SH)


def poly(img, pts, col):
    cv2.fillPoly(img, [np.round(np.asarray(pts, float) * ONE).astype(np.int32)], _c(col), cv2.LINE_AA, SH)


def hsv(h, s, v):
    r, g, b = colorsys.hsv_to_rgb(h % 1.0, min(max(s, 0), 1), min(max(v, 0), 1))
    return np.array([b, g, r]) * 255


def rand_col(rng, s=(0, 1), v=(0, 1)):
    return hsv(rng.random(), rng.uniform(*s), rng.uniform(*v))


def hmap(H, pts):
    p = np.c_[np.atleast_2d(np.asarray(pts, float)), np.ones(len(np.atleast_2d(pts)))] @ H.T
    return p[:, :2] / p[:, 2:3]


def unit(v):
    v = np.asarray(v, float)
    return v / max(np.linalg.norm(v), 1e-9)


# ------------------------------------------------------------------ backdrop
def backdrop(rng, w, h):
    mode = rng.random()
    base = rand_col(rng, (0, 0.8), (0.02, 0.95))
    if mode < 0.35:
        img = np.empty((h, w, 3), np.float32)
        img[:] = base
    elif mode < 0.75:
        a, b = base, rand_col(rng, (0, 0.8), (0.02, 0.95))
        t = np.linspace(0, 1, h if rng.random() < 0.6 else w, dtype=np.float32)
        img = (a[None] * (1 - t[:, None]) + b[None] * t[:, None]).astype(np.float32)
        img = np.repeat(img[:, None], w, 1) if len(t) == h else np.repeat(img[None], h, 0)
        img = img.copy()
    else:
        small = rng.uniform(0, 255, (rng.integers(2, 9), rng.integers(2, 9), 3)).astype(np.float32)
        img = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC) * rng.uniform(0.15, 0.9)
    img = np.clip(img, 0, 255).astype(np.uint8)
    for _ in range(rng.integers(0, 9)):
        x, y = rng.integers(0, w), rng.integers(0, h)
        ww, hh = rng.integers(10, max(12, w // 3)), rng.integers(8, max(10, h // 4))
        col = _c(rand_col(rng, (0, 0.9), (0.05, 1)))
        if rng.random() < 0.6:
            cv2.rectangle(img, (int(x), int(y)), (int(x + ww), int(y + hh)), col, -1)
        else:
            disc(img, (x, y), hh / 2, col)
        if rng.random() < 0.5:
            cv2.putText(img, _word(rng), (int(x) + 3, int(y + hh * 0.7)), FONTS[rng.integers(4)], rng.uniform(0.3, 1.1),
                        _c(rand_col(rng, (0, 0.5), (0, 1))), int(rng.integers(1, 3)), cv2.LINE_AA)
    return img


def _word(rng):
    return ["8 BALL", "YOUR TURN", "Player 1", "1,250", "Lv 42", "WIN", "0:24", "Shop", "Menu", "SOLIDS", "Practice",
            "FOUL", "Break", "Spin", "Power", "New game", "CPU", "Score 0 - 0", "Restart"][rng.integers(19)]


# ------------------------------------------------------------------ balls
def ball_set(rng):
    mode = rng.choice(["classic", "classic", "classic", "flat", "snooker", "two", "wildcol"])
    cols = {n: np.array(c[::-1], float) for n, c in CLASSIC.items()}
    if mode == "wildcol":
        cols = {n: rand_col(rng, (0.55, 1), (0.35, 1)) for n in range(1, 8)}
        cols[8] = np.array([15.0, 15, 15])
    elif mode == "snooker":
        cols = {n: np.array(SNOOKER[0 if n < 5 else n - 4][::-1], float) for n in range(1, 8)}
        cols[8] = np.array([15.0, 15, 15])
    elif mode == "two":
        a, b = (np.array(c, float) for c in ([(30, 30, 200), (30, 205, 240)] if rng.random() < 0.7
                                             else [rand_col(rng, (0.6, 1), (0.4, 1)), rand_col(rng, (0.6, 1), (0.4, 1))]))
        cols = {n: a if n % 2 else b for n in range(1, 8)}
        cols[8] = np.array([15.0, 15, 15])
    for n in cols:
        cols[n] = np.clip(cols[n] * rng.uniform(0.85, 1.12) + rng.uniform(-10, 10, 3), 0, 255)
    cols[8] = np.full(3, rng.uniform(5, 45))
    shade = rng.choice(["sphere", "sphere", "radial", "flat"])
    return dict(mode=mode, cols=cols, shade=shade, numbers=mode in ("classic", "wildcol", "flat") and rng.random() < 0.75,
                stripes=mode not in ("snooker", "two"), outline=rng.random() < 0.3, light=unit((rng.uniform(-0.8, 0.8), rng.uniform(-0.9, 0.3), 1)),
                amb=rng.uniform(0.35, 0.8), spec=rng.uniform(0, 0.95), shin=rng.uniform(12, 90), band=rng.uniform(0.42, 0.66),
                white=np.array([rng.uniform(222, 255)] * 3) * rng.uniform(0.94, 1, 3), dots=rng.random() < 0.2,
                spot=rng.uniform(0.78, 0.94))


def draw_ball(rng, img, c, r, num, bs):
    """num: 0 cue, 1-7 solid, 8 black, 9-15 stripe."""
    ss = 3 if r < 14 else 2
    n = int(math.ceil(r + 2)) * 2 + 1
    ix, iy = int(round(c[0])) - n // 2, int(round(c[1])) - n // 2
    if ix < 0 or iy < 0 or ix + n > img.shape[1] or iy + n > img.shape[0]:
        return False
    fx, fy = c[0] - ix, c[1] - iy
    g = (np.arange(n * ss) + 0.5) / ss - 0.5
    X, Y = np.meshgrid((g - fx) / r, (g - fy) / r)
    d = np.sqrt(X * X + Y * Y)
    Z = np.sqrt(np.clip(1 - d * d, 0, 1))
    k = num - 8 if num > 8 else num
    col = bs["white"] if num == 0 else bs["cols"][k]
    base = np.empty(X.shape + (3,), np.float32)
    base[:] = col
    ax = unit((rng.uniform(-0.7, 0.7), rng.uniform(-0.7, 0.7), rng.uniform(-0.2, 1)))  # number axis
    bx = unit(np.cross(ax, unit(rng.normal(size=3))))                                # stripe axis
    if num > 8:
        q = np.abs(X * bx[0] + Y * bx[1] + Z * bx[2])
        base[q > bs["band"]] = bs["white"]
    if num and bs["numbers"]:
        q = X * ax[0] + Y * ax[1] + Z * ax[2]
        base[q > bs["spot"]] = bs["white"]
        if r > 7:
            m = np.zeros(X.shape, np.uint8)
            t = str(num)
            sc = r * ss / 46.0 * (0.8 if num > 9 else 1.0) * math.sqrt(1 - bs["spot"] ** 2) / 0.436
            (tw, th), _ = cv2.getTextSize(t, FONTS[1], sc, 1)
            cx, cy = (fx + ax[0] * r + 0.5) * ss, (fy + ax[1] * r + 0.5) * ss
            cv2.putText(m, t, (int(cx - tw / 2), int(cy + th / 2)), FONTS[1], sc, 255, max(1, int(r * ss / 18)), cv2.LINE_AA)
            a = (m.astype(np.float32) / 255 * (q > bs["spot"] - 0.04))[..., None]
            base = base * (1 - a) + 25 * a
    elif num == 0 and bs["dots"]:
        q = X * ax[0] + Y * ax[1] + Z * ax[2]
        base[q > 0.97] = (40, 40, 210)
    if bs["shade"] == "sphere":
        L = bs["light"]
        ndl = np.clip(X * L[0] + Y * L[1] + Z * L[2], 0, 1)
        base *= (bs["amb"] + (1.08 - bs["amb"]) * ndl)[..., None]
        hv = unit(L + (0, 0, 1))
        base += 255 * bs["spec"] * (np.clip(X * hv[0] + Y * hv[1] + Z * hv[2], 0, 1) ** bs["shin"])[..., None]
    elif bs["shade"] == "radial":
        L = bs["light"]
        q = np.sqrt((X - 0.4 * L[0]) ** 2 + (Y - 0.4 * L[1]) ** 2)
        base = base * np.clip(1.18 - 0.55 * q, 0.35, 1.2)[..., None] + 90 * bs["spec"] * np.clip(1 - 2.4 * q, 0, 1)[..., None]
    if bs["outline"]:
        base[d > 1 - max(0.1, 1.2 / r)] = 20
    a = (d <= 1).astype(np.float32)
    a = cv2.resize(a, (n, n), interpolation=cv2.INTER_AREA)[..., None]
    base = cv2.resize(np.clip(base, 0, 255) * (d <= 1)[..., None].astype(np.float32), (n, n), interpolation=cv2.INTER_AREA)
    patch = img[iy:iy + n, ix:ix + n].astype(np.float32)
    img[iy:iy + n, ix:ix + n] = np.clip(patch * (1 - a) + base, 0, 255).astype(np.uint8)
    return True


# ------------------------------------------------------------------ geometry
def place(rng, L, W, R, holes, n):
    out = {}
    nums = rng.permutation(np.arange(1, 16))[: n].tolist()
    if rng.random() < 0.93:
        nums.insert(0, 0)
    ok = lambda p: (R <= p[0] <= L - R and R <= p[1] <= W - R and all(math.dist(p, h) > hr + 0.25 * R for h, hr in holes)
                    and all(math.dist(p, q) >= 2.0 * R for q in out.values()))
    if n >= 10 and rng.random() < 0.4:  # rack or a big cluster
        x0, k = L * rng.uniform(0.6, 0.75), 1
        flip = rng.random() < 0.5
        spots = [(x0 + i * R * 1.735 * k, W / 2 + (j - i / 2) * 2.005 * R) for i in range(5) for j in range(i + 1)]
        jit = rng.uniform(0, 1.2) * R if rng.random() < 0.5 else 0
        for s_, num in zip(spots, [v for v in nums if v]):
            p = (s_[0] + rng.uniform(-jit, jit), s_[1] + rng.uniform(-jit, jit))
            p = (L - p[0], p[1]) if flip else p
            if ok(p):
                out[num] = p
    for num in nums:
        if num in out:
            continue
        for _ in range(60):
            m = rng.random()
            if m < 0.2 and out:
                q, a = list(out.values())[rng.integers(len(out))], rng.uniform(0, 2 * math.pi)
                g = 2.003 * R * (1 if rng.random() < 0.6 else rng.uniform(1, 1.3))
                p = (q[0] + g * math.cos(a), q[1] + g * math.sin(a))
            elif m < 0.36:
                p = [(R, rng.uniform(R, W - R)), (L - R, rng.uniform(R, W - R)), (rng.uniform(R, L - R), R),
                     (rng.uniform(R, L - R), W - R)][rng.integers(4)]
            else:
                p = (rng.uniform(R, L - R), rng.uniform(R, W - R))
            if ok(p):
                out[num] = (float(p[0]), float(p[1]))
                break
    return out


def first_contact(cue, d, objs, L, W, R):
    """(point, ball or None) where the cue ball's centre first touches a ball or cushion line."""
    best, hit = np.inf, None
    for k, o in objs.items():
        f = np.subtract(cue, o)
        b, c = f @ d, f @ f - 4 * R * R
        disc_ = b * b - c
        if disc_ >= 0 and b < 0:
            t = -b - math.sqrt(disc_)
            if 1e-6 < t < best:
                best, hit = t, k
    for ax, hi in ((0, L - R), (1, W - R)):
        if abs(d[ax]) > 1e-9:
            t = ((hi if d[ax] > 0 else R) - cue[ax]) / d[ax]
            if 0 <= t < best:
                best, hit = t, None
    return np.asarray(cue) + best * d, hit


# ------------------------------------------------------------------ the frame
def render(seed: int):
    rng = np.random.default_rng(seed)
    long_ = int(rng.uniform(560, 1400))
    asp = rng.choice([16 / 9, 16 / 10, 4 / 3, 1.0, 9 / 16, 9 / 19.5, 21 / 9], p=[.36, .16, .14, .06, .1, .12, .06])
    w, h = (long_, int(long_ / asp)) if asp >= 1 else (int(long_ * asp), long_)
    img = backdrop(rng, w, h)
    if rng.random() < 0.04:
        return img, None  # no table on screen

    L, W = 100.0, 100.0 / (rng.uniform(1.9, 2.1) if rng.random() < 0.7 else rng.uniform(1.65, 2.3))
    R = float(np.exp(rng.uniform(math.log(0.8), math.log(3.0))))
    rail_vert = rng.random() < (0.85 if h > w else 0.05)
    # layers outward from the nose: cushion band(s), rail, trim
    cloth_h = rng.choice([rng.uniform(0.28, 0.45), rng.uniform(0.5, 0.64), rng.random()], p=[0.45, 0.3, 0.25])
    cloth = hsv(cloth_h, rng.uniform(0.05, 1) if rng.random() < 0.85 else rng.uniform(0, 0.12), rng.uniform(0.16, 0.85))
    bands = []
    r_ = rng.random()
    if r_ < 0.86:
        if rng.random() < 0.35:  # thin highlight / dark line on the nose
            bands.append((rng.uniform(0.08, 0.35) * R, cloth * rng.uniform(1.2, 1.9) + 20 if rng.random() < 0.7 else cloth * 0.4))
        kind = rng.random()
        ccol = cloth * rng.uniform(0.45, 0.92) if kind < 0.5 else cloth * rng.uniform(0.96, 1.3) if kind < 0.8 else rand_col(rng, (0, 0.9), (0.05, 0.8))
        bands.append((rng.uniform(0.5, 2.6) * R, ccol))
        if rng.random() < 0.3:
            bands.append((rng.uniform(0.1, 0.3) * R, ccol * rng.uniform(0.3, 0.7)))
    cw = sum(b[0] for b in bands)
    rail = rng.uniform(1.3, 5.5) * max(R, 1.2) if rng.random() < 0.95 else 0.4
    rail_col = (np.array([[40, 60, 110], [25, 40, 80], [60, 100, 160], [30, 30, 30], [90, 90, 95], [45, 45, 85]][rng.integers(6)], float)
                if rng.random() < 0.7 else rand_col(rng, (0, 1), (0.05, 0.95)))
    T = cw + rail
    # placement
    tw, th = (W + 2 * T, L + 2 * T) if rail_vert else (L + 2 * T, W + 2 * T)
    fill = rng.uniform(0.45, 1.0) if rng.random() < 0.85 else rng.uniform(1.0, 1.06)
    s = min(w / tw, h / th) * fill
    cx = w / 2 + rng.uniform(-1, 1) * max(0, w - tw * s) / 2
    cy = h / 2 + rng.uniform(-1, 1) * max(0, h - th * s) / 2
    A = (np.array([[0, -s, cx + s * W / 2], [s, 0, cy - s * L / 2], [0, 0, 1.0]]) if rail_vert
         else np.array([[s, 0, cx - s * L / 2], [0, s, cy - s * W / 2], [0, 0, 1.0]]))
    P = np.eye(3)
    if rng.random() < 0.05:
        a = math.radians(rng.uniform(-3, 3))
        M = cv2.getRotationMatrix2D((cx, cy), math.degrees(a), 1.0)
        P = np.vstack([M, [0, 0, 1]])
    elif rng.random() < 0.2:  # camera tilt
        q = hmap(A, [(-T, -T), (L + T, -T), (L + T, W + T), (-T, W + T)])
        x0, y0, x1, y1 = q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()
        k, sq = rng.uniform(0.01, 0.13) * (x1 - x0), rng.uniform(0, 0.12) * (y1 - y0)
        src = np.float32([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
        P = cv2.getPerspectiveTransform(src, np.float32([(x0 + k, y0 + sq), (x1 - k, y0 + sq), (x1, y1), (x0, y1)])).astype(float)
    H = P @ A
    m = lambda pts: hmap(H, pts)
    m1 = lambda p: hmap(H, [p])[0]

    def rpx(p, r=R):
        e = 0.05
        J = np.array([m1((p[0] + e, p[1])) - m1((p[0] - e, p[1])), m1((p[0], p[1] + e)) - m1((p[0], p[1] - e))]) / (2 * e)
        return r * math.sqrt(abs(np.linalg.det(J)))

    rect = lambda g: m([(-g, -g), (L + g, -g), (L + g, W + g), (-g, W + g)])
    mid = rpx((L / 2, W / 2), 1.0)
    # drop shadow, rail, cushion bands
    if rng.random() < 0.5:
        sh = np.zeros((h, w), np.uint8)
        poly(sh, rect(T) + rng.uniform(0, 1.5) * R * mid, 255)
        sh = cv2.GaussianBlur(sh, (0, 0), max(1, R * mid * 0.8)).astype(np.float32) / 255 * rng.uniform(0.2, 0.6)
        img = (img * (1 - sh[..., None])).astype(np.uint8)
    poly(img, rect(T), rail_col)
    if rng.random() < 0.65:  # grain / sheen on the rail
        mask = np.zeros((h, w), np.uint8)
        poly(mask, rect(T), 255)
        poly(mask, rect(cw), 0)
        n_ = rng.normal(0, 1, (max(2, h // rng.integers(2, 40)), max(2, w // rng.integers(2, 40)))).astype(np.float32)
        n_ = cv2.resize(n_, (w, h)) * rng.uniform(3, 22) * (mask > 0)
        img = np.clip(img.astype(np.float32) + n_[..., None], 0, 255).astype(np.uint8)
    if rng.random() < 0.4:
        g = rail * rng.uniform(0.75, 0.97) + cw
        cv2.polylines(img, [np.round(rect(g) * ONE).astype(np.int32)], True, _c(rail_col * rng.uniform(0.3, 1.8)),
                      max(1, int(rng.uniform(0.05, 0.3) * R * mid)), cv2.LINE_AA, SH)
    g = cw
    for bw, col in reversed(bands):
        poly(img, rect(g), col)
        g -= bw
    # cloth, painted through a mask so its edge is exactly the nose line
    bed = np.zeros((h, w), np.uint8)
    poly(bed, rect(0), 255)
    Hi = np.linalg.inv(H).astype(np.float32)
    X, Y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    zz = Hi[2, 0] * X + Hi[2, 1] * Y + Hi[2, 2]
    tx, ty = (Hi[0, 0] * X + Hi[0, 1] * Y + Hi[0, 2]) / zz, (Hi[1, 0] * X + Hi[1, 1] * Y + Hi[1, 2]) / zz
    tex = np.ones((h, w), np.float32)
    if rng.random() < 0.7:
        lx, ly = L * rng.uniform(0.3, 0.7), W * rng.uniform(0.3, 0.7)
        tex -= rng.uniform(0.05, 0.5) * (((tx - lx) / L) ** 2 + ((ty - ly) / W) ** 2)
    tex += rng.uniform(0, 0.05) * rng.standard_normal((h, w), dtype=np.float32)
    if rng.random() < 0.3:
        tex += rng.uniform(0.01, 0.06) * cv2.resize(rng.standard_normal((h // 40 + 2, w // 40 + 2)).astype(np.float32), (w, h))
    if rng.random() < 0.6:  # cushion shadow lying on the cloth, not always on every side
        wid, st = rng.uniform(0.2, 1.7) * R, rng.uniform(0.08, 0.6)
        for dist in (tx, L - tx, ty, W - ty):
            if rng.random() < 0.8:
                tex *= 1 - st * np.clip(1 - np.maximum(dist, 0) / (wid * rng.uniform(0.6, 1.2)), 0, 1) ** rng.uniform(0.8, 2)
    felt = np.clip(cloth[None, None].astype(np.float32) * tex[..., None], 0, 255)
    felt = felt.astype(np.uint8)
    mk = cloth * rng.uniform(1.1, 1.7) + rng.uniform(0, 40) if rng.random() < 0.7 else cloth * rng.uniform(0.4, 0.9)
    if rng.random() < 0.55:
        x_ = L * rng.choice([0.2, 0.25, 0.75, 0.8])
        line(felt, m1((x_, 0)), m1((x_, W)), mk, rng.uniform(0.6, 2.5))
        if rng.random() < 0.3:
            a = np.linspace(-math.pi / 2, math.pi / 2, 30) + (math.pi if x_ < 50 else 0)
            pts = m([(x_ + 0.16 * W * 1.1 * math.cos(t), W / 2 + 0.16 * W * 1.1 * math.sin(t)) for t in a])
            cv2.polylines(felt, [np.round(pts * ONE).astype(np.int32)], False, _c(mk), max(1, int(rng.uniform(0.6, 2))), cv2.LINE_AA, SH)
    for _ in range(rng.integers(0, 4)):
        c = m1((L * rng.choice([0.25, 0.5, 0.75]), W / 2))
        if rng.random() < 0.6:
            disc(felt, c, rng.uniform(0.15, 0.5) * R * mid, mk)
        else:  # printed spot: a ring, often with a dot, easy to take for a small ball
            r_ = rng.uniform(0.3, 0.95) * R * mid
            ink = [mk, np.full(3, rng.uniform(0, 40)), np.full(3, rng.uniform(200, 255))]
            disc(felt, c, r_, ink[rng.integers(3)], -1 if rng.random() < 0.5 else max(1.0, r_ * rng.uniform(0.15, 0.4)))
            if rng.random() < 0.7:
                disc(felt, c, r_ * rng.uniform(0.2, 0.55), ink[rng.integers(3)])
    if rng.random() < 0.35:  # logo / score printed on the cloth
        lg = felt.copy()
        c = m1((L * rng.uniform(0.3, 0.7), W * rng.uniform(0.3, 0.7)))
        for _ in range(rng.integers(1, 5)):
            t = rng.random()
            rr = rng.uniform(1.5, 14) * mid
            o = c + rng.uniform(-10, 10, 2) * mid
            col = mk if rng.random() < 0.7 else rand_col(rng)
            if t < 0.4:
                disc(lg, o, rr, col, -1 if rng.random() < 0.5 else rng.uniform(1, 6))
            elif t < 0.8:
                cv2.putText(lg, _word(rng), (int(o[0]), int(o[1])), FONTS[rng.integers(4)], rng.uniform(0.5, 3.5) * mid / 6,
                            _c(col), max(1, int(rng.uniform(0.3, 1.2) * mid)), cv2.LINE_AA)
            else:
                poly(lg, o + rng.uniform(-rr, rr, (int(rng.integers(3, 6)), 2)), col)
        k = rng.uniform(0.08, 0.7)
        felt = cv2.addWeighted(lg, k, felt, 1 - k, 0)
    a = bed.astype(np.float32)[..., None] / 255
    img = (img * (1 - a) + felt * a).astype(np.uint8)
    # diamonds
    if rng.random() < 0.75 and rail > 1.0:
        dm, col, sz = cw + rail / 2, rand_col(rng, (0, 0.4), (0.6, 1)), rail * rng.uniform(0.07, 0.17)
        for x, y in [(k * L / 8, y) for k in (1, 2, 3, 5, 6, 7) for y in (-dm, W + dm)] + [(x, k * W / 4) for k in (1, 2, 3) for x in (-dm, L + dm)]:
            if rng.random() < 0.97:
                disc(img, m1((x, y)), sz * mid, col)
    # pockets
    hr = R * rng.uniform(1.25, 2.5)
    oc, os_ = R * rng.uniform(-0.1, 1.3), R * rng.uniform(0.1, 1.6)
    centres = [(-oc, -oc), (L / 2, -os_), (L + oc, -oc), (L + oc, W + oc), (L / 2, W + os_), (-oc, W + oc)]
    hs = hr * rng.uniform(0.8, 1.0)
    rim = rng.uniform(0.1, 0.9) * R if rng.random() < 0.55 else 0
    rimc = rand_col(rng, (0, 0.6), (0.05, 0.95))
    if rng.random() < 0.3:  # corner plates
        pc, e = rand_col(rng, (0, 0.5), (0.3, 0.95)), hr * rng.uniform(1.0, 1.5)
        for (x, y) in [(0, 0), (L, 0), (L, W), (0, W)]:
            sx, sy = (-1 if x == 0 else 1), (-1 if y == 0 else 1)
            poly(img, m([(x + sx * T, y + sy * T), (x - sx * e * 0.5, y + sy * T), (x - sx * e * 0.2, y + sy * cw * 0.6),
                         (x + sx * cw * 0.6, y - sy * e * 0.2), (x + sx * T, y - sy * e * 0.5)]), pc)
    hole = np.full(3, rng.uniform(0, 45)) if rng.random() < 0.9 else rand_col(rng, (0, 0.6), (0, 0.35))
    holes = []
    if cw > 0 and rng.random() < 0.6:  # cushions cut at an angle where they meet a pocket
        jc = [hole, cloth * rng.uniform(0.3, 1.0), rail_col * 0.6][rng.integers(3)]
        j, js, fl, back = hr * rng.uniform(0.9, 1.7), hr * rng.uniform(0.8, 1.2), rng.uniform(-0.2, 1.0) * cw, cw * rng.uniform(0.8, 1.02)
        for (x, y) in [(0, 0), (L, 0), (L, W), (0, W)]:
            sx, sy = (1 if x == 0 else -1), (1 if y == 0 else -1)
            poly(img, m([(x + sx * j, y), (x + sx * (j - fl), y - sy * back), (x - sx * back, y - sy * back), (x - sx * back, y + sy * (j - fl)), (x, y + sy * j)]), jc)
        for y, sy in ((0, 1), (W, -1)):
            poly(img, m([(L / 2 - js, y), (L / 2 - js + fl * 0.6, y - sy * back), (L / 2 + js - fl * 0.6, y - sy * back), (L / 2 + js, y)]), jc)
    if rng.random() < 0.15:  # holes that reach well into the cloth
        k = rng.uniform(1.1, 1.5)
        hr, hs = hr * k, hs * k
    for i, c in enumerate(centres):
        r = hs if i in (1, 4) else hr
        if rim:
            disc(img, m1(c), rpx(c, r + rim), rimc)
        disc(img, m1(c), rpx(c, r), hole)
        if rng.random() < 0.3:
            disc(img, m1(c) + rng.uniform(-0.15, 0.15, 2) * r * mid, rpx(c, r * 0.75), hole * 0.4)
        holes.append((c, r))
    # balls
    bs = ball_set(rng)
    balls = place(rng, L, W, R, holes, int(rng.integers(0, 16)))
    if not bs["stripes"]:
        balls = {k: v for k, v in balls.items() if k <= 8}
    if rng.random() < 0.75:
        sh = np.zeros((h, w), np.uint8)
        off = -bs["light"][:2] * R * mid * rng.uniform(0.1, 0.9)
        for p in balls.values():
            disc(sh, m1(p) + off, rpx(p) * rng.uniform(0.9, 1.05), 255)
        sh = cv2.GaussianBlur(sh, (0, 0), max(0.6, R * mid * rng.uniform(0.05, 0.4))).astype(np.float32) / 255 * rng.uniform(0.15, 0.7)
        img = (img * (1 - sh[..., None])).astype(np.uint8)
    lab_b = []
    order = list(balls.items())
    ring = rng.random() < 0.18  # game marks playable balls with rings
    rcol = rand_col(rng, (0, 0.9), (0.7, 1))
    for num, p in order:
        c, r = m1(p), rpx(p)
        if ring and num and rng.random() < 0.5:
            disc(img, c, r * rng.uniform(1.15, 1.5), rcol, rng.uniform(1, 3))
        if draw_ball(rng, img, c, r, num, bs):
            lab_b.append(dict(c=c.tolist(), r=r, kind="cue" if num == 0 else "eight" if num == 8 else "stripe" if num > 8 else "solid"))
    # cue, guide
    angle = ghost = None
    cue = balls.get(0)
    objs = {k: v for k, v in balls.items() if k}
    if cue is not None:
        if objs and rng.random() < 0.6:
            o = np.array(objs[list(objs)[rng.integers(len(objs))]])
            v = o - cue
            aim = math.atan2(v[1], v[0]) + math.asin(np.clip(rng.uniform(-1.9, 1.9) * R / np.linalg.norm(v), -1, 1))
        else:
            aim = rng.uniform(-math.pi, math.pi)
        d = np.array([math.cos(aim), math.sin(aim)])
        stick, guide = rng.random() < 0.8, rng.random() < 0.6
        ph = first_contact(cue, d, objs, L, W, R)
        lw = max(1, rng.uniform(0.8, 3.2) * max(w, h) / 1200)
        gcol = np.full(3, rng.uniform(215, 255)) if rng.random() < 0.75 else rand_col(rng, (0.2, 1), (0.7, 1))

        def seg(a_, b_, col=gcol, th=lw):
            if dash:
                n_ = max(2, int(np.linalg.norm(np.subtract(b_, a_)) / (dash * R)))
                for i_ in range(0, n_, 2):
                    p0, p1 = (np.asarray(a_) + (np.asarray(b_) - a_) * t for t in (i_ / n_, min(1, (i_ + (0.05 if dots else 1)) / n_)))
                    if dots:
                        disc(over, m1(p0), max(1, th * 1.2), col)
                    else:
                        line(over, m1(p0), m1(p1), col, th)
            else:
                line(over, m1(a_), m1(b_), col, th)

        def paint_guide():
            nonlocal ghost
            pt, hit = ph
            full = rng.random() < 0.75
            end = pt if full else np.asarray(cue) + d * min(np.linalg.norm(pt - cue), rng.uniform(4, 14) * R)
            a0 = np.asarray(cue) + d * R * (rng.uniform(1, 1.3) if rng.random() < 0.8 else 0)
            seg(a0, end - d * R * (1 if rng.random() < 0.7 else 0))
            if full and rng.random() < 0.8:
                g_ = m1(pt)
                r = rpx(pt)
                t = rng.random()
                if t < 0.7:
                    disc(over, g_, r, gcol, lw)
                else:
                    disc(over, g_, r, gcol)
                if rng.random() < 0.1:
                    for sx in (1, -1):
                        line(over, g_ - np.array([sx, 1]) * r * 0.65, g_ + np.array([sx, 1]) * r * 0.65, gcol, lw)
                ghost = g_.tolist()
            if full and hit is not None and rng.random() < 0.8:
                o = np.array(objs[hit])
                n_ = unit(o - pt)
                seg(o + n_ * R * (1 if rng.random() < 0.7 else 0), o + n_ * R * rng.uniform(2.5, 14))
                t = d - (d @ n_) * n_
                if np.linalg.norm(t) > 0.05 and rng.random() < 0.6:
                    seg(pt + unit(t) * R, pt + unit(t) * R * rng.uniform(2, 8))
            elif full and hit is None and rng.random() < 0.4:
                ax = 0 if min(pt[0] - R, L - R - pt[0]) < min(pt[1] - R, W - R - pt[1]) else 1
                d2 = d.copy()
                d2[ax] *= -1
                seg(pt, pt + d2 * R * rng.uniform(3, 20))

        def paint_stick():
            gap, ln = rng.uniform(0.0, 4.5) * R, rng.uniform(16, 90) * R if R < 1.6 else rng.uniform(14, 50) * R
            t0 = np.asarray(cue) - d * (R + gap)
            w0, w1 = R * rng.uniform(0.12, 0.42), R * rng.uniform(0.3, 0.85)
            if w1 < w0:
                w1 = w0
            nr = np.array([-d[1], d[0]])
            q = lambda a_, b_: m([t0 - d * a_ + nr * (w0 + (w1 - w0) * a_ / ln), t0 - d * b_ + nr * (w0 + (w1 - w0) * b_ / ln),
                                  t0 - d * b_ - nr * (w0 + (w1 - w0) * b_ / ln), t0 - d * a_ - nr * (w0 + (w1 - w0) * a_ / ln)])
            wood = lambda: np.array([[150, 195, 230], [103, 134, 208], [70, 110, 160], [30, 30, 30], [230, 235, 240]][rng.integers(5)], float)
            shaft = wood() if rng.random() < 0.75 else rand_col(rng, (0.3, 1), (0.2, 1))
            butt = wood() * rng.uniform(0.2, 0.9) if rng.random() < 0.6 else rand_col(rng, (0.2, 1), (0.05, 0.9))
            if rng.random() < 0.4:
                o_ = -bs["light"][:2] * R * mid * rng.uniform(0.3, 2)
                s_ = np.zeros((h, w), np.uint8)
                poly(s_, q(0, ln) + o_, 255)
                s_ = cv2.GaussianBlur(s_, (0, 0), max(0.8, 0.25 * R * mid)).astype(np.float32) / 255 * rng.uniform(0.15, 0.5)
                over[:] = (over * (1 - s_[..., None])).astype(np.uint8)
            e1, e2, j = 0.02 * ln, 0.05 * ln, ln * rng.uniform(0.35, 0.75)
            poly(over, q(0, ln), butt)
            poly(over, q(0, j), shaft)
            if rng.random() < 0.8:
                poly(over, q(0, e2), (235, 240, 245) if rng.random() < 0.7 else rand_col(rng))
                poly(over, q(0, e1), rand_col(rng, (0, 1), (0.1, 0.9)))
            for _ in range(rng.integers(0, 4)):
                b_ = rng.uniform(j, ln * 0.95)
                poly(over, q(b_, b_ + rng.uniform(0.005, 0.08) * ln), rand_col(rng))
            if rng.random() < 0.35:
                hl = np.asarray([t0 + nr * w0 * 0.4, t0 - d * ln + nr * w1 * 0.4])
                line(over, m1(hl[0]), m1(hl[1]), shaft * 1.3 + 25, max(1, 0.25 * w0 * mid))

        dash, dots = (rng.uniform(0.4, 1.5), rng.random() < 0.4) if rng.random() < 0.25 else (0, False)
        over = img.copy()
        if guide and stick and rng.random() < 0.5:
            paint_stick(); paint_guide()
        else:
            if guide:
                paint_guide()
            if stick:
                paint_stick()
        al = rng.uniform(0.55, 1) if guide and not stick else (1.0 if rng.random() < 0.8 else rng.uniform(0.6, 1))
        img = cv2.addWeighted(over, al, img, 1 - al, 0)
        if guide or stick:
            u = m1(np.asarray(cue) + 0.05 * d) - m1(cue)
            angle = math.atan2(u[1], u[0])
        if rng.random() < 0.08:  # ball-in-hand marks round the cue ball
            c, r = m1(cue), rpx(cue)
            for a_ in np.arange(4) * math.pi / 2 + rng.uniform(0, 1.6):
                v = np.array([math.cos(a_), math.sin(a_)])
                poly(img, [c + v * r * 2.6, c + v * r * 1.7 + v[::-1] * (-1, 1) * r * 0.5, c + v * r * 1.7 - v[::-1] * (-1, 1) * r * 0.5], gcol)
    # window furniture: some of it over the table
    for _ in range(rng.integers(0, 7)):
        hh = int(rng.uniform(0.03, 0.1) * h)
        ww = int(rng.uniform(0.05, 0.3) * w)
        x, y = int(rng.uniform(0, w - ww)), int(rng.choice([rng.uniform(0, 0.08), rng.uniform(0.9, 0.98)]) * h)
        cv2.rectangle(img, (x, y), (x + ww, y + hh), _c(rand_col(rng, (0, 0.9), (0.05, 1))), -1)
        cv2.putText(img, _word(rng), (x + 4, y + int(hh * 0.7)), FONTS[rng.integers(4)], hh / 34, _c(rand_col(rng, (0, 0.4), (0, 1))), 1, cv2.LINE_AA)
    if rng.random() < 0.3:  # captured-ball tray, off the cloth
        horiz = rng.random() < 0.5
        r = rng.uniform(6, 16)
        x, y = rng.uniform(0.05, 0.5) * w, rng.uniform(0.02, 0.05) * h
        for i in range(rng.integers(2, 9)):
            p = np.array([x + i * r * 2.3, y + r]) if horiz else np.array([w - r - 4, h * 0.2 + i * r * 2.3])
            t = Hi @ np.array([p[0], p[1], 1])
            t = t[:2] / t[2]
            if not (-T < t[0] < L + T and -T < t[1] < W + T):
                draw_ball(rng, img, p, r, int(rng.integers(0, 16)), bs)
    if rng.random() < 0.3:  # mouse pointer
        c = np.array([rng.uniform(0, w), rng.uniform(0, h)])
        k = rng.uniform(8, 20)
        q = c + np.array([(0, 0), (0, 1), (0.24, 0.78), (0.42, 1.15), (0.56, 1.08), (0.4, 0.72), (0.7, 0.7)]) * k
        poly(img, c + (q - c) * 1.12, (0, 0, 0))
        poly(img, q, (255, 255, 255))
    # capture artefacts
    if rng.random() < 0.3:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.3, 1.3))
    if rng.random() < 0.2:
        img = np.clip(img + rng.standard_normal(img.shape, dtype=np.float32) * rng.uniform(1, 7), 0, 255).astype(np.uint8)
    if rng.random() < 0.3:
        img = np.clip(img.astype(np.float32) * rng.uniform(0.6, 1.25) + rng.uniform(-15, 15), 0, 255).astype(np.uint8)
    lab = dict(w=w, h=h, corners=m([(0, 0), (L, 0), (L, W), (0, W)]).tolist(), balls=lab_b,
               pockets=[m1(c).tolist() for c in centres], angle=angle, ghost=ghost)
    return img, lab


if __name__ == "__main__":
    import sys
    import time

    t = time.time()
    tiles = []
    for sd in range(int(sys.argv[2]) if len(sys.argv) > 2 else 0, (int(sys.argv[2]) if len(sys.argv) > 2 else 0) + 24):
        im, lb = render(sd)
        if lb:
            for q_ in lb["corners"]:
                cv2.circle(im, tuple(int(v) for v in q_), 3, (255, 0, 255), -1)
            for b_ in lb["balls"]:
                cv2.circle(im, tuple(int(round(v)) for v in b_["c"]), 1, (0, 0, 255) if b_["kind"] != "cue" else (255, 0, 0), -1)
        f = min(320 / im.shape[1], 240 / im.shape[0])
        im = cv2.resize(im, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        tiles.append(cv2.copyMakeBorder(im, 0, 240 - im.shape[0], 0, 320 - im.shape[1], cv2.BORDER_CONSTANT))
    cv2.imwrite(sys.argv[1], np.vstack([np.hstack(tiles[i:i + 6]) for i in range(0, 24, 6)]))
    print(f"{(time.time() - t) / 24 * 1000:.0f} ms/frame")
