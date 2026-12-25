"""Synthetic pool-table screenshots with exact ground truth (independent of the detector).

    render_frame(seed, **overrides) -> (bgr uint8 HxWx3, labels dict)
    python -m bench.synth.render --out DIR --count N --seed S [--no-perspective] [--preview]

Overrides force single choices: size=(w, h), dpi, rotated, perspective, rack, n_balls, cue_ball,
stick, guideline, degrade, felt (a FELTS key), frame ("wood" | "metal").
Pixel convention: OpenCV, pixel centres at integer coordinates. See README.md.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace

import cv2
import numpy as np

from .truth import pockets as make_pockets, shot

SIZES = [(1280, 720), (1600, 900), (1920, 1080), (2560, 1440), (1080, 1920)]
DPIS = [1.0, 1.25, 1.5, 1.75, 2.0]
FELTS = {"green": (34, 139, 60), "blue": (30, 90, 170), "teal": (20, 128, 128), "red": (150, 32, 36),
         "purple": (88, 44, 128), "grey": (108, 113, 118), "dark_green": (22, 84, 46)}  # RGB
BALL_RGB = {1: (250, 200, 20), 2: (25, 65, 200), 3: (220, 35, 35), 4: (110, 40, 150),
            5: (250, 120, 25), 6: (25, 140, 60), 7: (135, 30, 30), 8: (18, 18, 18)}
WOODS = [(70, 40, 22), (110, 50, 28), (150, 100, 55), (95, 60, 35), (175, 125, 75)]  # RGB
NAMES = ["Player", "You", "Guest_4821", "Ace", "PoolKing", "Nova", "Mike_77", "Lena", "Cueball99", "Shark"]
WORDS = ["8 BALL", "YOUR TURN", "Bet 500", "1,250", "Lv 42", "WIN 2x", "0:24", "Shop", "Chat", "Menu",
         "Practice", "Ranked", "Rules", "Pot all solids", "+150"]
AA, SH, FONT = cv2.LINE_AA, 4, cv2.FONT_HERSHEY_SIMPLEX
FRONT = np.column_stack([(0, 0, 1.0), (1.0, 0, 0), (0, 1.0, 0)])  # number facing the viewer


# ---------------------------------------------------------------- small helpers
def fp(p):
    return np.round(np.asarray(p, np.float64) * (1 << SH)).astype(np.int32)


def ipt(p):
    q = fp(p).ravel()
    return int(q[0]), int(q[1])


def circle(img, c, r, col, th=-1):
    cv2.circle(img, ipt(c), max(int(round(r * (1 << SH))), 0), col, int(round(th)), AA, SH)


def poly(img, pts, col):
    cv2.fillPoly(img, [fp(pts).reshape(-1, 2)], col, AA, SH)


def line(img, a, b, col, th):
    cv2.line(img, ipt(a), ipt(b), col, max(1, int(round(th))), AA, SH)


def text(img, s, org, scale, col, th):
    cv2.putText(img, s, (int(org[0]), int(org[1])), FONT, scale, col, max(1, int(round(th))), AA)


def rrect(img, x0, y0, x1, y1, r, col):
    x0, y0, x1, y1 = map(int, (x0, y0, x1, y1))
    r = int(max(0, min(r, (x1 - x0) / 2, (y1 - y0) / 2)))
    cv2.rectangle(img, (x0 + r, y0), (x1 - r, y1), col, -1)
    cv2.rectangle(img, (x0, y0 + r), (x1, y1 - r), col, -1)
    for c in ((x0 + r, y0 + r), (x1 - r, y0 + r), (x1 - r, y1 - r), (x0 + r, y1 - r)):
        cv2.circle(img, c, r, col, -1, AA)


def hmap(H, pts):
    p = np.asarray(pts, np.float64).reshape(-1, 2)
    q = np.c_[p, np.ones(len(p))] @ np.asarray(H, np.float64).T
    return q[:, :2] / q[:, 2:]


def unit(v):
    v = np.asarray(v, np.float64)
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def tup(c):
    return tuple(float(x) for x in np.clip(c, 0, 255))


def rnd(o):
    if isinstance(o, float):
        return round(o, 6)
    if isinstance(o, np.ndarray):
        return rnd(o.tolist())
    if isinstance(o, np.generic):
        return rnd(o.item())
    if isinstance(o, (list, tuple)):
        return [rnd(x) for x in o]
    if isinstance(o, dict):
        return {k: rnd(v) for k, v in o.items()}
    return o


# ---------------------------------------------------------------- balls
def ball_style(rng):
    white = np.clip(rng.uniform(236, 252) * rng.uniform(0.98, 1.02, 3), 0, 255)
    return dict(light=unit((rng.uniform(-0.6, 0.6), rng.uniform(-0.7, 0.1), 1.0)),
                amb=rng.uniform(0.3, 0.45), dif=rng.uniform(0.55, 0.75), ks=rng.uniform(0.35, 0.8),
                shin=rng.uniform(25, 90), band=rng.uniform(0.5, 0.65), dots=rng.random() < 0.2,
                white=white, cue=white * rng.uniform(0.95, 1.0, 3), ink=np.array([28.0, 28, 28]),
                cols={n: np.clip(np.array(c[::-1], float) * rng.uniform(0.9, 1.08, 3), 0, 255)
                      for n, c in BALL_RGB.items()})


def ball_rot(rng, face=0.75):
    """Random orientation; columns = number-disc axis, -, stripe axis (camera frame, z to viewer)."""
    a = unit(rng.normal(size=3))
    if rng.random() < face:
        a = unit((rng.uniform(-0.6, 0.6), rng.uniform(-0.6, 0.6), rng.uniform(0.3, 1.0)))
    b = rng.normal(size=3)
    b = unit(b - a * (a @ b))
    return np.column_stack([a, np.cross(b, a), b])


def glyph(s, c, h, ang, shape):
    m = np.zeros(shape, np.uint8)
    th = max(1, int(round(h / 6)))
    (tw, tht), _ = cv2.getTextSize(s, FONT, 1.0, th)
    sc = h / max(tht, 1)
    text(m, s, (c[0] - tw * sc / 2, c[1] + h / 2), sc, 255, th)
    if ang:
        m = cv2.warpAffine(m, cv2.getRotationMatrix2D((float(c[0]), float(c[1])), ang, 1.0), shape[::-1])
    return m.astype(np.float32) / 255


def draw_ball(img, c, r, num, sty, rot, ang=0.0):
    """Shaded sphere with stripe band, number disc, specular highlight; anti-aliased edge."""
    cx, cy = float(c[0]), float(c[1])
    x0, y0 = max(int(cx - r) - 1, 0), max(int(cy - r) - 1, 0)
    x1, y1 = min(int(cx + r) + 3, img.shape[1]), min(int(cy + r) + 3, img.shape[0])
    if x1 <= x0 or y1 <= y0:
        return
    X, Y = np.meshgrid(np.arange(x0, x1) - cx, np.arange(y0, y1) - cy)
    d = np.hypot(X, Y)
    a = np.clip(r - d + 0.5, 0, 1)[..., None]
    k = np.maximum(d / r, 1.0) * r
    u, v = X / k, Y / k
    n = np.dstack([u, v, np.sqrt(np.clip(1 - u * u - v * v, 0, 1))])
    p = n @ rot
    base = np.empty(n.shape)
    base[:] = sty["cols"][num - 8 if num > 8 else num] if num else sty["cue"]
    if num > 8:
        col = base[0, 0].copy()
        base[:] = sty["white"]
        base[np.abs(p[..., 2]) < sty["band"]] = col
    if num:
        disc = np.abs(p[..., 0]) > 0.905
        base[disc] = sty["white"]
        ax = rot[:, 0] * (1 if rot[2, 0] >= 0 else -1)
        if ax[2] > 0.3 and r >= 4:
            m = glyph(str(num), (cx + r * ax[0] - x0, cy + r * ax[1] - y0), 0.5 * r * math.sqrt(ax[2]),
                      ang, base.shape[:2])
            m = (m * disc)[..., None]
            base = base * (1 - m) + sty["ink"] * m
    elif sty["dots"]:
        base[np.abs(p).max(-1) > 0.985] = (40, 40, 200)
    Ld = sty["light"]
    shade = (sty["amb"] + sty["dif"] * np.clip(n @ Ld, 0, 1)) * (0.8 + 0.2 * n[..., 2])
    spec = sty["ks"] * np.clip(n @ unit(Ld + (0, 0, 1)), 0, 1) ** sty["shin"]
    out = base * shade[..., None] + 255 * spec[..., None]
    patch = img[y0:y1, x0:x1].astype(np.float32)
    img[y0:y1, x0:x1] = np.clip(patch * (1 - a) + out * a, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- scene sampling
def layout(rng, Wi, Hi, u, portrait):
    """HUD regions (image px) and the free rectangle left for the table."""
    k = 1.5 if portrait else 1.0
    top = rng.uniform(40, 68) * u * k if rng.random() < 0.9 else 0.0
    bot = rng.uniform(44, 72) * u * k if rng.random() < (0.85 if portrait else 0.5) else 0.0
    pbar, tray, pleft = rng.random() < 0.7, rng.random() < 0.35, rng.random() < 0.5
    tray_r, mg, pw = rng.uniform(9, 15) * u, rng.uniform(8, 30) * u, rng.uniform(46, 70) * u
    x0, y0, x1, y1 = 0.0, top, float(Wi), Hi - bot
    lay = dict(top=top, bot=bot, tray_r=tray_r)
    if portrait:
        if pbar:
            lay["pbar"] = (mg, y1 - 44 * u, Wi - mg, y1 - 12 * u)
            y1 -= 50 * u
        if tray:
            hh = 2 * tray_r + 16 * u
            lay["tray"] = (mg, y0 + 6 * u, Wi - mg, y0 + 6 * u + hh)
            y0 += hh + 8 * u
    else:
        tw = 2 * tray_r + 20 * u
        if pbar:
            lay["pbar"] = (0.0, y0, pw, y1) if pleft else (Wi - pw, y0, float(Wi), y1)
            x0, x1 = (pw, x1) if pleft else (x0, Wi - pw)
        if tray:
            lay["tray"] = (x1 - tw, y0, x1, y1) if pleft else (x0, y0, x0 + tw, y1)
            x0, x1 = (x0, x1 - tw) if pleft else (x0 + tw, x1)
    lay["avail"] = (x0 + mg, y0 + mg, x1 - mg, y1 - mg)
    return lay


def spot(rng, L, W, R, pk, out):
    mode = rng.choice(4, p=[0.55, 0.2, 0.13, 0.12]) if out else 0
    if mode == 1:  # touching an existing ball
        q, a = list(out.values())[rng.integers(len(out))], rng.uniform(0, 2 * math.pi)
        return q[0] + 2.002 * R * math.cos(a), q[1] + 2.002 * R * math.sin(a)
    if mode == 2:  # frozen on a cushion
        x, y, e = rng.uniform(R, L - R), rng.uniform(R, W - R), 1.001 * R
        return [(e, y), (L - e, y), (x, e), (x, W - e)][rng.integers(4)]
    if mode == 3:  # just outside a pocket's capture circle
        c = pk[rng.integers(6)]
        cx, cy = c["center"]
        v = unit((np.sign(round(L / 2 - cx, 6)), np.sign(round(W / 2 - cy, 6))))
        a, dd = math.atan2(v[1], v[0]) + rng.uniform(-1, 1), c["capture_radius"] + rng.uniform(0.05, 1.5) * R
        return cx + dd * math.cos(a), cy + dd * math.sin(a)
    return rng.uniform(R, L - R), rng.uniform(R, W - R)


def place_balls(rng, L, W, R, pk, n, has_cue, rack):
    """{number: (x, y)} table space; non-overlapping, inside [R,L-R]x[R,W-R], outside capture circles."""
    out = {}

    def ok(p):
        return (R <= p[0] <= L - R and R <= p[1] <= W - R
                and all(math.dist(p, c["center"]) >= c["capture_radius"] + 0.05 * R for c in pk)
                and all(math.dist(p, q) >= 2.001 * R for q in out.values()))

    if rack:
        flip, gap = rng.random() < 0.5, 2.002 * R
        nums = [k for k in range(1, 16) if k != 8]
        rng.shuffle(nums)
        for r in range(5):
            for j in range(r + 1):
                x = 0.75 * L + r * gap * math.sqrt(3) / 2
                out[8 if (r, j) == (2, 1) else nums.pop()] = (L - x if flip else x, W / 2 + (j - r / 2) * gap)
        for _ in range(300 * has_cue):
            x = rng.uniform(0.08, 0.3) * L
            p = (L - x if flip else x, rng.uniform(R, W - R))
            if ok(p):
                out[0] = p
                break
        return out
    nums = list(range(1, 16))
    rng.shuffle(nums)
    todo = nums[: max(n - has_cue, 0)]
    if has_cue:
        todo.insert(int(rng.integers(len(todo) + 1)), 0)
    for num in todo:
        for _ in range(300):
            p = spot(rng, L, W, R, pk, out)
            if ok(p):
                out[num] = (float(p[0]), float(p[1]))
                break
    return out


def aim_angle(rng, cue, objs, pk, R):
    mode = rng.random()
    if objs and mode < 0.6:  # at a ball, random cut (15% dead straight)
        q = np.array(objs[list(objs)[rng.integers(len(objs))]])
        v = q - cue
        b = 0.0 if rng.random() < 0.15 else rng.uniform(-0.92, 0.92) * 2 * R
        return math.atan2(v[1], v[0]) + math.asin(max(-1.0, min(1.0, b / np.hypot(*v))))
    if mode < 0.75:  # at a pocket
        c = pk[rng.integers(6)]["center"]
        return math.atan2(c[1] - cue[1], c[0] - cue[0])
    return rng.uniform(-math.pi, math.pi)


def make_cue(rng, A, cue_xy, aim, R, gap, s, u, light):
    d = np.array([math.cos(aim), math.sin(aim)])
    tip_t = np.asarray(cue_xy) - d * (R + gap)
    tip = hmap(A, [tip_t])[0]
    e = unit(hmap(A, [tip_t - d])[0] - tip)  # canvas direction tip -> butt
    nrm = np.array([-e[1], e[0]])
    Ls = 100 * s * rng.uniform(0.5, 0.8)
    hw0 = max(1.2 * u, R * s * rng.uniform(0.2, 0.3))
    hw1 = hw0 * rng.uniform(2.0, 2.8)
    hw = lambda t: hw0 + (hw1 - hw0) * t / Ls
    pick = lambda cs: cs[rng.integers(len(cs))]
    paint = tup(cv2.cvtColor(np.uint8([[[rng.integers(180), 200, 200]]]), cv2.COLOR_HSV2BGR)[0, 0])
    shaft = pick([(150, 195, 230), (110, 165, 210), (28, 28, 28), paint])
    butt = pick([(30, 50, 95), (22, 22, 22), (40, 40, 120), paint])
    wrap = pick([(25, 25, 25), (60, 60, 60), (30, 30, 150), (120, 80, 30)])
    tipc = pick([(170, 120, 40), (60, 100, 150), (225, 225, 225)])
    t1 = max(0.008 * Ls, 0.9 * hw0)
    t2 = t1 + max(0.02 * Ls, 2.2 * hw0)
    j = rng.uniform(0.5, 0.62) * Ls
    w0 = rng.uniform(0.7, 0.78) * Ls
    w1 = w0 + rng.uniform(0.12, 0.16) * Ls
    segs = [(0, t1, tipc), (t1, t2, (225, 238, 245)), (t2, j, shaft), (j, j + 0.01 * Ls, (205, 205, 205)),
            (j + 0.01 * Ls, w0, butt), (w0, w1, wrap), (w1, 0.985 * Ls, butt), (0.985 * Ls, Ls, (20, 20, 20))]
    quad = lambda a, b, f0, f1: [tip + e * a + nrm * hw(a) * f1, tip + e * b + nrm * hw(b) * f1,
                                 tip + e * b + nrm * hw(b) * f0, tip + e * a + nrm * hw(a) * f0]
    off = -np.asarray(light[:2]) / light[2] * R * s
    shadow = [tip + 0.6 * off + nrm * hw0, tip + e * Ls + 3 * off + nrm * hw1,
              tip + e * Ls + 3 * off - nrm * hw1, tip + 0.6 * off - nrm * hw0]
    return dict(tip_table=tip_t, nrm=nrm, segs=segs, quad=quad, outline=quad(0, Ls, -1, 1), shadow=shadow)


# ---------------------------------------------------------------- drawing
def background(rng, Wi, Hi):
    base = rng.uniform(8, 70, 3)
    small = np.clip(base + rng.normal(0, 16, (3, 3, 3)), 0, 255).astype(np.uint8)
    bg = cv2.resize(small, (Wi, Hi), interpolation=cv2.INTER_CUBIC)
    for _ in range(int(rng.integers(0, 6))):
        col = tup(base + rng.normal(0, 12, 3))
        c, r = (int(rng.uniform(0, Wi)), int(rng.uniform(0, Hi))), int(rng.uniform(0.05, 0.4) * max(Wi, Hi))
        if rng.random() < 0.5:
            cv2.circle(bg, c, r, col, -1, AA)
        else:
            cv2.rectangle(bg, c, (c[0] + r, c[1] + r // 2), col, -1)
    return bg


def cushion_quads(g):
    """Cushion polygons (table units): nose from jaw tip to jaw tip, back edge at depth cw."""
    L, W, cw, mc, ms = g.L, g.W, g.cw, g.tip_c, g.tip_s
    kc, ks = cw * math.tan(g.phi_c), cw * math.tan(g.phi_s)
    q = []
    for y, yb in ((0.0, -cw), (W, W + cw)):
        q.append([(mc, y), (L / 2 - ms, y), (L / 2 - ms + ks, yb), (mc - kc, yb)])
        q.append([(L / 2 + ms, y), (L - mc, y), (L - mc + kc, yb), (L / 2 + ms - ks, yb)])
    for x, xb in ((0.0, -cw), (L, L + cw)):
        q.append([(x, mc), (x, W - mc), (xb, W - mc + kc), (xb, mc - kc)])
    return q


def draw_table(rng, g, layer, alpha, sty, cue):
    """Frame, felt, cushions, pockets, diamonds, shadows. Returns the frame bbox (canvas px)."""
    L, W, R, T, cw, s = g.L, g.W, g.R, g.T, g.cw, g.s
    Hi, Wi = alpha.shape
    cs = hmap(g.A, [(-T, -T), (L + T, W + T)])
    bx0, by0 = (np.floor(cs.min(0)).astype(int) - 1).clip(0)
    bx1, by1 = np.minimum(np.ceil(cs.max(0)).astype(int) + 2, (Wi, Hi))
    h, w = by1 - by0, bx1 - bx0
    Al = np.array([[1, 0, -bx0], [0, 1, -by0], [0, 0, 1.0]]) @ g.A
    tc = lambda pts: hmap(Al, pts)
    Ai = np.linalg.inv(Al).astype(np.float32)
    X, Y = np.arange(w, dtype=np.float32)[None, :], np.arange(h, dtype=np.float32)[:, None]
    tx = Ai[0, 0] * X + Ai[0, 1] * Y + Ai[0, 2]  # table coords per pixel (A is axis aligned)
    ty = Ai[1, 0] * X + Ai[1, 1] * Y + Ai[1, 2]
    ex, ey = np.maximum(np.maximum(-tx, tx - L), 0), np.maximum(np.maximum(-ty, ty - W), 0)
    depth = np.maximum(ex, ey) / T  # 0 on the bed, 1 at the outer frame edge

    if g.wood:  # grain runs along each rail
        def streaks(horiz):
            sz = (h // 3 + 2, max(w // 90, 2)) if horiz else (max(h // 90, 2), w // 3 + 2)
            return cv2.resize(rng.standard_normal(sz, dtype=np.float32), (w, h))
        grain = np.where(ey >= ex, streaks(not g.rot), streaks(g.rot))
        fr = np.float32(g.frame_col) * (1 + 0.16 * grain)[..., None]
    else:  # dark metal with a bevel ridge
        fr = np.float32(g.frame_col) * (0.7 + 0.55 * np.sin(np.pi * np.clip(depth, 0, 1)))[..., None]
    fr *= (0.55 + 0.45 * np.clip((1 - depth) / 0.06, 0, 1))[..., None]
    reg = np.clip(fr, 0, 255).astype(np.uint8)
    if g.rim:
        for p in g.pk:
            circle(reg, tc([p["center"]]), (p["hole_radius"] + g.rim) * s, g.rim_col)

    # felt: vignette + fine noise + mottling, darker band along the cushion noses
    lx, ly = (tx - g.lamp[0]) / (L / 2), (ty - g.lamp[1]) / (W / 2)
    tex = (1 - g.vig * 0.5 * (lx * lx + ly * ly)) * (1 + g.fnoise * rng.standard_normal((h, w), dtype=np.float32))
    tex *= 1 + g.mottle * cv2.resize(rng.standard_normal((h // 80 + 2, w // 80 + 2), dtype=np.float32), (w, h),
                                      interpolation=cv2.INTER_CUBIC)
    play = (ex == 0) & (ey == 0)
    edge = np.minimum(np.minimum(tx, L - tx), np.minimum(ty, W - ty))
    kf = tex * (1 - g.eshadow * np.exp(-np.maximum(edge, 0) / (0.4 * R)))
    reg[play] = np.clip(np.float32(g.felt_col) * kf[play][:, None], 0, 255)

    quads = cushion_quads(g)
    cm = np.zeros((h, w), np.uint8)
    for q in quads:
        poly(cm, tc(q), 255)
    idx = cm > 0
    m = cm[idx].astype(np.float32)[:, None] / 255
    kc = (tex * g.ck * (1.0 - 0.22 * np.clip(depth * T / cw, 0, 1)))[idx][:, None]
    reg[idx] = np.clip(reg[idx] * (1 - m) + np.float32(g.cush_col) * kc * m, 0, 255)
    hl = tup(np.float32(g.cush_col) * g.ck * 1.45 + 35)
    th = max(1.0, g.u * rng.uniform(0.8, 1.6))
    for q in quads:  # highlight on the nose, dark seam at the back
        a, b = np.array(q[0]), np.array(q[1])
        e = unit(b - a)
        nn = np.array([-e[1], e[0]])
        nn = nn if nn @ (np.mean(q[2:], 0) - a) > 0 else -nn
        line(reg, tc([a + nn * th / 2 / s]), tc([b + nn * th / 2 / s]), hl, th)
        line(reg, tc([q[3]]), tc([q[2]]), tup(np.float32(g.frame_col) * 0.4), 1)

    for p in g.pk:
        c, rh = tc([p["center"]])[0], p["hole_radius"] * s
        circle(reg, c, rh, g.hole_col)
        circle(reg, c - sty["light"][:2] * rh * 0.12, rh * 0.8, tup(np.float32(g.hole_col) * 0.45))
    if g.diamonds:
        dm, sz = (cw + T) / 2, (T - cw) * rng.uniform(0.14, 0.24)
        spots = [(k * L / 8, y) for k in (1, 2, 3, 5, 6, 7) for y in (-dm, W + dm)]
        spots += [(x, k * W / 4) for k in (1, 2, 3) for x in (-dm, L + dm)]
        for x, y in spots:
            al = np.array((1.0, 0) if (y < 0 or y > W) else (0, 1.0))
            c, pp = np.array((x, y)), al[::-1]
            if g.diamond_round:
                circle(reg, tc([c]), 0.6 * sz * s, g.diamond_col)
            else:
                poly(reg, tc([c + al * sz, c + pp * 0.55 * sz, c - al * sz, c - pp * 0.55 * sz]), g.diamond_col)

    sm = np.zeros((h, w), np.uint8)  # soft drop shadows of balls and stick
    rp, off = R * s, -sty["light"][:2] / sty["light"][2]
    for xy in g.balls.values():
        circle(sm, tc([xy])[0] + off * 0.45 * rp, 0.95 * rp, 255)
    if cue:
        poly(sm, np.array(cue["shadow"]) - (bx0, by0), 130)
    sm = cv2.GaussianBlur(sm, (0, 0), max(0.8, 0.3 * rp))
    f = (255 - (sm.astype(np.uint16) * int(g.shadow_k * 255) >> 8)).astype(np.uint8)
    reg = cv2.multiply(reg, cv2.merge([f, f, f]), scale=1 / 255)

    layer[by0:by1, bx0:bx1] = reg
    (fx0, fy0), (fx1, fy1) = cs.min(0), cs.max(0)
    rrect(alpha, fx0, fy0, fx1, fy1, g.corner_r, 255)
    return int(bx0), int(by0), int(bx1), int(by1)


def draw_guide(rng, layer, box, A, tr, objs, R, s, u):
    """Game-style aim line to the first contact, ghost circle, short object/deflection lines."""
    x0, y0, x1, y1 = box
    sub = layer[y0:y1, x0:x1]
    over = sub.copy()
    Al = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1.0]]) @ A
    m = lambda p: hmap(Al, [p])[0]
    col = [(255, 255, 255), (235, 250, 255), (210, 255, 255), (255, 240, 220)][rng.integers(4)]
    th = max(1.0, rng.uniform(1.0, 2.2) * u)
    path = tr["cue_path"]
    p0, p1 = np.array(path[0]), np.array(path[1])
    ln = np.linalg.norm(p1 - p0)
    ball = tr["first_hit"] is not None and len(path) == 2
    pocket = tr["cue_pocket"] is not None and len(path) == 2
    if ln > 1e-9:
        d = (p1 - p0) / ln
        end = p1 - d * R if (not pocket and rng.random() < 0.6) else p1
        if (end - p0) @ d > 1.1 * R:
            line(over, m(p0 + d * 1.05 * R), m(end), col, th)
    if not pocket:
        circle(over, m(p1), R * s, col, th)
    if ball:
        o = np.array(objs[tr["first_hit"]])
        n = unit(o - p1)
        line(over, m(o + n * R), m(o + n * R * rng.uniform(3, 7)), col, th)
        if tr["cue_after_dir"] is not None and rng.random() < 0.6:
            t = np.array(tr["cue_after_dir"])
            line(over, m(p1 + t * R), m(p1 + t * R * rng.uniform(2.5, 5)), col, th)
    elif len(path) > 2 and rng.random() < 0.4:  # short reflected leg off the first rail
        q = np.array(path[2])
        dd = unit(q - p1)
        line(over, m(p1 + dd * R), m(p1 + dd * min(np.linalg.norm(q - p1), R * rng.uniform(3, 6))), col, th)
    a = rng.uniform(0.7, 1.0)
    layer[y0:y1, x0:x1] = cv2.addWeighted(over, a, sub, 1 - a, 0)


def draw_cue(layer, alpha, cue, light):
    sg = 1.0 if cue["nrm"] @ light[:2] >= 0 else -1.0  # side facing the light gets the highlight
    q = cue["quad"]
    poly(alpha, cue["outline"], 255)
    for t0, t1, col in cue["segs"]:
        c = np.array(col, float)
        poly(layer, q(t0, t1, -1, 1), tup(c * 0.55))
        poly(layer, q(t0, t1, *sorted((-0.6 * sg, 0.85 * sg))), tup(c))
        poly(layer, q(t0, t1, *sorted((0.25 * sg, 0.55 * sg))), tup(c * 1.3 + 40))


def tilt(rng, box, Wi, Hi):
    """Homography of a camera tilted <= ~6 deg, rescaled so the table stays inside its box."""
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    f = rng.uniform(1.2, 2.2) * max(Wi, Hi)
    p, y, r = np.radians([rng.choice([-1, 1]) * rng.uniform(2, 5.5), rng.uniform(-2, 2), rng.uniform(-1, 1)])
    Rx = np.array([[1, 0, 0], [0, math.cos(p), -math.sin(p)], [0, math.sin(p), math.cos(p)]])
    Ry = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]])
    Rz = np.array([[math.cos(r), -math.sin(r), 0], [math.sin(r), math.cos(r), 0], [0, 0, 1]])
    Rm = Rz @ Ry @ Rx
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]])
    M = K @ np.column_stack([Rm[:, 0], Rm[:, 1], [0, 0, f]]) @ np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]])
    c = hmap(M, [(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
    k = min(1.0, (x1 - x0) / np.ptp(c[:, 0]), (y1 - y0) / np.ptp(c[:, 1]))
    mx, my = (c[:, 0].min() + c[:, 0].max()) / 2, (c[:, 1].min() + c[:, 1].max()) / 2
    return np.array([[k, 0, cx - k * mx], [0, k, cy - k * my], [0, 0, 1]]) @ M


def drop_shadow(img, quad, light, k, blur):
    Hi, Wi = img.shape[:2]
    f = 8
    hs, ws = -(-Hi // f), -(-Wi // f)
    sm = np.zeros((hs, ws), np.float32)
    off = -np.asarray(light[:2]) / light[2] * blur * 0.6
    cv2.fillPoly(sm, [np.round((np.asarray(quad) + off) / f).astype(np.int32)], 1.0)
    sm = cv2.resize(cv2.GaussianBlur(sm, (0, 0), max(blur / f, 0.5)), (ws * f, hs * f))[:Hi, :Wi]
    x, y, w, h = cv2.boundingRect((sm > 0.004).astype(np.uint8))
    if w and h:
        f = (255 * (1 - k * sm[y:y + h, x:x + w]) + 0.5).astype(np.uint8)
        img[y:y + h, x:x + w] = cv2.multiply(np.ascontiguousarray(img[y:y + h, x:x + w]), cv2.merge([f, f, f]),
                                             scale=1 / 255)


def composite(bg, layer, alpha):
    """Alpha-blend the table layer over the background (copy where opaque, blend only the edges)."""
    x, y, w, h = cv2.boundingRect(alpha)
    if w and h:
        a, b, l = alpha[y:y + h, x:x + w], bg[y:y + h, x:x + w], layer[y:y + h, x:x + w]
        np.copyto(b, l, where=(a == 255)[..., None])
        e = (a > 0) & (a < 255)
        af = a[e].astype(np.float32)[:, None] / 255
        b[e] = (b[e] * (1 - af) + l[e] * af + 0.5).astype(np.uint8)
    return bg


def draw_ui(rng, img, lay, u, sty, frame_box):
    """HUD bars, avatars, buttons, text, power bar, spin selector, ball tray. Returns distractors."""
    Hi, Wi = img.shape[:2]
    dis = []
    rc = lambda lo, hi: tup(rng.uniform(lo, hi, 3))
    word = lambda: WORDS[rng.integers(len(WORDS))]

    def label(s, cx, cy, h, col):
        sc = h / 22
        (tw, th), _ = cv2.getTextSize(s, FONT, sc, max(1, round(u)))
        text(img, s, (cx - tw / 2, cy + th / 2), sc, col, u * 1.2)

    def hud_ball(c, r, num, kind, rot=FRONT):
        draw_ball(img, c, r, num, sty, rot)
        dis.append(dict(kind=kind, number=num, center_px=[float(c[0]), float(c[1])], radius_px=float(r)))

    top, bot = lay["top"], lay["bot"]
    if top:
        cv2.rectangle(img, (0, 0), (Wi, int(top)), rc(10, 60), -1)
        cv2.line(img, (0, int(top)), (Wi, int(top)), rc(80, 255), max(1, int(2 * u)))
        ar = top * 0.34
        for side in (0, 1):
            ax = 10 * u + ar if side == 0 else Wi - 10 * u - ar
            ay = top / 2
            name = NAMES[rng.integers(len(NAMES))]
            circle(img, (ax, ay), ar, rc(60, 230))
            circle(img, (ax, ay), ar, (235, 235, 235), max(1, round(2 * u)))
            label(name[0], ax, ay, ar * 0.9, (255, 255, 255))
            sc = top / 90
            (tw, _), _ = cv2.getTextSize(name, FONT, sc, max(1, round(u)))
            nx = ax + ar + 8 * u if side == 0 else ax - ar - 8 * u - tw
            text(img, name, (nx, ay - 0.06 * top), sc, (235, 235, 235), u)
            ir = top * 0.12
            for k in range(int(rng.integers(0, 8))):
                bx = nx + ir + k * 2.5 * ir if side == 0 else nx + tw - ir - k * 2.5 * ir
                hud_ball((bx, ay + 0.24 * top), ir, int(rng.integers(1, 16)), "hud_ball")
        label(word(), Wi / 2, top / 2, top * 0.32, rc(150, 255))
    if bot:
        y0 = Hi - bot
        cv2.rectangle(img, (0, int(y0)), (Wi, Hi), rc(10, 60), -1)
        x, bw = 14 * u, min(150 * u, Wi / 6)
        for _ in range(int(rng.integers(2, 5))):
            col = rc(60, 255)
            rrect(img, x, y0 + bot * 0.2, x + bw, y0 + bot * 0.8, bot * 0.2, col)
            label(word(), x + bw / 2, y0 + bot / 2, bot * 0.26, (20, 20, 20) if sum(col) > 400 else (250, 250, 250))
            x += bw + 12 * u
        for _ in range(int(rng.integers(0, 3))):  # round icon buttons (ball-sized circles)
            r = bot * 0.3
            c = (x + r, y0 + bot / 2)
            circle(img, c, r, rc(60, 255))
            line(img, (c[0] - r / 2, c[1]), (c[0] + r / 2, c[1]), (255, 255, 255), max(1, 2 * u))
            dis.append(dict(kind="round_button", number=None, center_px=list(c), radius_px=r))
            x += 2 * r + 12 * u
        if rng.random() < 0.6:  # spin / english selector: a white "cue ball" with a red dot
            r = bot * 0.36
            c = np.array((Wi - 14 * u - r, y0 + bot / 2))
            circle(img, c, r, (245, 245, 245))
            line(img, c - (r, 0), c + (r, 0), (150, 150, 150), 1)
            line(img, c - (0, r), c + (0, r), (150, 150, 150), 1)
            circle(img, c + rng.uniform(-0.5, 0.5, 2) * r, r * 0.16, (40, 40, 220))
            dis.append(dict(kind="spin", number=None, center_px=c.tolist(), radius_px=r))
    if "pbar" in lay:
        x0, y0, x1, y1 = lay["pbar"]
        vert, fill = (y1 - y0) > (x1 - x0), rng.uniform(0.05, 1)
        if vert:
            bw = (x1 - x0) * 0.32
            b = ((x0 + x1) / 2 - bw / 2, y0 + (y1 - y0) * 0.12, (x0 + x1) / 2 + bw / 2, y1 - (y1 - y0) * 0.12)
        else:
            bw = (y1 - y0) * 0.6
            b = (x0 + (x1 - x0) * 0.1, (y0 + y1) / 2 - bw / 2, x1 - (x1 - x0) * 0.1, (y0 + y1) / 2 + bw / 2)
        rrect(img, b[0] - 3 * u, b[1] - 3 * u, b[2] + 3 * u, b[3] + 3 * u, bw / 2 + 3 * u, (25, 25, 25))
        rrect(img, *b, bw / 2, (70, 70, 70))
        n = 14
        for i in range(int(n * fill)):
            col = tup((40, 200 - 160 * i / n, 60 + 190 * i / n))  # green -> red (BGR)
            if vert:
                yy = b[3] - (i + 1) * (b[3] - b[1]) / n
                cv2.rectangle(img, (int(b[0] + 2 * u), int(yy + u)), (int(b[2] - 2 * u), int(yy + (b[3] - b[1]) / n - u)), col, -1)
            else:
                xx = b[0] + i * (b[2] - b[0]) / n
                cv2.rectangle(img, (int(xx + u), int(b[1] + 2 * u)), (int(xx + (b[2] - b[0]) / n - u), int(b[3] - 2 * u)), col, -1)
    if "tray" in lay:  # white tray with balls outside the table
        x0, y0, x1, y1 = lay["tray"]
        r = lay["tray_r"]
        vert = (y1 - y0) > (x1 - x0)
        span = (y1 - y0 if vert else x1 - x0) * 0.85
        n = int(min(rng.integers(2, 8), (span - 0.6 * r) // (2.3 * r)))
        if n > 0:
            ln = n * 2.3 * r + 0.6 * r
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            bx = (cx - 1.4 * r, cy - ln / 2, cx + 1.4 * r, cy + ln / 2) if vert else (cx - ln / 2, cy - 1.4 * r, cx + ln / 2, cy + 1.4 * r)
            rrect(img, bx[0] - u, bx[1] - u, bx[2] + u, bx[3] + u, 1.4 * r + u, (150, 150, 150))
            rrect(img, *bx, 1.4 * r, rc(232, 252))
            nums = rng.permutation(np.arange(1, 16))[:n]
            for i, num in enumerate(nums):
                t = -ln / 2 + 0.3 * r + (i + 0.5) * 2.3 * r
                hud_ball((cx, cy + t) if vert else (cx + t, cy), r, int(num), "tray_ball", ball_rot(rng, 0.9))
    fx0, fy0, fx1, fy1 = frame_box
    if fy0 - top > 30 * u and rng.random() < 0.6:  # caption above the table
        label(word(), (fx0 + fx1) / 2, (top + fy0) / 2, min(18 * u, (fy0 - top) * 0.5), rc(120, 255))
    return dis


def degrade(rng, img):
    rec = dict(blur=None, noise=None, jpeg=None)
    if rng.random() < 0.2:
        rec["blur"] = rng.uniform(0.4, 1.2)
        img = cv2.GaussianBlur(img, (0, 0), rec["blur"])
    if rng.random() < 0.25:
        rec["noise"] = rng.uniform(1.5, 6)
        img = np.clip(img + rng.standard_normal(img.shape, dtype=np.float32) * rec["noise"], 0, 255).astype(np.uint8)
    if rng.random() < 0.3:
        rec["jpeg"] = int(rng.integers(60, 96))
        img = cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, rec["jpeg"]])[1], cv2.IMREAD_COLOR)
    return img, rec


# ---------------------------------------------------------------- frame
def render_frame(seed: int, **ov):
    """Render one frame. Deterministic per seed (and per set of overrides)."""
    rng = np.random.default_rng(seed)
    opt = lambda k, v: ov.get(k, v)
    Wi, Hi = opt("size", SIZES[rng.integers(len(SIZES))])
    portrait = Hi > Wi
    dpi = float(opt("dpi", rng.choice([d for d in DPIS if min(Wi, Hi) / d >= 540])))
    rotated = bool(opt("rotated", rng.random() < (0.5 if portrait else 0.0625)))
    persp = bool(opt("perspective", rng.random() < 0.15))
    u = dpi

    # table geometry in table units: cushion noses [0,L]x[0,Wt]
    L = 100.0
    Wt = L / rng.uniform(1.9, 2.1)
    R = L * rng.uniform(0.009, 0.022)
    tip_c, tip_s = R * rng.uniform(1.5, 2.3), R * rng.uniform(1.4, 2.0)
    pk = make_pockets(L, Wt, R, tip_c, tip_s, R * rng.uniform(0, 0.8), R * rng.uniform(0, 0.7))
    rim = R * rng.uniform(0.15, 0.4) if rng.random() < 0.7 else 0.0
    need = max(max(-p["center"][0], p["center"][0] - L, -p["center"][1], p["center"][1] - Wt) + p["hole_radius"] for p in pk)
    T = max(L * rng.uniform(0.045, 0.085), need + rim + 0.3 * R)

    lay = layout(rng, Wi, Hi, u, portrait)
    ow, oh = (Wt + 2 * T, L + 2 * T) if rotated else (L + 2 * T, Wt + 2 * T)
    ax0, ay0, ax1, ay1 = lay["avail"]
    s = min((ax1 - ax0) / ow, (ay1 - ay0) / oh) * rng.uniform(0.82, 0.99)
    cx = (ax0 + ax1) / 2 + rng.uniform(-0.5, 0.5) * (ax1 - ax0 - ow * s)
    cy = (ay0 + ay1) / 2 + rng.uniform(-0.5, 0.5) * (ay1 - ay0 - oh * s)
    if rotated:  # table +x -> image down, table +y -> image left
        A = np.array([[0, -s, cx + s * Wt / 2], [s, 0, cy - s * L / 2], [0, 0, 1.0]])
    else:
        A = np.array([[s, 0, cx - s * L / 2], [0, s, cy - s * Wt / 2], [0, 0, 1.0]])

    rack = bool(opt("rack", rng.random() < 0.10))
    has_cue = bool(opt("cue_ball", rng.random() < 0.95))
    n_balls = int(opt("n_balls", rng.integers(1, 17)))
    balls = place_balls(rng, L, Wt, R, pk, n_balls, has_cue, rack)
    cue_xy = balls.get(0)
    objs = {k: v for k, v in balls.items() if k}
    stick = bool(opt("stick", rng.random() < 0.8)) and cue_xy is not None
    guide = bool(opt("guideline", rng.random() < 0.5)) and cue_xy is not None
    aim = aim_angle(rng, cue_xy, objs, pk, R) if cue_xy is not None else 0.0
    aim = math.atan2(math.sin(aim), math.cos(aim))
    gap = rng.uniform(0, 3) * R
    tr = shot(cue_xy, aim, objs, L, Wt, R, pk) if (stick or guide) else None

    sty = ball_style(rng)
    felt = opt("felt", list(FELTS)[rng.integers(len(FELTS))])
    wood = opt("frame", "wood" if rng.random() < 0.6 else "metal") == "wood"
    felt_col = np.array(FELTS[felt][::-1], float) * rng.uniform(0.85, 1.15) * rng.uniform(0.92, 1.08, 3)
    frame_col = (np.array(WOODS[rng.integers(len(WOODS))][::-1], float) * rng.uniform(0.85, 1.1) if wood
                 else rng.uniform(25, 75) * rng.uniform(0.9, 1.1, 3))
    g = SimpleNamespace(
        L=L, W=Wt, R=R, T=T, cw=T * rng.uniform(0.3, 0.45), s=s, A=A, rot=rotated, u=u, pk=pk, rim=rim,
        balls=balls, tip_c=tip_c, tip_s=tip_s, phi_c=math.radians(rng.uniform(20, 45)),
        phi_s=math.radians(rng.uniform(-10, 25)), wood=wood, frame_col=frame_col,
        rim_col=[(40, 40, 40), (15, 15, 15), (60, 140, 180), (170, 170, 170)][rng.integers(4)],
        felt_col=felt_col, cush_col=felt_col * rng.uniform(0.9, 1.1, 3), ck=rng.uniform(0.55, 0.8),
        vig=rng.uniform(0.1, 0.4), lamp=(L * rng.uniform(0.35, 0.65), Wt * rng.uniform(0.35, 0.65)),
        fnoise=rng.uniform(0.008, 0.025), mottle=rng.uniform(0, 0.015), eshadow=rng.uniform(0.03, 0.15), hole_col=tup([rng.uniform(6, 26)] * 3),
        diamonds=rng.random() < 0.85, diamond_round=rng.random() < 0.4,
        diamond_col=[(235, 240, 245), (255, 255, 255), (200, 200, 200), (80, 180, 220)][rng.integers(4)],
        corner_r=T * s * rng.uniform(0, 0.7), shadow_k=rng.uniform(0.3, 0.55))
    cue = make_cue(rng, A, cue_xy, aim, R, gap, s, u, sty["light"]) if stick else None

    layer, alpha = np.zeros((Hi, Wi, 3), np.uint8), np.zeros((Hi, Wi), np.uint8)
    box = draw_table(rng, g, layer, alpha, sty, cue)
    for num, xy in balls.items():
        draw_ball(layer, hmap(A, [xy])[0], R * s, num, sty, ball_rot(rng), rng.uniform(-50, 50))
    if guide:
        draw_guide(rng, layer, box, A, tr, objs, R, s, u)
    if cue:
        draw_cue(layer, alpha, cue, sty["light"])

    fr = hmap(A, [(-T, -T), (L + T, Wt + T)])
    fbox = (*fr.min(0), *fr.max(0))
    P = tilt(rng, fbox, Wi, Hi) if persp else np.eye(3)
    if persp:
        layer = cv2.warpPerspective(layer, P, (Wi, Hi), flags=cv2.INTER_LINEAR)
        alpha = cv2.warpPerspective(alpha, P, (Wi, Hi), flags=cv2.INTER_LINEAR)
    H = P @ A
    H = H / H[2, 2]
    img = background(rng, Wi, Hi)
    drop_shadow(img, hmap(H, [(-T, -T), (L + T, -T), (L + T, Wt + T), (-T, Wt + T)]), sty["light"],
                rng.uniform(0.25, 0.5), s * T * 0.4)
    img = composite(img, layer, alpha)
    dis = draw_ui(rng, img, lay, u, sty, fbox)
    img, deg = degrade(rng, img) if opt("degrade", True) else (img, None)

    px = lambda pts: hmap(H, pts)

    def rad_px(xy, e=1e-3):  # local isotropic scale of H at xy
        J = np.column_stack([(px([(xy[0] + e, xy[1])]) - px([(xy[0] - e, xy[1])]))[0],
                             (px([(xy[0], xy[1] + e)]) - px([(xy[0], xy[1] - e)]))[0]]) / (2 * e)
        return R * math.sqrt(abs(np.linalg.det(J)))

    kind = lambda n: "cue" if n == 0 else "eight" if n == 8 else "solid" if n < 8 else "stripe"
    bl = [dict(kind=kind(n), number=n, center_table=xy, center_px=px([xy])[0], radius_px=rad_px(xy))
          for n, xy in sorted(balls.items())]
    cue_lab = truth = None
    if tr is not None:
        c0, c1 = px([cue_xy, (cue_xy[0] + 1e-3 * math.cos(aim), cue_xy[1] + 1e-3 * math.sin(aim))])
        cue_lab = dict(stick=stick, guideline=guide, angle_table=aim, angle_px=math.atan2(*(c1 - c0)[::-1]),
                       tip_px=px([cue["tip_table"]])[0] if cue else None, tip_gap=gap if cue else None)
        path = lambda p: None if p is None else px(p)
        truth = dict(cue_path_table=tr["cue_path"], cue_path_px=path(tr["cue_path"]), cue_end=tr["cue_end"],
                     first_hit=tr["first_hit"], ghost_table=tr["ghost"],
                     ghost_px=None if tr["ghost"] is None else px([tr["ghost"]])[0],
                     object_path_table=tr["object_path"], object_path_px=path(tr["object_path"]),
                     object_end=tr["object_end"], object_hit=tr["object_hit"],
                     cue_after_dir_table=tr["cue_after_dir"], object_pocket=tr["object_pocket"],
                     cue_pocket=tr["cue_pocket"])
    labels = rnd(dict(
        image=None, seed=seed, width=Wi, height=Hi, dpi_scale=dpi, perspective=persp, rotated=rotated,
        H_table_to_image=None,
        table=dict(cushion_corners_px=px([(0, 0), (L, 0), (L, Wt), (0, Wt)]), length=L, width=Wt, ball_radius=R,
                   scale_px=s),
        ball_radius_px=float(np.median([b["radius_px"] for b in bl])) if bl else R * s,
        pockets=[dict(id=p["id"], center_table=p["center"], center_px=px([p["center"]])[0],
                      capture_radius=p["capture_radius"], hole_radius=p["hole_radius"]) for p in pk],
        balls=bl, cue=cue_lab, truth=truth, distractors=dis, degrade=deg,
        style=dict(felt=felt, frame="wood" if wood else "metal", rack=rack)))
    labels["H_table_to_image"] = H.tolist()  # full precision
    return img, labels


# ---------------------------------------------------------------- previews / CLI
def draw_truth(img, lab):
    """Overlay of the ground truth for eyeballing."""
    out = img.copy()
    t = max(1, round(lab["width"] / 700))
    H = np.array(lab["H_table_to_image"])
    cv2.polylines(out, [fp(lab["table"]["cushion_corners_px"])], True, (0, 255, 0), t, AA, SH)
    a = np.linspace(0, 2 * np.pi, 48)
    for p in lab["pockets"]:
        ring = np.array(p["center_table"]) + p["capture_radius"] * np.c_[np.cos(a), np.sin(a)]
        cv2.polylines(out, [fp(hmap(H, ring))], True, (0, 165, 255), t, AA, SH)
    for b in lab["balls"]:
        circle(out, b["center_px"], b["radius_px"], (255, 255, 0), t)
    for d in lab["distractors"]:
        c, r = np.array(d["center_px"]), d["radius_px"]
        line(out, c - r, c + r, (0, 0, 255), t)
        line(out, c + (-r, r), c + (r, -r), (0, 0, 255), t)
    tr = lab["truth"]
    if tr:
        cv2.polylines(out, [fp(tr["cue_path_px"])], False, (0, 255, 255), t + 1, AA, SH)
        if tr["ghost_px"]:
            circle(out, tr["ghost_px"], lab["ball_radius_px"], (255, 255, 255), t + 1)
            cv2.polylines(out, [fp(tr["object_path_px"])], False, (255, 0, 255), t + 1, AA, SH)
            if tr["cue_after_dir_table"]:
                g = np.array(tr["ghost_table"])
                e = g + np.array(tr["cue_after_dir_table"]) * 6 * lab["table"]["ball_radius"]
                line(out, *hmap(H, [g, e]), (0, 255, 0), t + 1)
    if lab["cue"] and lab["cue"]["tip_px"]:
        circle(out, lab["cue"]["tip_px"], 3 * t, (0, 0, 255))
    return out


def caption(i, lab):
    f = [f"{i:02d} {lab['width']}x{lab['height']} @{lab['dpi_scale']:g}"]
    f += ["ROT"] * lab["rotated"] + ["PERSP"] * lab["perspective"]
    if lab["degrade"] and lab["degrade"]["jpeg"]:
        f.append(f"jpg{lab['degrade']['jpeg']}")
    tr = lab["truth"]
    if tr:
        f.append(f"hit={tr['first_hit']} pot={tr['object_pocket']} scr={tr['cue_pocket']}")
    return " ".join(f)


def contact_sheet(imgs, caps, tile=(480, 300), cols=4):
    rows = -(-len(imgs) // cols)
    sheet = np.full((rows * tile[1], cols * tile[0], 3), 24, np.uint8)
    for i, (im, cap) in enumerate(zip(imgs, caps)):
        h, w = im.shape[:2]
        k = min((tile[0] - 4) / w, (tile[1] - 22) / h)
        sm = cv2.resize(im, (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA)
        x = (i % cols) * tile[0] + (tile[0] - sm.shape[1]) // 2
        y = (i // cols) * tile[1] + 18
        sheet[y:y + sm.shape[0], x:x + sm.shape[1]] = sm
        text(sheet, cap, ((i % cols) * tile[0] + 4, (i // cols) * tile[1] + 13), 0.38, (220, 220, 220), 1)
    return sheet


def _job(job):
    seed, idx, out, ov = job
    cv2.setNumThreads(1)
    t0 = time.perf_counter()
    img, lab = render_frame(seed, **ov)
    t1 = time.perf_counter()
    lab["image"] = f"{idx:06d}.png"
    cv2.imwrite(os.path.join(out, lab["image"]), img, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    with open(os.path.join(out, f"{idx:06d}.json"), "w") as f:
        json.dump(lab, f, separators=(",", ":"))
    return t1 - t0, time.perf_counter() - t1


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m bench.synth.render", description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--count", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0, help="frame i uses seed S+i")
    ap.add_argument("--no-perspective", action="store_true")
    ap.add_argument("--preview", action="store_true", help="also write preview.png + preview_truth.png (first 16)")
    ap.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) // 4)))
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    ov = {"perspective": False} if a.no_perspective else {}
    jobs = [(a.seed + i, i, a.out, ov) for i in range(a.count)]
    t0 = time.perf_counter()
    if a.workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(a.workers) as ex:
            times = list(ex.map(_job, jobs, chunksize=4))
    else:
        times = [_job(j) for j in jobs]
    if times:
        r, w = (np.mean([t[i] for t in times]) * 1000 for i in (0, 1))
        print(f"{len(times)} frames -> {a.out} in {time.perf_counter() - t0:.1f}s wall ({a.workers} workers); "
              f"per frame on one core: render {r:.0f} ms + png/json {w:.0f} ms")
    if a.preview:
        frames = [render_frame(a.seed + i, **ov) for i in range(16)]
        caps = [caption(i, lab) for i, (_, lab) in enumerate(frames)]
        cv2.imwrite(os.path.join(a.out, "preview.png"), contact_sheet([f[0] for f in frames], caps))
        cv2.imwrite(os.path.join(a.out, "preview_truth.png"), contact_sheet([draw_truth(*f) for f in frames], caps))
        print("wrote", os.path.join(a.out, "preview.png"), "and preview_truth.png")


if __name__ == "__main__":
    main()
