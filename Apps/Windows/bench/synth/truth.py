"""Reference shot model in table space (pure Python, no numpy).

Table space: the cushion-nose rectangle is [0,L]x[0,W]; a ball centre lives in [R,L-R]x[R,W-R].
Definitions are in README.md. Self-checks: python -m bench.synth.truth
"""
from __future__ import annotations

import math

POCKET_IDS = ("tl", "tc", "tr", "bl", "bc", "br")


def pockets(L, W, R, corner_tip, side_tip, corner_setback=0.0, side_setback=0.0):
    """The six pockets as dicts {id, center, hole_radius, capture_radius, jaws}.

    corner_tip / side_tip: distance along the cushion nose from the cushion corner / long-rail
    midpoint to the jaw tip, where the cushion nose ends.
    corner_setback / side_setback: how far the hole centre sits outward from the cushion corner
    (along the diagonal) or from the rail midpoint (perpendicular to the rail).
    hole_radius: the drawn dark disc. It passes exactly through the jaw tips.
    capture_radius: distance from the centre to a ball centre resting against a jaw tip, so the
    mouth on the ball-centre line (y=R etc.) is exactly the chord of the capture circle.
    """
    out = {}
    q = corner_setback / math.sqrt(2)
    for pid, cx, cy in (("tl", 0.0, 0.0), ("tr", L, 0.0), ("bl", 0.0, W), ("br", L, W)):
        sx, sy = (1 if cx == 0 else -1), (1 if cy == 0 else -1)  # inward signs
        c = (cx - sx * q, cy - sy * q)
        tip = (cx + sx * corner_tip, cy)
        out[pid] = dict(id=pid, center=c, hole_radius=math.dist(c, tip),
                        capture_radius=math.dist(c, (tip[0], cy + sy * R)),
                        jaws=[tip, (cx, cy + sy * corner_tip)])
    for pid, cy in (("tc", 0.0), ("bc", W)):
        sy = 1 if cy == 0 else -1
        c = (L / 2, cy - sy * side_setback)
        tips = [(L / 2 - side_tip, cy), (L / 2 + side_tip, cy)]
        out[pid] = dict(id=pid, center=c, hole_radius=math.dist(c, tips[0]),
                        capture_radius=math.dist(c, (tips[0][0], cy + sy * R)), jaws=tips)
    return [out[k] for k in POCKET_IDS]


def _ray_circle(px, py, dx, dy, c, rad):
    """First t >= 0 where the moving point enters the circle; None if it never does."""
    fx, fy = px - c[0], py - c[1]
    b = fx * dx + fy * dy
    cc = fx * fx + fy * fy - rad * rad
    if cc <= 0:
        return 0.0 if b < 0 else None  # already inside/touching: counts only when moving inward
    disc = b * b - cc
    if b >= 0 or disc < 0:
        return None
    return -b - math.sqrt(disc)


def trace(p, d, L, W, R, pkts, balls, max_bounces, max_len):
    """Trace a ball centre from p along unit d.

    balls: [(number, (x, y))] obstacles (contact at centre distance 2R).
    Earliest event wins (ties: ball, then pocket, then cushion). The centre reflects off
    x=R, x=L-R, y=R, y=W-R at most max_bounces times; the next cushion contact after that ends
    the path. Travel is capped at max_len. Returns {path, end, ball, pocket, bounces}.
    """
    px, py = p
    dx, dy = d
    path, left, bounces = [(px, py)], max_len, 0
    while True:
        t, kind, arg = left, "length", None
        for num, q in balls:
            tb = _ray_circle(px, py, dx, dy, q, 2 * R)
            if tb is not None and tb < t:
                t, kind, arg = tb, "ball", num
        for pk in pkts:
            tp = _ray_circle(px, py, dx, dy, pk["center"], pk["capture_radius"])
            if tp is not None and tp < t:
                t, kind, arg = tp, "pocket", pk["id"]
        tx = (L - R - px) / dx if dx > 1e-15 else (R - px) / dx if dx < -1e-15 else math.inf
        ty = (W - R - py) / dy if dy > 1e-15 else (R - py) / dy if dy < -1e-15 else math.inf
        tc = max(min(tx, ty), 0.0)
        if tc < t:
            t, kind = tc, "cushion"
        px, py = px + dx * t, py + dy * t
        path.append((px, py))
        left -= t
        if kind != "cushion" or bounces == max_bounces:
            return dict(path=path, end=kind, ball=arg if kind == "ball" else None,
                        pocket=arg if kind == "pocket" else None, bounces=bounces)
        bounces += 1
        if abs(tx - tc) < 1e-9:
            dx, px = -dx, min(max(px, R), L - R)
        if abs(ty - tc) < 1e-9:
            dy, py = -dy, min(max(py, R), W - R)


def shot(cue, aim, balls, L, W, R, pkts, cue_bounces=4, obj_bounces=3, max_len=None):
    """Reference trajectory for a cue ball at `cue` shot at angle `aim` (radians, table space).

    balls: {number: (x, y)} object balls (cue excluded). Returns table-space truth:
    cue_path, cue_end, cue_pocket, first_hit, ghost, cue_after_dir, object_path, object_end,
    object_hit (ball that stops the object path), object_pocket.
    """
    max_len = 3 * L if max_len is None else max_len
    d = (math.cos(aim), math.sin(aim))
    c = trace(cue, d, L, W, R, pkts, list(balls.items()), cue_bounces, max_len)
    out = dict(cue_path=c["path"], cue_end=c["end"], cue_pocket=c["pocket"], first_hit=c["ball"],
               ghost=None, cue_after_dir=None, object_path=None, object_end=None,
               object_hit=None, object_pocket=None)
    if c["ball"] is None:
        return out
    g, o = c["path"][-1], balls[c["ball"]]
    k = math.dist(g, o)
    n = ((o[0] - g[0]) / k, (o[1] - g[1]) / k)
    dot = d[0] * n[0] + d[1] * n[1]
    tx, ty = d[0] - dot * n[0], d[1] - dot * n[1]
    tl = math.hypot(tx, ty)
    others = [(num, q) for num, q in balls.items() if num != c["ball"]]
    ob = trace(o, n, L, W, R, pkts, others, obj_bounces, max_len)
    out.update(ghost=g, cue_after_dir=(tx / tl, ty / tl) if tl > 1e-6 else None,
               object_path=ob["path"], object_end=ob["end"], object_hit=ob["ball"],
               object_pocket=ob["pocket"])
    return out


def _selftest():
    L, W, R = 100.0, 50.0, 1.0
    P = pockets(L, W, R, 2.5 * R, 1.6 * R)
    close = lambda a, b, tol=1e-9: all(abs(x - y) <= tol for x, y in zip(a, b))
    by = {p["id"]: p for p in P}

    # pocket definition: mouth chord of the capture circle on the centre line == jaw tips
    tl, tc = by["tl"], by["tc"]
    assert abs(math.dist(tl["center"], (2.5, 1.0)) - tl["capture_radius"]) < 1e-12
    assert abs(math.dist(tc["center"], tc["jaws"][1]) - tc["hole_radius"]) < 1e-12

    # symmetric bounce: 45 deg in, 45 deg out, mirror image of the incoming leg
    s = shot((20, 25), -math.pi / 4, {}, L, W, R, P)
    a, b, c = s["cue_path"][:3]
    assert close(b, (44, 1)) and close(c, (92, 49)), s["cue_path"][:3]
    assert abs((c[0] - b[0]) - (c[1] - b[1])) < 1e-9

    # straight-in pot along the diagonal into tl, dead straight => no tangent
    s = shot((40, 40), math.atan2(-1, -1), {5: (20, 20)}, L, W, R, P)
    assert s["first_hit"] == 5 and s["object_pocket"] == "tl" and s["cue_after_dir"] is None
    assert close(s["ghost"], (20 + math.sqrt(2), 20 + math.sqrt(2)), 1e-9)

    # cut shot: ghost at centre distance 2R, object along the line of centres, tangent is perpendicular
    s = shot((20, 25), 0.0, {3: (50, 25.5)}, L, W, R, P)
    g = s["ghost"]
    assert close(g, (50 - math.sqrt(4 - 0.25), 25)) and abs(math.dist(g, (50, 25.5)) - 2) < 1e-9
    n = ((50 - g[0]) / 2, (25.5 - g[1]) / 2)
    t = s["cue_after_dir"]
    assert abs(n[0] * t[0] + n[1] * t[1]) < 1e-9 and t[1] < 0

    # straight into the side pocket: path ends where it enters the capture circle
    s = shot((50, 25), -math.pi / 2, {}, L, W, R, P)
    assert s["cue_pocket"] == "tc" and abs(math.dist(s["cue_path"][-1], tc["center"]) - tc["capture_radius"]) < 1e-9

    # object path stops at the first ball it would hit
    s = shot((30, 25), 0.0, {1: (50, 25), 2: (70, 25)}, L, W, R, P)
    assert s["first_hit"] == 1 and s["object_hit"] == 2 and close(s["object_path"][-1], (68, 25))

    # length cap: 3L of travel back and forth along the long axis
    s = shot((30, 25), 0.0, {}, L, W, R, P)
    tot = sum(math.dist(p, q) for p, q in zip(s["cue_path"], s["cue_path"][1:]))
    assert s["cue_end"] == "length" and abs(tot - 300) < 1e-9 and close(s["cue_path"][-1], (64, 25))

    # bounce cap: 4 reflections, path ends at the 5th cushion contact
    s = shot((20, 25), math.radians(75), {}, L, W, R, P)
    assert s["cue_end"] == "cushion" and len(s["cue_path"]) == 6, s

    # frozen pair (the generator leaves a 0.002R gap): contact almost immediately; aiming away misses
    s = shot((30, 25), 0.0, {9: (32.002, 25)}, L, W, R, P)
    assert s["first_hit"] == 9 and close(s["ghost"], (30.002, 25))
    assert shot((30, 25), math.pi / 2, {9: (32.002, 25)}, L, W, R, P)["first_hit"] is None
    print("truth.py: all checks passed")


if __name__ == "__main__":
    _selftest()
