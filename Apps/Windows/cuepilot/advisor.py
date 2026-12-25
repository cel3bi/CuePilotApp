"""Which ball, which pocket, and how far off the cue is.

Works in table space. A shot is ranked by its aim margin: how many degrees
the cue may be off, either way, and still pot the ball. That one number
already folds in distance, cut angle and pocket size.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .geometry import Table, predict_shot

SIDES = ("open", "solids", "stripes", "any")
MAX_CUT = 80.0


@dataclass
class Shot:
    target: int                 # index into the object-ball list
    pocket: str
    ghost: np.ndarray           # table units
    angle: float                # aim, table radians
    cut: float                  # degrees
    margin: float               # degrees of aim error the shot forgives
    rail: str | None = None     # t/b/l/r for a one-rail bank


@dataclass
class Advice:
    side: str
    legal: list                 # object-ball indices you may hit first
    left: dict                  # balls left: solids, stripes, eight
    shots: list = field(default_factory=list)
    status: str = "none"        # none | pot | wrong ball | scratch | miss
    turn: float | None = None   # degrees to turn to reach shots[0]; + is clockwise on screen


def legal_targets(kinds, side: str):
    """Object-ball indices the player may hit first, and what's left on the table."""
    left = {"solids": sum(k == "solid" for k in kinds), "stripes": sum(k == "stripe" for k in kinds),
            "eight": sum(k == "eight" for k in kinds)}
    if side == "any":
        return list(range(len(kinds))), left
    if side == "open":
        legal = [i for i, k in enumerate(kinds) if k in ("solid", "stripe")]
    else:
        want = side[:-1]
        legal = [i for i, k in enumerate(kinds) if k == want]
    if not legal:
        legal = [i for i, k in enumerate(kinds) if k == "eight"]
    return legal, left


def _clear(a, b, balls, skip, gap):
    """No ball centre within `gap` of the segment a-b."""
    d = b - a
    n = float(np.hypot(*d))
    if n < 1e-9:
        return True
    d = d / n
    for i, p in enumerate(balls):
        if i in skip:
            continue
        r = p - a
        t = min(max(float(r @ d), 0.0), n)
        if float(np.hypot(*(r - t * d))) < gap:
            return False
    return True


def _pocket_target(table: Table, pk):
    """(mouth point, rough half opening for a ball centre, inward direction, widest entry)."""
    c = np.asarray(pk.center, float)
    mid = np.array([table.L / 2, table.W / 2])
    if pk.id[1] == "c":
        n = np.array([0.0, 1.0 if c[1] < mid[1] else -1.0])
        limit = 62.0
    else:
        n = np.array([1.0 if c[0] < mid[0] else -1.0, 1.0 if c[1] < mid[1] else -1.0]) / math.sqrt(2)
        limit = 50.0
    # aim into the mouth, not at the hole: a shallow line to the hole clips the jaw
    return c + 0.8 * pk.radius * n, 0.6 * table.R, n, limit


def find_shots(table: Table, cue, balls, legal, banks: bool = True, limit: int = 8):
    cue = np.asarray(cue, float)
    balls = [np.asarray(b, float) for b in balls]
    R = table.R
    D = table.contact if table.contact is not None else 2 * R
    inset = table.bounce_inset if table.bounce_inset is not None else R
    gap = 1.98 * R
    out = []

    def consider(i, pk, goal, half, n, max_in, mouth, rail=None, via=None):
        b = balls[i]
        u = goal - b
        d2 = float(np.hypot(*u))
        if d2 < 1e-6:
            return
        u = u / d2
        ghost = b - D * u
        if not (0.9 * R <= ghost[0] <= table.L - 0.9 * R and 0.9 * R <= ghost[1] <= table.W - 0.9 * R):
            return
        v = ghost - cue
        d1 = float(np.hypot(*v))
        if d1 < 1e-6:
            return
        v = v / d1
        cut = math.degrees(math.acos(float(np.clip(v @ u, -1, 1))))
        if cut > MAX_CUT or not _clear(cue, ghost, balls, {i}, gap):
            return
        if via is None:
            if math.degrees(math.acos(float(np.clip(-(u @ n), -1, 1)))) > max_in and d2 > 3 * R:
                return
            if not _clear(b, goal, balls, {i}, gap):
                return
            k = 1.0
        else:
            hit = via(b, u)
            if hit is None or not _clear(b, hit, balls, {i}, gap) or not _clear(hit, mouth, balls, {i}, gap):
                return
            w = mouth - hit
            if math.degrees(math.acos(float(np.clip(-(w @ n) / max(np.hypot(*w), 1e-9), -1, 1)))) > max_in:
                return
            k = 0.6
        spread = math.atan2(half, d2)                               # object ball may leave this far off line
        margin = math.degrees(k * spread * D * math.cos(math.radians(cut)) / d1)
        out.append(Shot(i, pk.id, ghost, math.atan2(v[1], v[0]), cut, margin, rail))

    for pk in table.pockets:
        c, half, n, max_in = _pocket_target(table, pk)
        for i in legal:
            consider(i, pk, c, half, n, max_in, c)
            if not banks:
                continue
            for rail, ax, pos in (("t", 1, inset), ("b", 1, table.W - inset), ("l", 0, inset), ("r", 0, table.L - inset)):
                if abs(c[ax] - pos) < 3 * R:
                    continue  # pocket sits on that rail
                m = c.copy()
                m[ax] = 2 * pos - c[ax]

                def via(b, u, ax=ax, pos=pos):
                    if abs(u[ax]) < 1e-6:
                        return None
                    t = (pos - b[ax]) / u[ax]
                    h = b + t * u
                    o = 1 - ax
                    size = table.L if o == 0 else table.W
                    return h if t > 0 and 2.5 * R < h[o] < size - 2.5 * R else None

                consider(i, pk, m, half, n, max_in, c, rail, via)
    out.sort(key=lambda s: -s.margin)
    # the ranking above is a quick estimate; settle the best ones by playing them
    kept = []
    for s in out[: 2 * limit + 4]:
        if len(kept) >= limit:
            break
        if _settle(table, cue, balls, s):
            kept.append(s)
    kept.sort(key=lambda s: -s.margin)
    return kept


def _settle(table, cue, balls, s: Shot, widest: float = 6.0) -> bool:
    """Simulate the shot, find the aim window that still pots it, and centre
    the aim in that window. False if it doesn't go."""
    def pots(a):
        pr = predict_shot(table, cue, (math.cos(a), math.sin(a)), balls, object_bounces=1)
        op = pr.object_path
        return pr.target == s.target and pr.cue.bounces == 0 and op.pocket == s.pocket and op.bounces == (1 if s.rail else 0)

    if not pots(s.angle):
        return False
    ends = []
    for sg in (-1, 1):
        lo, hi = 0.0, math.radians(0.05)
        while hi < math.radians(widest) and pots(s.angle + sg * hi):
            lo, hi = hi, hi * 2
        for _ in range(7):
            m = (lo + hi) / 2
            lo, hi = (m, hi) if pots(s.angle + sg * m) else (lo, m)
        ends.append(sg * lo)
    s.angle += (ends[0] + ends[1]) / 2
    s.margin = math.degrees(ends[1] - ends[0]) / 2 * (0.6 if s.rail else 1.0)  # a rail adds error of its own
    D = table.contact if table.contact is not None else 2 * table.R
    d = np.array([math.cos(s.angle), math.sin(s.angle)])
    f = np.asarray(cue, float) - balls[s.target]
    b = float(f @ d)
    s.ghost = np.asarray(cue, float) + (-b - math.sqrt(max(b * b - float(f @ f) + D * D, 0.0))) * d
    u = balls[s.target] - s.ghost
    s.cut = math.degrees(math.acos(float(np.clip(d @ u / max(np.hypot(*u), 1e-9), -1, 1))))
    return s.margin > 0.02


def judge(pr, legal) -> str:
    """What the shot being aimed right now would do."""
    if pr.cue.end == "pocket" or (pr.cue_after is not None and pr.cue_after.end == "pocket"):
        return "scratch"
    if pr.target is None:
        return "miss"
    if pr.target not in legal:
        return "wrong ball"
    return "pot" if pr.object_path is not None and pr.object_path.pocket else "miss"


def choose(shots, aim):
    """(shot to suggest, degrees to turn). Among near-equal shots, the one
    closest to where the player already points."""
    if not shots:
        return None, None
    a = math.atan2(aim[1], aim[0])
    turn = lambda s: math.degrees(math.atan2(math.sin(s.angle - a), math.cos(s.angle - a)))
    near = min((s for s in shots if s.margin >= 0.6 * shots[0].margin), key=lambda s: abs(turn(s)))
    s = near if abs(turn(near)) < 6 else shots[0]
    return s, turn(s)


def advise(table: Table, cue, balls, kinds, side: str = "open", aim=None, banks: bool = True, prefer: int | None = None):
    """aim: current direction in table space, or None. prefer: pin a target ball."""
    legal, left = legal_targets(kinds, side)
    adv = Advice(side, legal, left)
    adv.shots = find_shots(table, cue, balls, [prefer] if prefer is not None else legal, banks)
    if aim is None:
        return adv, None
    pr = predict_shot(table, cue, aim, balls)
    adv.status = judge(pr, legal)
    s, adv.turn = choose(adv.shots, aim)
    if s is not None:
        adv.shots.sort(key=lambda q: q is not s)
    return adv, pr
