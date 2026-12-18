"""Table model and shot geometry.

Table space: x runs along the long cushion, y along the short one. The
cushion-nose rectangle is [0, L] x [0, W]; a ball centre is confined to
[R, L-R] x [R, W-R]. Units are close to image pixels for a top-down view.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

POCKET_IDS = ("tl", "tc", "tr", "br", "bc", "bl")
EPS = 1e-6


@dataclass
class Pocket:
    id: str
    center: np.ndarray  # table units
    radius: float       # capture radius: the ball centre is gone once inside
    detected: bool = False


@dataclass
class Table:
    H: np.ndarray           # table -> image homography (3x3)
    L: float
    W: float
    R: float                # ball radius, table units
    pockets: list[Pocket] = field(default_factory=list)
    corners_px: np.ndarray | None = None  # cushion-nose quad in image px (table order)
    bounce_inset: float | None = None     # where the centre reflects; None = R (pure geometry)
    contact: float | None = None          # centre distance at ball contact; None = 2R

    def __post_init__(self) -> None:
        self.Hinv = np.linalg.inv(self.H)

    def to_img(self, pts) -> np.ndarray:
        return apply_h(self.H, pts)

    def to_table(self, pts) -> np.ndarray:
        return apply_h(self.Hinv, pts)

    def px_per_unit(self, p) -> float:
        """Local image scale at table point p."""
        p = np.asarray(p, float)
        a = self.to_img(np.array([p, p + (1, 0), p + (0, 1)]))
        return float((np.linalg.norm(a[1] - a[0]) + np.linalg.norm(a[2] - a[0])) / 2)


def apply_h(H: np.ndarray, pts) -> np.ndarray:
    pts = np.asarray(pts, float)
    one = pts.ndim == 1
    p = np.atleast_2d(pts)
    q = np.c_[p, np.ones(len(p))] @ H.T
    q = q[:, :2] / q[:, 2:3]
    return q[0] if one else q


def default_pockets(L: float, W: float, R: float) -> list[Pocket]:
    corner_off = 0.55 * R
    side_off = 0.9 * R
    pos = {
        "tl": (-corner_off, -corner_off),
        "tc": (L / 2, -side_off),
        "tr": (L + corner_off, -corner_off),
        "br": (L + corner_off, W + corner_off),
        "bc": (L / 2, W + side_off),
        "bl": (-corner_off, W + corner_off),
    }
    return [Pocket(k, np.array(v, float), (1.75 if k[1] != "c" else 1.55) * R) for k, v in pos.items()]


# ---------------------------------------------------------------- ray math

def _ray_circle(p, d, c, r) -> float:
    """Smallest t > 0 with |p + t d - c| = r (entering), inf if none."""
    f = p - c
    b = float(f @ d)
    cc = float(f @ f) - r * r
    disc = b * b - cc
    if disc < 0:
        return np.inf
    s = np.sqrt(disc)
    t0 = -b - s
    if t0 > EPS:
        return t0
    return np.inf


@dataclass
class Trace:
    points: list            # polyline, table units
    end: str                # "ball", "pocket", "length", "bounces"
    hit: int | None = None  # index into the obstacle list
    ghost: np.ndarray | None = None
    pocket: str | None = None
    bounces: int = 0


def trace(table: Table, start, direction, obstacles=(), max_bounces: int = 3,
          max_length: float | None = None, pocket_slack: float = 0.0) -> Trace:
    """Follow a ball centre from `start` along `direction`.

    obstacles: sequence of ball centres (table units) the moving ball can hit.
    Cushions reflect the centre off the lines R from the cushion nose.
    """
    L, W, R = table.L, table.W, table.R
    inset = table.bounce_inset if table.bounce_inset is not None else R
    contact = table.contact if table.contact is not None else 2 * R
    p = np.asarray(start, float).copy()
    d = np.asarray(direction, float)
    n = np.linalg.norm(d)
    if n < EPS:
        return Trace([p.copy()], "length")
    d = d / n
    remaining = max_length if max_length is not None else 3.0 * L
    pts = [p.copy()]
    obs = [np.asarray(o, float) for o in obstacles]
    lo = np.array([inset, inset])
    hi = np.array([L - inset, W - inset])
    bounces = 0
    for _ in range(max_bounces + 2):
        t_best, kind, idx = remaining, "length", None
        for i, c in enumerate(obs):
            t = _ray_circle(p, d, c, contact)
            if t < t_best:
                t_best, kind, idx = t, "ball", i
        for i, pk in enumerate(table.pockets):
            t = _ray_circle(p, d, pk.center, pk.radius + pocket_slack)
            if t < t_best:
                t_best, kind, idx = t, "pocket", i
        t_wall, normal_axes = np.inf, []
        for ax in (0, 1):
            if d[ax] > EPS:
                t = (hi[ax] - p[ax]) / d[ax]
            elif d[ax] < -EPS:
                t = (lo[ax] - p[ax]) / d[ax]
            else:
                continue
            t = max(t, 0.0)
            if t < t_wall - 1e-9:
                t_wall, normal_axes = t, [ax]
            elif abs(t - t_wall) <= 1e-9:
                normal_axes.append(ax)
        if t_wall < t_best:
            t_best, kind = t_wall, "wall"
        q = p + d * t_best
        pts.append(q.copy())
        if kind == "ball":
            return Trace(pts, "ball", idx, q.copy(), None, bounces)
        if kind == "pocket":
            pk = table.pockets[idx]
            pts.append(pk.center.copy())
            return Trace(pts, "pocket", None, None, pk.id, bounces)
        if kind == "length":
            return Trace(pts, "length", bounces=bounces)
        if bounces >= max_bounces:
            return Trace(pts, "bounces", bounces=bounces)
        for ax in normal_axes:
            d[ax] = -d[ax]
        remaining -= t_best
        bounces += 1
        p = q
    return Trace(pts, "bounces", bounces=bounces)


@dataclass
class ShotPrediction:
    aim: np.ndarray                 # unit vector, table units
    cue: Trace
    ghost: np.ndarray | None = None
    target: int | None = None       # index into the object-ball list
    object_path: Trace | None = None
    cue_after: Trace | None = None
    cut_angle_deg: float | None = None


def predict_shot(table: Table, cue_ball, aim_dir, object_balls, *, cue_bounces: int = 3,
                 object_bounces: int = 2, tangent_length: float | None = None) -> ShotPrediction:
    """Standard geometric model: straight cue path with mirror cushion bounces,
    ghost-ball contact, object ball along the line of centres, cue ball along the
    tangent line (stun shot)."""
    cue_ball = np.asarray(cue_ball, float)
    aim = np.asarray(aim_dir, float)
    aim = aim / max(np.linalg.norm(aim), EPS)
    objs = [np.asarray(b, float) for b in object_balls]
    cue = trace(table, cue_ball, aim, objs, max_bounces=cue_bounces)
    pred = ShotPrediction(aim, cue)
    if cue.end != "ball":
        return pred
    ghost = cue.ghost
    obj = objs[cue.hit]
    line = obj - ghost
    line /= max(np.linalg.norm(line), EPS)
    # cue direction at contact (after any bounces)
    seg = np.asarray(cue.points[-1]) - np.asarray(cue.points[-2])
    din = seg / max(np.linalg.norm(seg), EPS)
    others = [b for i, b in enumerate(objs) if i != cue.hit]
    pred.ghost = ghost
    pred.target = cue.hit
    pred.cut_angle_deg = float(np.degrees(np.arccos(np.clip(din @ line, -1, 1))))
    pred.object_path = trace(table, obj, line, others, max_bounces=object_bounces)
    tangent = din - (din @ line) * line
    tn = np.linalg.norm(tangent)
    if tn > 0.02:
        tl = tangent_length if tangent_length is not None else 0.3 * table.L
        pred.cue_after = trace(table, ghost, tangent / tn, others + [obj],
                               max_bounces=1, max_length=tl * tn)
    return pred


def polyline_length(points) -> float:
    p = np.asarray(points, float)
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()) if len(p) > 1 else 0.0


def table_from_quad(quad_px: np.ndarray, R_px: float | None = None) -> Table:
    """Build a Table from an image quad of the cushion nose (any order).

    Picks the long side as table x and keeps handedness.
    """
    q = order_quad(np.asarray(quad_px, float))
    side = [np.linalg.norm(q[(i + 1) % 4] - q[i]) for i in range(4)]
    if side[0] + side[2] < side[1] + side[3]:
        q = np.roll(q, -1, axis=0)  # start at TR so the first side is long
        side = side[1:] + side[:1]
    L = (side[0] + side[2]) / 2
    W = (side[1] + side[3]) / 2
    dst = np.array([[0, 0], [L, 0], [L, W], [0, W]], float)
    H = homography(dst, q)
    R = R_px if R_px else L / 45.0
    t = Table(H, L, W, R, corners_px=q)
    t.pockets = default_pockets(L, W, R)
    return t


def order_quad(q: np.ndarray) -> np.ndarray:
    """Order 4 points TL, TR, BR, BL (image, y down)."""
    c = q.mean(axis=0)
    ang = np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0])
    q = q[np.argsort(ang)]  # clockwise on screen starting from about -pi (left)
    # start at the point with the smallest x + y
    k = int(np.argmin(q[:, 0] + q[:, 1]))
    return np.roll(q, -k, axis=0)


def homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    A = []
    for (x, y), (u, v) in zip(src, dst):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y, -u])
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y, -v])
    _, _, vt = np.linalg.svd(np.asarray(A, float))
    H = vt[-1].reshape(3, 3)
    return H / H[2, 2]
