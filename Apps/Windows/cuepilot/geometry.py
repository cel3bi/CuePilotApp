"""Table model and shot geometry.

Table space: x runs along the long cushion, y along the short one. The
cushion-nose rectangle is [0, L] x [0, W]; a ball centre is confined to
[R, L-R] x [R, W-R]. Units are close to image pixels for a top-down view.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

POCKET_IDS = ("tl", "tc", "tr", "br", "bc", "bl")
EPS = 1e-6
CLEAR = 0.65            # a ball drops if its centre passes this many radii clear of both cushion ends


@dataclass
class Pocket:
    id: str
    center: np.ndarray  # table units
    tip: float          # where the cushion ends: along the nose, from the corner or from the middle of the opening
    detected: bool = False
    hole: float = 0.0   # radius of the drawn hole


def tip_from_hole(hole: float, offset: float, R: float) -> float:
    """Where the cushion ends if the hole, centred `offset` outside the nose
    line, is what cuts it off."""
    return math.sqrt(max(hole * hole - offset * offset, (0.8 * R) ** 2))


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
    rebound: float | None = None          # speed kept into a cushion next to along it; None = 1, a mirror

    def __post_init__(self) -> None:
        self.Hinv = np.linalg.inv(self.H)

    def to_img(self, pts) -> np.ndarray:
        return apply_h(self.H, pts)

    def to_table(self, pts) -> np.ndarray:
        return apply_h(self.Hinv, pts)

    def jaws(self, pk: Pocket) -> tuple:
        """The two cushion ends either side of a pocket."""
        y = 0.0 if pk.id[0] == "t" else float(self.W)
        if pk.id[1] == "c":
            return (self.L / 2 - pk.tip, y), (self.L / 2 + pk.tip, y)
        x, a = (0.0, pk.tip) if pk.id[1] == "l" else (float(self.L), self.L - pk.tip)
        return (float(a), y), (x, float(pk.tip if y == 0 else y - pk.tip))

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
    corner_off = 0.45 * R
    side_off = 0.7 * R
    pos = {
        "tl": (-corner_off, -corner_off),
        "tc": (L / 2, -side_off),
        "tr": (L + corner_off, -corner_off),
        "br": (L + corner_off, W + corner_off),
        "bc": (L / 2, W + side_off),
        "bl": (-corner_off, W + corner_off),
    }
    out = []
    for k, v in pos.items():
        side = k[1] == "c"
        hole = (1.7 if side else 1.95) * R
        out.append(Pocket(k, np.array(v, float), tip_from_hole(hole, side_off if side else corner_off, R), False, hole))
    return out


# ---------------------------------------------------------------- ray math

def _ray_circle(px, py, dx, dy, cx, cy, r, slack: float = 0.0) -> float:
    """Smallest t with |p + t d - c| = r (entering), inf if none. A start
    inside the circle counts as t = 0 if it heads in by more than `slack`."""
    fx, fy = px - cx, py - cy
    b = fx * dx + fy * dy
    cc = fx * fx + fy * fy - r * r
    if cc <= 0:
        return 0.0 if b < -1e-9 - slack else math.inf
    q = b * b - cc
    if q < 0:
        return math.inf
    t = -b - math.sqrt(q)
    return t if t > EPS else math.inf


def _gate(px, py, dx, dy, a, b, clear: float) -> float:
    """t where the path goes out between cushion ends a and b with room to
    spare on both sides, inf if it doesn't."""
    u = dx * (a[1] - py) - dy * (a[0] - px)
    v = dx * (b[1] - py) - dy * (b[0] - px)
    if u * v >= 0 or min(abs(u), abs(v)) < clear:
        return math.inf
    ex, ey = b[0] - a[0], b[1] - a[1]
    t = ((a[0] - px) * ey - (a[1] - py) * ex) / (dx * ey - dy * ex)
    return t if t > EPS else math.inf


@dataclass
class Trace:
    points: list            # polyline, table units
    end: str                # "ball", "pocket", "length", "bounces"
    hit: int | None = None  # index into the obstacle list
    ghost: np.ndarray | None = None
    pocket: str | None = None
    bounces: int = 0
    heading: tuple = (0.0, 0.0)  # direction at the end


def trace(table: Table, start, direction, obstacles=(), max_bounces: int = 3,
          max_length: float | None = None) -> Trace:
    """Follow a ball centre from `start` along `direction`.

    obstacles: sequence of ball centres (table units) the moving ball can hit.
    Cushions turn the centre back at the lines R from the cushion nose, at a
    mirror angle unless the game's own rebound has been learned.
    """
    # plain floats: the advisor calls this hundreds of times per board
    L, W, R = float(table.L), float(table.W), float(table.R)
    inset = float(table.bounce_inset) if table.bounce_inset is not None else R
    contact = float(table.contact) if table.contact is not None else 2 * R
    keep = float(table.rebound) if table.rebound is not None else 1.0
    px, py = float(start[0]), float(start[1])
    dx, dy = float(direction[0]), float(direction[1])
    n = math.hypot(dx, dy)
    pts = [np.array([px, py])]
    if n < EPS:
        return Trace(pts, "length")
    dx, dy = dx / n, dy / n
    remaining = max_length if max_length is not None else 3.0 * L
    obs = [(float(o[0]), float(o[1])) for o in obstacles]
    gates = [table.jaws(k) for k in table.pockets]
    bounces = 0
    for _ in range(max_bounces + 2):
        t_best, kind, idx = remaining, "length", None
        for i, (cx, cy) in enumerate(obs):
            t = _ray_circle(px, py, dx, dy, cx, cy, contact, 0.01 * contact)     # balls may start out touching
            if t < t_best:
                t_best, kind, idx = t, "ball", i
        tx = max(0.0, ((L - inset if dx > 0 else inset) - px) / dx) if abs(dx) > EPS else math.inf
        ty = max(0.0, ((W - inset if dy > 0 else inset) - py) / dy) if abs(dy) > EPS else math.inf
        wall = min(tx, ty)
        if wall < t_best:
            t_best, kind = wall, "wall"
        for i, (a, b) in enumerate(gates):
            t = _gate(px, py, dx, dy, a, b, CLEAR * R)
            if t < wall + 2.5 * R and min(t, wall) <= t_best:         # no long slides along the cushion
                t_best, kind, idx = min(t, wall), "pocket", i
        px, py = px + dx * t_best, py + dy * t_best
        q = np.array([px, py])
        pts.append(q)
        if kind == "ball":
            return Trace(pts, "ball", idx, q.copy(), None, bounces, (dx, dy))
        if kind == "pocket":
            pk = table.pockets[idx]
            pts.append(np.asarray(pk.center, float).copy())
            return Trace(pts, "pocket", None, None, pk.id, bounces)
        if kind == "length":
            return Trace(pts, "length", bounces=bounces)
        if bounces >= max_bounces:
            return Trace(pts, "bounces", bounces=bounces)
        if tx <= ty + 1e-9:
            dx = -keep * dx
        if ty <= tx + 1e-9:
            dy = -keep * dy
        n = math.hypot(dx, dy)
        dx, dy = dx / n, dy / n
        remaining -= t_best
        bounces += 1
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
    din = np.array(cue.heading)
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
    if R_px:
        t.R = R_px / t.px_per_unit((L / 2, W / 2))  # differs from R_px on a tilted table
    t.pockets = default_pockets(L, W, t.R)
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
