"""Would the ball drop? CuePilot's pockets against each game's own rule.

  python -m bench.pots [--limit 20] [--userscript] [set ...]

For every frame, straight shots are sent at every pocket from random spots,
some down the middle and some off to the side. The game's own geometry says
which ones drop without touching a cushion first; CuePilot says so from the
picture alone.

"suggested" plays CuePilot's best three pots on every frame: aimed exactly as
drawn, from where the balls really are, do they drop?
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess

import cv2
import numpy as np

from cuepilot.advisor import find_shots
from cuepilot.geometry import trace

from . import evaluate as ev

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
SETS = ["phone8_v1", "synth_v1"] + [f"games/{g}" for g in ("classic8", "divewind", "eightballplay", "pipy", "snooker2019", "tailuge")]
SHOTS = 240
EASY = 0.25            # degrees of aim to spare


def shots(rng, box, R, n=SHOTS):
    """Starts and directions in nose coordinates, aimed at the six openings."""
    L, W = box
    P, U, off = [], [], []
    while len(P) < n:
        x, y = rng.integers(0, 3), rng.integers(0, 2)
        goal = np.array([L * x / 2, W * y])
        inward = np.array([0.0 if x == 1 else 1.0 - x, 1.0 - 2 * y])
        inward /= np.hypot(*inward)
        p = rng.uniform((2 * R, 2 * R), (L - 2 * R, W - 2 * R))
        u = goal - p
        d = np.hypot(*u)
        if d < 6 * R or -(u @ inward) / d < np.cos(np.radians(55 if x == 1 else 42)):
            continue
        s = rng.uniform(-2.5, 2.5)
        u = u + s * R * np.array([-u[1], u[0]]) / d
        P.append(p)
        U.append(u / np.hypot(*u))
        off.append(s)
    return np.array(P), np.array(U), np.array(off)


def roll(P, U, R, drop, wall):
    """Walk each ball on until it drops or meets a cushion."""
    p, live, got = P.copy(), np.ones(len(P), bool), np.zeros(len(P), bool)
    for _ in range(6000):
        p[live] += 0.03 * R * U[live]
        d = live & drop(p)
        got |= d
        live &= ~d
        live &= ~wall(p)
        if not live.any():
            break
    return got


_node = None
DIVEWIND = r"""
global.window = global; window.BP = {qrand: () => [1, 0, 0, 0]};
const fs = require("fs"); (0, eval)(fs.readFileSync(process.argv[1], "utf8"));
const read = require("readline").createInterface({input: process.stdin});
read.on("line", (z) => {
  const a = JSON.parse(z), t = BP.makeTable(a.kind);
  const out = a.P.map((p, i) => {
    const s = new BP.Sim(t), b = s.add(1, p[0] * t.L - t.L / 2, p[1] * t.W - t.W / 2); let rail = false, pot = false;
    b.vx = 3 * a.U[i][0]; b.vy = 3 * a.U[i][1]; b.wx = -b.vy / s.R; b.wy = b.vx / s.R;
    const e = {hit() {}, cush() { rail = true; }, pot() { pot = true; }, off() {}};
    for (let k = 0; k < 8000 && !pot && s.moving(); k++) { s.step(1 / 2000, e); if (rail && Math.abs(b.x) < t.L / 2 - 2.5 * s.R && Math.abs(b.y) < t.W / 2 - 2.5 * s.R) break; }
    return pot;
  });
  console.log(JSON.stringify(out));
});
"""


def divewind(lab, P, U, L, W):
    global _node
    if _node is None:
        _node = subprocess.Popen(["node", "-e", DIVEWIND, os.path.join(HERE, "testbeds", "DiveWind_billiards", "js", "physics.js")],
                                 stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    kind, cloth = lab["variant"].split("-")[:2]
    _node.stdin.write(json.dumps({"kind": "snooker" if kind == "snooker" else cloth, "P": (P / (L, W)).tolist(), "U": U.tolist()}) + "\n")
    _node.stdin.flush()
    return np.array(json.loads(_node.stdout.readline()), bool)


def truth(name, lab, quad, P, U, L, W, R):
    """Which shots drop in the game itself."""
    d = lambda p, c: np.hypot(p[:, 0] - c[0], p[:, 1] - c[1])
    near = lambda p, m: ((p[:, 0] < m) | (p[:, 0] > L - m), (p[:, 1] < m) | (p[:, 1] > W - m))
    # past the cushion line and still going that way (a ball may start out resting on a cushion)
    off = lambda p, x0, y0, x1, y1: (((p[:, 0] < x0) & (U[:, 0] < 0)) | ((p[:, 0] > x1) & (U[:, 0] > 0)),
                                     ((p[:, 1] < y0) & (U[:, 1] < 0)) | ((p[:, 1] > y1) & (U[:, 1] > 0)))
    out = lambda p, m: off(p, m, m, L - m, W - m)
    if name.startswith(("phone8", "synth")):
        k = L / lab["table"]["length"]
        holes = [(np.array(q["center_table"]) * k, q["capture_radius"] * k) for q in lab["pockets"]]
        return roll(P, U, R, lambda p: np.any([d(p, c) < r for c, r in holes], 0), lambda p: np.logical_or(*out(p, R)))
    g = name.split("/")[1]
    if g == "divewind":
        return divewind(lab, P, U, L, W)
    if g == "tailuge":                              # round knuckles either side of each opening
        if lab["variant"] == "threecushion":
            return None
        c = [((x, y), 2.2 * R) for x in (-0.6 * R, L + 0.6 * R) for y in (-0.6 * R, W + 0.6 * R)] + [((L / 2, y), 1.8 * R) for y in (-2 * R, W + 2 * R)]
        k = [((x, y), 0.62 * R) for x in (3.2 * R, L - 3.2 * R) for y in (-0.62 * R, W + 0.62 * R)]
        k += [((x, y), 0.62 * R) for x in (-0.62 * R, L + 0.62 * R) for y in (3.2 * R, W - 3.2 * R)]
        k += [((L / 2 + s * 2.77 * R, y), 0.4 * R) for s in (-1, 1) for y in (-0.4 * R, W + 0.4 * R)]

        def wall(p):
            x, y = out(p, R)
            open_x = (p[:, 0] < 3.2 * R) | (p[:, 0] > L - 3.2 * R) | (np.abs(p[:, 0] - L / 2) < 2.77 * R)
            open_y = (p[:, 1] < 3.2 * R) | (p[:, 1] > W - 3.2 * R)
            return (y & ~open_x) | (x & ~open_y) | np.any([d(p, c0) < R + r for c0, r in k], 0)
        return roll(P, U, R, lambda p: np.any([d(p, c0) < r for c0, r in c], 0), wall)
    q = np.array(quad)
    k = L / np.hypot(*(q[1] - q[0]))
    holes = [((np.array(c[:2]) - q[0]) * k, c[2] * k) for c in lab["table"]["pockets_px"]]
    drop = lambda p: np.any([d(p, c) < r for c, r in holes], 0)
    if g == "pipy":
        free = lambda p: np.any([d(p, c) < r * 53.5 / 27 for c, r in holes], 0)
        return roll(P, U, R, drop, lambda p: np.logical_or(*out(p, R)) & ~free(p))
    if g == "eightballplay":
        h = holes[0][1]

        def wall(p):
            x, y = out(p, R)
            return (x & ~near(p, 0.92 * h)[1]) | (y & ~near(p, 0.92 * h)[0] & (np.abs(p[:, 0] - L / 2) >= 1.12 * h))
        return roll(P, U, R, drop, wall)
    b = (np.array(lab["table"]["bounce_corners_px"]) - q[0]) * k      # these two turn balls at a rectangle of their own
    (x0, y0), (x1, y1) = b.min(0), b.max(0)
    return roll(P, U, R, drop, lambda p: np.logical_or(*off(p, x0, y0, x1, y1)))


def one(name, lab, pred, rng):
    """(drops in the game, drops for CuePilot, how far off the middle in R, does each suggested pot drop), or None."""
    table = pred.table
    q = np.array(lab["table"]["cushion_corners_px"], float)
    L, W = np.hypot(*(q[1] - q[0])), np.hypot(*(q[2] - q[1]))
    if L < W:
        q = np.roll(q, -1, 0)
        L, W = W, L
    R = lab["ball_radius_px"] if "ball_radius_px" in lab else lab["table"]["ball_radius"] * lab["table"].get("scale_px", 1)
    H = cv2.getPerspectiveTransform(np.float32([(0, 0), (L, 0), (L, W), (0, W)]), np.float32(q))
    img = lambda p: cv2.perspectiveTransform(np.float64(p)[None], H)[0]
    P, U, off = shots(rng, (L, W), R)
    real = truth(name, lab, q, P, U, L, W, R)
    if real is None:
        return None
    if table is None:
        return real, np.zeros(len(P), bool), off, np.zeros((0, 3))
    ok = []
    balls = cv2.perspectiveTransform(np.float64([b["center_px"] for b in lab["balls"]])[None], np.linalg.inv(H))[0]
    white = next((i for i, b in enumerate(lab["balls"]) if b["kind"] == "cue"), None)
    if white is not None and pred.cue is not None:
        c = table.to_table(np.asarray(pred.balls[pred.cue], float))
        objs = [table.to_table(np.asarray(b, float)) for i, b in enumerate(pred.balls) if i != pred.cue]
        for place, s in enumerate(find_shots(table, c, objs, range(len(objs)), banks=False)[:3]):
            e = table.to_img(np.array([c, c + 5 * R * np.array([np.cos(s.angle), np.sin(s.angle)])]))
            e = cv2.perspectiveTransform(np.float64(e)[None], np.linalg.inv(H))[0]
            u = (e[1] - e[0]) / np.hypot(*(e[1] - e[0]))
            f = balls - balls[white]
            t, side = f @ u, np.abs(f @ np.array([-u[1], u[0]]))
            t = np.where((side < 1.96 * R) & (t > 0), t - np.sqrt(np.maximum(4 * R * R - side ** 2, 0)), np.inf)
            t[white] = np.inf
            k = int(np.argmin(t))
            want = int(np.argmin(np.hypot(*(np.float64([b["center_px"] for b in lab["balls"]]) - table.to_img(objs[s.target])).T)))
            if k != want:
                ok.append((s.margin, False, place))
                continue
            v = balls[k] - (balls[white] + t[k] * u)
            if not np.isfinite(v).all() or not v.any():
                continue
            ok.append((s.margin, bool(truth(name, lab, q, balls[k][None], (v / np.hypot(*v))[None], L, W, R)[0]), place))
    a, b = table.to_table(img(P)), table.to_table(img(P + 5 * R * U))
    return real, np.array([trace(table, s, e - s, (), max_bounces=0).end == "pocket" for s, e in zip(a, b)]), off, np.array(ok, float).reshape(-1, 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sets", nargs="*", default=SETS)
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--userscript", action="store_true")
    a = ap.parse_args()
    run = ev.run_userscript if a.userscript else ev.run_cuepilot
    print(f"{'set':22}{'frames':>7}{'agree':>8}{'found':>8}{'false':>8}   middle ones found".ljust(85) + "best shot drops".ljust(18) + "top three".ljust(18) + f"with {EASY}+ deg to spare")
    for name in a.sets:
        rng, T = np.random.default_rng(3), []
        files = sorted(glob.glob(os.path.join(HERE, name, "*.json")))
        for f in files[:: max(1, len(files) // a.limit)][: a.limit]:
            with open(f) as h:
                lab = json.load(h)
            r = one(name, lab, run(cv2.imread(os.path.join(HERE, name, lab["image"]))), rng)
            if r is not None:
                T.append(r)
        t, p, s, ok = (np.concatenate(v) for v in zip(*T))
        mid = t & (np.abs(s) < 0.4)
        easy, best = ok[ok[:, 0] >= EASY, 1], ok[ok[:, 2] == 0, 1]
        print(f"{name:22}{len(T):>7}{100 * np.mean(t == p):>7.1f}%{100 * np.mean(p[t]):>7.1f}%{100 * np.mean(~t[p]) if p.any() else 0:>7.1f}%"
              + f"   {100 * np.mean(p[mid]):.1f}% of {mid.sum()}".ljust(32)
              + (f"{100 * best.mean():.1f}% of {len(best)}" if len(best) else "none").ljust(18)
              + (f"{100 * np.mean(ok[:, 1]):.1f}% of {len(ok)}" if len(ok) else "none").ljust(18)
              + (f"{100 * easy.mean():.1f}% of {len(easy)}" if len(easy) else "none"), flush=True)


if __name__ == "__main__":
    main()
