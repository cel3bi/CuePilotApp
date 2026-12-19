"""Build the real-game test set: screenshots of Classic Pool Game with the
answers taken from the game itself.

  python -m bench.make_classic_set --out bench/data/classic_v1 --per-config 60

For each sample: random ball layout, random aim (60% aimed into an object
ball at a random cut), screenshot, then the game's own physics (20x finer
time step than it renders) plays the shot to give the real paths.
"""
from __future__ import annotations

import argparse
import json
import math
import os

import cv2
import numpy as np

from .classic_pool import BALL_D, BORDER, GAME_H, GAME_W, ClassicPool

# drawn ball centre relative to the physics position (canvas units); measured
# from the sprite (alpha-opaque body circle fit)
SPRITE_OFF = np.array([-0.98, -0.13])

CONFIGS = [  # (viewport w, h, device pixel ratio)
    (1500, 825, 1.0),
    (1280, 704, 1.0),
    (1920, 1056, 1.0),
    (1500, 825, 1.25),
    (1200, 660, 1.5),
    (1000, 550, 2.0),
]


def to_px(st, pts):
    p = np.asarray(pts, float)
    return (np.asarray(st["offset"]) + p * np.asarray(st["scale"])) * st["dpr"] - 0.5


def _bounces(path: np.ndarray):
    """Indices where the path reverses x or y velocity."""
    d = np.diff(path, axis=0)
    idx = []
    for k in range(1, len(d)):
        if (np.sign(d[k, 0]) != np.sign(d[k - 1, 0]) and abs(d[k, 0]) > 1e-9 and abs(d[k - 1, 0]) > 1e-9) or \
           (np.sign(d[k, 1]) != np.sign(d[k - 1, 1]) and abs(d[k, 1]) > 1e-9 and abs(d[k - 1, 1]) > 1e-9):
            idx.append(k)
    return idx


def _contact(path: np.ndarray, obj: np.ndarray, start_idx: int):
    """Exact point on the (straight) last segment run where |p - obj| = BALL_D."""
    for k in range(start_idx, len(path) - 1):
        if np.linalg.norm(path[k + 1] - obj) < BALL_D:
            a, b = path[k], path[k + 1]
            d = b - a
            f = a - obj
            A, B, C = d @ d, 2 * f @ d, f @ f - BALL_D ** 2
            disc = max(B * B - 4 * A * C, 0)
            t = (-B - math.sqrt(disc)) / (2 * A) if A > 0 else 0
            return a + np.clip(t, 0, 1) * d, k
    return None, None


def analyse_paths(sim: dict, positions, as_played: bool = False):
    paths = [np.array(p, float) for p in sim["paths"]]
    w = sim["white"]
    white = paths[w]
    wpos = np.array(sim["whitePos"], float)  # white position per step (before the step's move)
    started = sim["started"]
    cand = [(s, i) for i, s in enumerate(started) if s is not None and i != w and positions[i][2] is not False]
    bounce_idx = _bounces(white)
    out = {"white_path": white, "bounces": [white[k] for k in bounce_idx]}
    if cand:
        step, i = min(cand)
        obj = np.array(positions[i][:2], float)
        # incoming straight run of the white just before contact; ideal contact on it at |p - obj| = BALL_D
        a = wpos[max(0, step - 6)]
        b = wpos[step]
        d = b - a
        d /= max(np.linalg.norm(d), 1e-9)
        f = a - obj
        bq = f @ d
        disc = bq * bq - (f @ f - BALL_D ** 2)
        if as_played:
            ghost = b  # where the game's own step registered the hit
        elif disc >= 0:
            ghost = a + (-bq - math.sqrt(disc)) * d
        else:
            ghost = b
        # the white's bounce points before the contact
        k_contact = int(np.argmin(np.linalg.norm(white - b, axis=1)))
        pre_bounces = [white[k] for k in bounce_idx if k < k_contact]
        op = paths[i]
        ob = _bounces(op)
        end = ob[0] if ob else len(op) - 1
        seg = op[: max(2, end + 1)]
        far = np.nonzero(np.linalg.norm(seg - seg[0], axis=1) > 3.0)[0]
        direction = (seg[far[0]] if len(far) else seg[-1]) - seg[0]
        out.update(first_hit=i, ghost=ghost, pre_bounces=pre_bounces, object_path=op,
                   object_dir=direction / max(np.linalg.norm(direction), 1e-9),
                   object_bounces=[op[b] for b in ob])
    else:
        out.update(first_hit=None, pre_bounces=[white[b] for b in bounce_idx])
    out["white_pocketed"] = sim["inhole"][w] is not None
    return out


def make(out_dir: str, per_config: int, seed: int, configs=CONFIGS, substeps: int = 20,
         power=(30.0, 30.0)) -> None:
    os.makedirs(out_dir, exist_ok=True)
    n = 0
    rng = np.random.default_rng(seed)
    for vw, vh, dpr in configs:
        g = ClassicPool(headless=True, viewport=(vw, vh), dpr=dpr)
        try:
            for _ in range(per_config):
                pos = g.random_layout(rng)
                white = np.array(pos[-1][:2])
                objs = [np.array(p[:2]) for p in pos[:-1] if p[2] is not False]
                if rng.random() < 0.6 and objs:
                    tgt = objs[int(rng.integers(len(objs)))]
                    v = tgt - white
                    dist = np.linalg.norm(v)
                    # aim within the contact cone (cut offset up to ~0.95 ball diameters)
                    half = math.asin(min(1.0, 0.95 * BALL_D / max(dist, BALL_D)))
                    rot = math.atan2(v[1], v[0]) + rng.uniform(-half, half)
                else:
                    rot = rng.uniform(-math.pi, math.pi)
                for _try in range(3):
                    g.set_layout(pos, rot)
                    img = g.screenshot()
                    st = g.state()
                    ok = all((not p[2] and not b["visible"]) or
                             (p[2] and b["visible"] and abs(b["x"] - p[0]) < 1e-6 and abs(b["y"] - p[1]) < 1e-6)
                             for p, b in zip(pos, st["balls"])) and abs(st["stick"]["rotation"] - rot) < 1e-9
                    if ok:
                        break
                    g.page.wait_for_timeout(300)
                else:
                    print("skipped a frame: game state did not settle")
                    continue
                pw = float(rng.uniform(*power))
                sim = g.simulate(power=pw, rotation=rot, substeps=substeps)
                an = analyse_paths(sim, pos, as_played=substeps == 1)
                name = f"{n:05d}"
                cv2.imwrite(os.path.join(out_dir, name + ".png"), img)
                vis = lambda pts: to_px(st, np.asarray(pts, float) + SPRITE_OFF).round(3).tolist()
                # drawn cushion nose in the table art (continuous canvas units)
                corners = [[57.5, 57.5], [1442.5, 57.5], [1442.5, 767.5], [57.5, 767.5]]
                balls = []
                for i, (p, col) in enumerate(zip(pos, sim["colors"])):
                    if p[2] is False:
                        continue
                    kind = {"white": "cue", "black": "eight"}.get(col, "solid")
                    balls.append({"kind": kind, "game_index": i, "center_px": vis(p[:2])})
                k = st["scale"][0] * st["dpr"]
                truth = {
                    "cue_path_px": vis(an["white_path"][:: max(1, len(an["white_path"]) // 400)]),
                    "first_hit": an["first_hit"],
                    "ghost_px": vis(an["ghost"]) if an.get("ghost") is not None else None,
                    "pre_bounces_px": [vis(b) for b in an["pre_bounces"]],
                    "object_dir": an["object_dir"].round(6).tolist() if an.get("object_dir") is not None else None,
                    "object_bounces_px": [vis(b) for b in an.get("object_bounces", [])][:3],
                    "object_path_px": vis(an["object_path"][:: max(1, len(an["object_path"]) // 300)])
                    if an.get("object_path") is not None else None,
                    "white_pocketed": an["white_pocketed"],
                }
                rec = {
                    "source": "classic-pool", "image": name + ".png", "width": img.shape[1], "height": img.shape[0],
                    "dpi_scale": dpr, "viewport": [vw, vh], "canvas_scale": st["scale"][0],
                    "physics": {"substeps": substeps, "power": round(pw, 2)},
                    "table": {"cushion_corners_px": to_px(st, corners).round(3).tolist(),
                              "physics_bounce_inset_px": 25 * k, "contact_distance_px": BALL_D * k},
                    "ball_radius_px": 18.5 * k,
                    "balls": balls,
                    "cue": {"stick": True, "guideline": False, "angle_px": rot},
                    "truth": truth,
                }
                with open(os.path.join(out_dir, name + ".json"), "w") as f:
                    json.dump(rec, f)
                n += 1
        finally:
            g.close()
        print(f"config {vw}x{vh}@{dpr}: done ({n} total)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="bench/data/classic_v1")
    ap.add_argument("--per-config", type=int, default=60)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--substeps", type=int, default=20, help="1 = the game's real frame step")
    ap.add_argument("--power", default="30,30", help="min,max shot power")
    ap.add_argument("--configs", default="", help="indexes into CONFIGS, e.g. 0,3")
    a = ap.parse_args()
    cf = [CONFIGS[int(i)] for i in a.configs.split(",")] if a.configs else CONFIGS
    make(a.out, a.per_config, a.seed, cf, a.substeps, tuple(float(v) for v in a.power.split(",")))


if __name__ == "__main__":
    main()
