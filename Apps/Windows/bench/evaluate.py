"""Score CuePilot (or the legacy Swift detector) against a labelled set.

  python -m bench.evaluate bench/data/classic_v1 [--legacy legacy.jsonl] [--out report.json]

Works with both label formats in bench/data: the synthetic set (exact
geometric answers) and the real-game set (answers from the game's physics).
Line metrics:
  aim_deg       error of the aim direction
  ghost_px      predicted ghost ball vs where the cue ball really touched
  object_deg    predicted object-ball direction vs the real one
  bounce_px     first cushion bounce point (cue ball, when it hits a rail first)
  bounce_deg    direction after that bounce
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import time

import cv2
import numpy as np

from cuepilot.geometry import table_from_quad
from cuepilot.render import build_guidance
from cuepilot.vision import Analyzer


PROFILE = None


def _ang(a, b) -> float:
    return abs(math.degrees(math.atan2(math.sin(a - b), math.cos(a - b))))


def _dir_err(u, v) -> float:
    return _ang(math.atan2(u[1], u[0]), math.atan2(v[1], v[0]))


def _match(pred: np.ndarray, truth: np.ndarray, tol: float):
    """Greedy nearest matching. Returns list of (pred_i, truth_j, dist)."""
    if len(pred) == 0 or len(truth) == 0:
        return []
    d = np.linalg.norm(pred[:, None, :] - truth[None, :, :], axis=2)
    pairs = []
    used_p, used_t = set(), set()
    for flat in np.argsort(d, axis=None):
        i, j = np.unravel_index(flat, d.shape)
        if d[i, j] > tol:
            break
        if i in used_p or j in used_t:
            continue
        used_p.add(i)
        used_t.add(j)
        pairs.append((int(i), int(j), float(d[i, j])))
    return pairs


class Pred:
    """Normalised detector output."""

    def __init__(self, quad=None, balls=(), cue=None, aim=None, R=None, ms=0.0, table=None, kinds=None, start=None):
        self.kinds = kinds
        self.start = start      # where the lines start, if not at the measured cue ball
        self.quad = quad
        self.balls = np.array(balls, float).reshape(-1, 2)
        self.cue = cue          # index into balls
        self.aim = aim          # radians
        self.R = R
        self.ms = ms
        self.table = table


MODEL = "auto"


_an = None


def run_cuepilot(img) -> Pred:
    global _an
    _an = _an or Analyzer(MODEL)
    _an.reset()                     # every frame is judged on its own
    if not os.environ.get("CUEPILOT_LEARN"):
        _an.leans, _an.tilt, _an.offs, _an.centred = [], 0.0, [], False
    t = time.perf_counter()
    s = _an.analyze(img)
    ms = (time.perf_counter() - t) * 1000
    if s.table is None:
        return Pred(ms=ms)
    return Pred(s.table.corners_px, [b.center for b in s.balls], s.cue_index,
                s.aim.angle if s.aim else None, _an.R, ms, s.table, [b.kind for b in s.balls],
                s.aim.start(s.cue_ball.center) if s.aim else None)


_us = None


def run_userscript(img) -> Pred:
    """The browser script's engine on the same frame; its lines are checked
    separately (Apps/Userscript/test/shots.mjs)."""
    global _us
    if _us is None:
        from .userscript import Engine
        _us = Engine()
    r = _us(img)
    if not r["table"]:
        return Pred(ms=r["ms"])
    t = table_from_quad(np.array(r["table"], float), r["R"])
    for k, p in zip(t.pockets, r["pockets"]):
        k.center, k.tip, k.hole = np.array(p["t"], float), p["tip"], p["hole"]
    return Pred(t.corners_px, [b["c"] for b in r["balls"]], r["cue"] if r["cue"] >= 0 else None,
                r["aim"]["angle"] if r["aim"] else None, r["R"], r["ms"], t, [b["raw"] for b in r["balls"]],
                r["aim"].get("start") if r["aim"] else None)


def legacy_pred(rec: dict) -> Pred:
    t = rec.get("table") or {}
    quad = t.get("corners") if isinstance(t, dict) else None
    balls = [b["center"] for b in rec.get("balls", [])]
    cue = next((i for i, b in enumerate(rec.get("balls", [])) if b.get("kind") == "cue"), None)
    cl = rec.get("cue_line")
    aim = cl.get("angle_radians") if cl else None
    R = float(np.median([b["radius"] for b in rec["balls"]])) if rec.get("balls") else None
    table = None
    if quad is not None and len(quad) == 4:
        try:
            table = table_from_quad(np.array(quad, float), R)
        except Exception:
            table = None
    return Pred(np.array(quad, float) if quad else None, balls, cue, aim, R, rec.get("elapsed_ms_median", rec.get("elapsed_ms", 0.0)), table)


def score(lab: dict, p: Pred) -> dict:
    r = {"image": lab["image"], "ms": p.ms}
    tq = np.array(lab["table"]["cushion_corners_px"], float)
    R_true = lab.get("ball_radius_px") or 15
    r["table_found"] = p.quad is not None
    if p.quad is not None:
        pq = np.array(p.quad, float)
        r["cushion_px"] = float(max(np.min(np.linalg.norm(pq - c, axis=1)) for c in tq))
    tb = np.array([b["center_px"] for b in lab["balls"]], float).reshape(-1, 2)
    pairs = _match(p.balls, tb, R_true)
    r["balls_true"] = len(tb)
    r["balls_pred"] = len(p.balls)
    r["balls_matched"] = len(pairs)
    r["center_px"] = [d for _, _, d in pairs]
    kinds = [b["kind"] for b in lab["balls"]]
    t_cue = kinds.index("cue") if "cue" in kinds else None
    pmap = {i: j for i, j, _ in pairs}
    if p.kinds is not None:
        r["kind_ok"] = sum(p.kinds[i] == kinds[j] for i, j, _ in pairs)
    r["cue_ok"] = p.cue is None if t_cue is None else p.cue is not None and pmap.get(p.cue) == t_cue
    cue_lab = lab.get("cue")
    if not cue_lab or t_cue is None:
        return r
    t_aim = cue_lab.get("angle_px")
    r["aim_present"] = True
    if p.aim is None or not r["cue_ok"]:
        r["aim_found"] = False
        return r
    r["aim_found"] = True
    r["aim_deg"] = _ang(p.aim, t_aim)
    if p.table is None:
        return r
    # line prediction from detections
    objs = [b for i, b in enumerate(p.balls) if i != p.cue]
    obj_idx = [i for i in range(len(p.balls)) if i != p.cue]
    if PROFILE is not None:
        from cuepilot.calibrate import apply_profile
        apply_profile(p.table, PROFILE)
    g = build_guidance(p.table, p.balls[p.cue] if p.start is None else p.start, p.aim, objs, p.R or R_true)
    pr = g.prediction
    t = lab["truth"]
    # which truth ball is hit first
    t_hit = None
    if lab.get("source") == "classic-pool":
        if t.get("first_hit") is not None:
            t_hit = next(k for k, b in enumerate(lab["balls"]) if b.get("game_index") == t["first_hit"])
    else:
        fh = t.get("first_hit")
        if fh is not None:
            t_hit = next((k for k, b in enumerate(lab["balls"]) if b.get("number") == fh and b["kind"] != "cue"), None)
    pred_hit = obj_idx[pr.target] if pr.target is not None else None
    pred_hit_t = pmap.get(pred_hit) if pred_hit is not None else None
    r["hit_true"] = t_hit is not None
    r["hit_same"] = (t_hit == pred_hit_t) if (t_hit is not None or pred_hit_t is not None) else True
    to_px = lambda pts: p.table.to_img(np.asarray(pts, float))
    if t_hit is not None and pred_hit_t == t_hit and pr.ghost is not None and t.get("ghost_px") is not None:
        r["ghost_px"] = float(np.linalg.norm(to_px(pr.ghost) - np.array(t["ghost_px"])))
        od = to_px(pr.object_path.points[1]) - to_px(pr.object_path.points[0])
        if lab.get("source") == "classic-pool":
            tdir = np.array(t["object_dir"])
        else:
            op = np.array(t["object_path_px"], float)
            tdir = op[1] - op[0]
        # an object ball already against another ball has nowhere to go: its first direction says nothing
        if not t.get("object_blocked") and (lab.get("source") == "classic-pool" or np.linalg.norm(tdir) > 0.5 * R_true):
            r["object_deg"] = _dir_err(od, tdir)
    if "object_pocket" in t and t_hit is not None:
        got = pr.object_path.pocket if pr.object_path is not None and pred_hit_t == t_hit else None
        r["pot_true"], r["pot_pred"] = t["object_pocket"] is not None, got is not None
    # first cushion bounce of the cue ball before any contact
    tb_pts = None
    if lab.get("source") == "classic-pool":
        if t.get("pre_bounces_px"):
            tb_pts = (np.array(t["pre_bounces_px"][0]), np.array(t["cue_path_px"], float))
    else:
        cp = np.array(t.get("cue_path_px") or [], float)
        if len(cp) >= 3:
            tb_pts = (cp[1], cp)
    if tb_pts is not None and len(pr.cue.points) >= 3:
        bp_t, path = tb_pts
        bp_p = to_px(pr.cue.points[1])
        r["bounce_px"] = float(np.linalg.norm(bp_p - bp_t))
        # direction after the bounce
        nxt_p = to_px(pr.cue.points[2]) - bp_p
        after = path[np.linalg.norm(path - bp_t, axis=1).argmin():]
        # direction over the next ~4 ball radii, before anything else happens
        R_px = p.R or R_true
        far = np.nonzero(np.linalg.norm(after - after[0], axis=1) > 4 * R_px)[0]
        if len(far):
            r["bounce_deg"] = _dir_err(nxt_p, after[far[0]] - after[0])
    return r


def summarize(rows: list[dict]) -> dict:
    def arr(key):
        v = []
        for r in rows:
            x = r.get(key)
            if x is None:
                continue
            v.extend(x if isinstance(x, list) else [x])
        return np.array(v, float)

    def stats(key):
        a = arr(key)
        if len(a) == 0:
            return None
        return {"n": int(len(a)), "mean": round(float(a.mean()), 3), "median": round(float(np.median(a)), 3),
                "p95": round(float(np.percentile(a, 95)), 3), "max": round(float(a.max()), 3)}

    n = len(rows)
    bt = sum(r["balls_true"] for r in rows)
    bp = sum(r["balls_pred"] for r in rows)
    bm = sum(r["balls_matched"] for r in rows)
    aim_n = sum(1 for r in rows if r.get("aim_present"))
    hit_rows = [r for r in rows if "hit_same" in r]
    return {
        "frames": n,
        "table_found": round(sum(r["table_found"] for r in rows) / max(n, 1), 4),
        "cushion_px": stats("cushion_px"),
        "ball_recall": round(bm / max(bt, 1), 4),
        "ball_precision": round(bm / max(bp, 1), 4),
        "ball_center_px": stats("center_px"),
        "cue_ball_ok": round(sum(r["cue_ok"] for r in rows) / max(n, 1), 4),
        "aim_found": round(sum(1 for r in rows if r.get("aim_found")) / max(aim_n, 1), 4),
        "aim_deg": stats("aim_deg"),
        "first_hit_correct": round(sum(r["hit_same"] for r in hit_rows) / max(len(hit_rows), 1), 4) if hit_rows else None,
        "pot_correct": (lambda q: round(sum(r["pot_true"] == r["pot_pred"] for r in q) / len(q), 4) if q else None)([r for r in rows if "pot_true" in r]),
        "kind_ok": (lambda q: round(sum(r["kind_ok"] for r in q) / max(1, sum(r["balls_matched"] for r in q)), 4) if q else None)([r for r in rows if "kind_ok" in r]),
        "first_ball_all": (lambda q: round(sum(bool(r.get("hit_same")) for r in q) / len(q), 4) if q else None)([r for r in rows if r.get("aim_present")]),
        "ghost_px": stats("ghost_px"),
        "object_deg": stats("object_deg"),
        "bounce_px": stats("bounce_px"),
        "bounce_deg": stats("bounce_deg"),
        "ms_per_frame": stats("ms"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--legacy", help="JSONL from bench/legacy_swift/run_legacy.py")
    ap.add_argument("--out")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--worst", type=int, default=0, help="print the N worst frames by aim/ghost error")
    ap.add_argument("--rules", action="store_true", help="score the hand-written detector instead of the model")
    ap.add_argument("--userscript", action="store_true", help="score the browser script's engine (needs node)")
    ap.add_argument("--profile", help="apply a learned game profile (name in profiles.json)")
    a = ap.parse_args()
    global MODEL
    if a.rules:
        MODEL = False
    if a.profile:
        global PROFILE
        from cuepilot.calibrate import load_profiles
        PROFILE = load_profiles().get(a.profile)
        print("profile", a.profile, None if PROFILE is None else
              {"bounce_inset": PROFILE.value("bounce_inset", 1.0), "contact": PROFILE.value("contact", 2.0),
               "rebound": PROFILE.value("rebound", 1.0)})
    labels = sorted(glob.glob(os.path.join(a.dataset, "*.json")))
    if a.limit:
        labels = labels[: a.limit]
    legacy = {}
    if a.legacy:
        for line in open(a.legacy):
            rec = json.loads(line)
            legacy[os.path.basename(rec["image"])] = rec
    rows = []
    for lp in labels:
        lab = json.load(open(lp))
        if a.legacy:
            rec = legacy.get(lab["image"])
            if rec is None:
                continue
            p = legacy_pred(rec)
        else:
            img = cv2.imread(os.path.join(a.dataset, lab["image"]), cv2.IMREAD_COLOR)
            p = run_userscript(img) if a.userscript else run_cuepilot(img)
        rows.append(score(lab, p))
    summ = summarize(rows)
    print(json.dumps(summ, indent=1))
    if a.worst:
        key = lambda r: max(r.get("aim_deg", 0) * 50, r.get("ghost_px", 0), r.get("bounce_px", 0),
                            0 if r.get("aim_found", True) else 999, 0 if r["table_found"] else 1000)
        for r in sorted(rows, key=key, reverse=True)[: a.worst]:
            print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items() if k != "center_px"})
    if a.out:
        with open(a.out, "w") as f:
            json.dump({"summary": summ, "rows": rows}, f)


if __name__ == "__main__":
    main()
