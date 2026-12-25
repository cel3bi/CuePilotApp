"""One line per test set, for one detector.

  python -m bench.board [--limit 60] [--rules | --userscript] [--jobs 4] [set ...]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

import cv2

from . import evaluate as ev

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
SETS = ["classic_v1", "phone8_v1", "synth_v1"] + [f"games/{g}" for g in
        ("billard3d", "classic8", "divewind", "eightballplay", "pipy", "snooker2019", "tailuge")]


HEAD = (f"{'set':20}{'n':>4} {'table':>6} {'corner px':>10} {'balls':>6} {'extra':>6} {'kind':>6} {'cue':>6} {'aim':>6} "
        f"{'deg med':>8} {'p95':>7} {'1st ball':>8} {'direct':>7} {'pot':>6} {'ball px':>8} {'ms':>5}")


def one(name, limit, rules, userscript):
    cv2.setNumThreads(2)
    if rules:
        ev.MODEL = False
    run = ev.run_userscript if userscript else ev.run_cuepilot
    files = sorted(glob.glob(os.path.join(HERE, name, "*.json")))
    if not files:
        raise SystemExit(f"no frames in bench/data/{name}")
    rows = []
    for f in files[: limit] if limit else files:
        with open(f) as h:
            lab = json.load(h)
        if "balls" not in lab or "truth" not in lab:
            continue
        r = ev.score(lab, run(cv2.imread(os.path.join(HERE, name, lab["image"]))))
        t = lab["truth"] or {}
        # was the first contact straight on, with no cushion before it?
        r["direct"] = not (t["pre_bounces_px"] if "pre_bounces_px" in t else (t.get("cue_path_px") or [])[1:-1])
        rows.append(r)
    return name, rows


def line(name, rows):
    s = ev.summarize(rows)
    p = lambda k: "-" if s[k] is None else f"{100 * s[k]:.1f}"
    q = lambda k, w, d=2: "-" if s[k] is None else f"{s[k][w]:.{d}f}"
    d = [bool(r.get("hit_same")) for r in rows if r.get("aim_present") and r["direct"]]
    print(f"{name:20}{s['frames']:>4} {p('table_found'):>6} {q('cushion_px', 'median', 1):>10} {p('ball_recall'):>6} "
          f"{100 - 100 * s['ball_precision']:>6.1f} {p('kind_ok'):>6} {p('cue_ball_ok'):>6} {p('aim_found'):>6} {q('aim_deg', 'median', 3):>8} "
          f"{q('aim_deg', 'p95'):>7} {p('first_ball_all'):>8} {100 * sum(d) / max(1, len(d)):>7.1f} {p('pot_correct'):>6} "
          f"{q('ball_center_px', 'median'):>8} {q('ms_per_frame', 'median', 0):>5}", flush=True)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sets", nargs="*", default=SETS)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--rules", action="store_true", help="the hand-written detector instead of the model")
    ap.add_argument("--userscript", action="store_true", help="the browser script's engine")
    ap.add_argument("--learn", action="store_true", help="keep what earlier frames taught about a game's raised stick")
    ap.add_argument("--jobs", type=int, default=4, help="sets scored at once; use 1 for honest timings")
    ap.add_argument("--out", help="write every frame's scores to this JSON file")
    a = ap.parse_args()
    if a.learn:
        os.environ["CUEPILOT_LEARN"] = "1"
    out = {}
    print(HEAD, flush=True)
    with ProcessPoolExecutor(a.jobs) as pool:
        for f in as_completed([pool.submit(one, n, a.limit, a.rules, a.userscript) for n in a.sets]):
            name, rows = f.result()
            if rows:
                out[name] = {"summary": line(name, rows), "rows": rows}
    if a.out:
        with open(a.out, "w") as h:
            json.dump(out, h)


if __name__ == "__main__":
    main()
