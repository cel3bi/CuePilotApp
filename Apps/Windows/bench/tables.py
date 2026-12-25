"""Turn bench.board --out files into the Markdown tables in ACCURACY.md.

  python -m bench.tables results.json [more.json ...]            one table, a row per test set
  python -m bench.tables --before old.json --after new.json      side by side
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np

NAMES = {"classic_v1": "Classic Pool Game", "classic_played": "Classic Pool Game, as played", "phone8_v1": "Phone style (simulated)",
         "synth_v1": "Random tables (drawn)", "games/billard3d": "billard3d (3D view)", "games/classic8": "Classic 8-ball, small windows",
         "games/divewind": "DiveWind", "games/eightballplay": "eightballplay", "games/pipy": "PipyGames", "games/snooker2019": "snooker2019",
         "games/tailuge": "tailuge (3D)"}


def load(files):
    out = {}
    for f in files or []:
        with open(f) as h:
            out.update(json.load(h))
    return out


def cells(q):
    s = q["summary"]
    pct = lambda k: "–" if s.get(k) is None else f"{100 * s[k]:.1f}%".replace("100.0%", "100%")
    num = lambda k, d: "–" if not s.get(k) or not s[k]["n"] else f"{s[k]['median']:.{d}f} / {s[k]['p95']:.{d}f}"
    a = [r["aim_deg"] for r in q["rows"] if r.get("aim_deg") is not None]
    return {"Frames": str(s["frames"]), "Table": pct("table_found"), "Cushion line, px": num("cushion_px", 1), "Balls": pct("ball_recall"),
            "False balls": f"{100 - 100 * s['ball_precision']:.1f}%", "Ball centre, px": num("ball_center_px", 2), "Cue ball": pct("cue_ball_ok"),
            "Aim found": pct("aim_found"), "Aim, degrees": num("aim_deg", 3), "Aim within 0.1°": f"{100 * np.mean(np.array(a) < 0.1):.0f}%" if a else "–",
            "First ball right": pct("first_ball_all"), "Ghost ball, px": num("ghost_px", 1), "Object ball, degrees": num("object_deg", 1)}


def table(head, rows):
    print("| " + " | ".join(head) + " |\n|" + " --- |" * len(head))
    for r in rows:
        print("| " + " | ".join(r) + " |")
    print()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*")
    ap.add_argument("--before", nargs="+")
    ap.add_argument("--after", nargs="+")
    a = ap.parse_args()
    if a.files:
        d = {k: cells(v) for k, v in load(a.files).items()}
        d = {k: d[k] for k in NAMES if k in d}
        for part in (("Frames", "Table", "Cushion line, px", "Balls", "False balls", "Ball centre, px", "Cue ball"),
                     ("Aim found", "Aim, degrees", "Aim within 0.1°", "First ball right", "Ghost ball, px", "Object ball, degrees")):
            table(("Set",) + part, [[NAMES[k]] + [v[p] for p in part] for k, v in d.items()])
    if a.before:
        b, c = load(a.before), load(a.after)
        part = ("Table", "Balls", "Cue ball", "Aim found", "Aim within 0.1°", "First ball right")
        table(("Set",) + part, [[NAMES[k]] + [f"{cells(b[k])[p]} → {cells(c[k])[p]}" for p in part] for k in NAMES if k in b and k in c])
