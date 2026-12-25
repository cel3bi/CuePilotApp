"""The browser script, running inside real game pages.

  python -m bench.live_userscript pipy divewind ... [--n 20]

Opens each local open-source game in Chromium with the built script injected
the way a script manager would, sets positions and aims, and compares what the
script says with the game's own state. Pictures of the page with the script's
lines on it go to bench/data/live_userscript/.
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import subprocess
import time

import cv2
import numpy as np

from cuepilot.geometry import table_from_quad

from .evaluate import Pred, score, summarize
from .games import common as c

HERE = os.path.dirname(os.path.abspath(__file__))
US = os.path.abspath(os.path.join(HERE, "..", "..", "Userscript"))
OUT = os.path.join(HERE, "data", "live_userscript")
STUB = """
(() => { const s = {}; window.GM_getValue = (k, d) => (k in s ? s[k] : d); window.GM_setValue = (k, v) => { s[k] = v; };
  window.GM_registerMenuCommand = () => {}; window.GM_addValueChangeListener = () => {};
  window.__cp = { n: 0, last: null, t: [] };
  addEventListener('cuepilot', (e) => { const p = window.__cp; p.n++; p.last = e.detail; p.t.push(performance.now()); if (p.t.length > 400) p.t.shift(); }); })();
"""
RECT = "() => { const r = document.querySelectorAll('canvas:not([data-cuepilot])'); let b = null, m = 0; for (const e of r) { const q = e.getBoundingClientRect(), a = q.width * q.height; if (a > m) { m = a; b = q; } } return b && [b.left, b.top, b.width, b.height]; }"


def to_pred(r, rect, dpr) -> Pred:
    if not r.get("table"):
        return Pred(ms=r.get("ms", 0))
    f = lambda p: (np.array(rect[:2]) + (np.asarray(p, float) + 0.5) * np.array([rect[2] / r["w"], rect[3] / r["h"]])) * dpr - 0.5
    k = rect[2] / r["w"] * dpr
    t = table_from_quad(np.array([f(p) for p in r["table"]]), r["R"] * k)
    for q, p in zip(t.pockets, r["pockets"]):
        z = k / t.px_per_unit((t.L / 2, t.W / 2)) if t.L else 1
        q.center, q.tip, q.hole = t.to_table(f(p["c"])), p["tip"] * z, p["hole"] * z
    return Pred(t.corners_px, [f(b["c"]) for b in r["balls"]], r["cue"] if r["cue"] >= 0 else None,
                r["aim"]["angle"] if r["aim"] else None, r["R"] * k, r["ms"], t, [b["raw"] for b in r["balls"]])


def run(name, n, seed, cfg):
    mod = importlib.import_module(f".games.{name}", __package__)
    cls = next(v for v in vars(mod).values() if isinstance(v, type) and issubclass(v, c.Bed) and v is not c.Bed)
    kw = cls.configs(cls)[0][3:]
    bed = cls(viewport=cfg[:2], dpr=cfg[2], **(kw[0] if kw else {}))
    rows, rng, late = [], np.random.default_rng(seed), 0
    os.makedirs(OUT, exist_ok=True)
    try:
        js, shot = bed.js, bed.shot
        js(STUB)
        bed.page.add_script_tag(path=os.path.join(US, "dist", "cuepilot.test.js"))
        bed.js("() => window.__cuepilot.toggle()")
        bed.page.wait_for_function("window.__cp.n > 1", timeout=120000)
        while len(rows) < n:
            setup, bed.js, bed.shot = [], lambda *k: setup.append(k) or js(*k), lambda: seen.append(len(setup)) or shot()
            seen = []
            s = bed.sample(rng)
            bed.js, bed.shot = js, shot
            if s is None:
                continue
            setup = setup[:seen[0]]
            for k in setup:                     # some games play the shot on the page itself: put the layout back
                js(*k)
            time.sleep(0.3)
            if c.stale(bed.shot(), s[1]):
                late += 1
                if late > 3 * n:
                    raise RuntimeError("the page does not draw what it was given")
                continue
            n0 = bed.js("() => window.__cp.n")
            bed.page.wait_for_function(f"window.__cp.n >= {n0 + 4}", timeout=120000)
            r = json.loads(bed.js("() => window.__cp.last"))
            lab = {"image": str(len(rows)), "source": name, **s[1]}
            rows.append(score(lab, to_pred(r, bed.js(RECT), bed.dpr)))
            if len(rows) <= 3:
                cv2.imwrite(os.path.join(OUT, f"{name}_{len(rows)}.png"), bed.shot())
        t = bed.js("() => window.__cp.t.slice(-60)")
        summ = summarize(rows)
        summ["per_second"] = round((len(t) - 1) * 1000 / max(t[-1] - t[0], 1), 1)
        summ["page_errors"], summ["late"] = bed.errors[:3], late
        return summ
    finally:
        bed.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("games", nargs="+")
    ap.add_argument("--n", type=int, default=15)
    ap.add_argument("--seed", type=int, default=77)
    ap.add_argument("--view", default="1280,720,1")
    a = ap.parse_args()
    subprocess.run(["node", os.path.join(US, "build.mjs"), "--test"], check=True)
    v = a.view.split(",")
    res = {}
    for g in a.games:
        t = time.time()
        res[g] = run(g, a.n, a.seed, (int(v[0]), int(v[1]), float(v[2])))
        s = res[g]
        print(g, f"{time.time() - t:.0f}s", {k: s[k] for k in ("table_found", "ball_recall", "ball_precision", "cue_ball_ok", "aim_found", "first_ball_all",
                                                             "kind_ok", "per_second", "late", "page_errors")}, "aim", s["aim_deg"], "ms", s["ms_per_frame"], flush=True)
    json.dump(res, open(os.path.join(OUT, "report.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
