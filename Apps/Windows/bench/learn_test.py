"""Live learning test: play real shots in Classic Pool Game while CuePilot
watches, then report what it learned about the game's physics.

  python -m bench.learn_test --shots 30

The game's own values (from its source) are: cushion bounce 25 units from
the rail line, ball contact at 38 units, drawn ball radius ~18.5 units, so
CuePilot should converge near bounce_inset ~1.33 R and contact ~2.05 R.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time

import numpy as np

from cuepilot import winapi
from cuepilot.calibrate import PROFILE_PATH

from .classic_pool import ClassicPool

winapi.enable_per_monitor_dpi()
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEY = "Classic Pool Game"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pos", default="2660,200")
    ap.add_argument("--size", default="1500,900")
    ap.add_argument("--shots", type=int, default=30)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--keep-profile", action="store_true", help="add to an existing profile instead of starting fresh")
    a = ap.parse_args()
    if not a.keep_profile and os.path.exists(PROFILE_PATH):
        prof = json.load(open(PROFILE_PATH, encoding="utf-8"))
        prof.pop(KEY, None)
        json.dump(prof, open(PROFILE_PATH, "w", encoding="utf-8"))
    pos = tuple(int(v) for v in a.pos.split(","))
    size = tuple(int(v) for v in a.size.split(","))
    g = ClassicPool(headless=False, window_pos=pos, window_size=size)
    hwnd = None
    for _ in range(50):
        hwnd = winapi.find_window(KEY)
        if hwnd:
            break
        time.sleep(0.1)
    proc = subprocess.Popen([sys.executable, "-m", "cuepilot", "live", "--hwnd", str(hwnd), "--always"],
                            cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    rng = np.random.default_rng(a.seed)
    try:
        time.sleep(3.0)
        for k in range(a.shots):
            layout = g.random_layout(rng, int(rng.integers(2, 7)))
            g.set_layout(layout, 0.0, track_mouse=True)
            st = g.state()
            white = np.array(layout[-1][:2])
            objs = [np.array(p[:2]) for p in layout[:-1] if p[2] is not False]
            if k % 2 == 0 and objs:
                tgt = objs[int(rng.integers(len(objs)))]
                v = tgt - white
                half = math.asin(min(1.0, 0.8 * 38 / max(np.linalg.norm(v), 38)))
                ang = math.atan2(v[1], v[0]) + rng.uniform(-half, half)
            else:
                ang = rng.uniform(-math.pi, math.pi)
            m = white + 260 * np.array([math.cos(ang), math.sin(ang)])
            css = np.asarray(st["canvas"][:2]) + m * np.asarray(st["scale"])
            g.page.mouse.move(float(css[0]), float(css[1]))
            time.sleep(0.7)
            power = float(rng.uniform(10, 22))
            g.page.evaluate("(p) => { const s = Game.gameWorld.stick; s.trackMouse = false; s.shoot(p, s.rotation); }", power)
            t0 = time.time()
            time.sleep(0.3)
            while time.time() - t0 < 12 and g.page.evaluate("() => Game.gameWorld.ballsMoving()"):
                time.sleep(0.1)
            time.sleep(0.6)
            print(f"shot {k + 1}/{a.shots} power {power:.1f}")
    finally:
        proc.terminate()
        try:
            out, _ = proc.communicate(timeout=5)
        except Exception:
            proc.kill()
            out = ""
        g.close()
    learned = [l for l in (out or "").splitlines() if l.startswith("learned")]
    print("\n".join(learned[-5:]))
    prof = json.load(open(PROFILE_PATH, encoding="utf-8")).get(KEY, {})
    b, c = prof.get("bounce_inset", []), prof.get("contact", [])
    res = {"shots": a.shots, "bounce_obs": len(b), "contact_obs": len(c),
           "bounce_inset_R": float(np.median(b)) if b else None,
           "contact_R": float(np.median(c)) if c else None,
           "game_truth": {"bounce_inset_R": 24.5 / 18.5, "contact_R": 38 / 18.5}}
    print(json.dumps(res, indent=1))
    os.makedirs(os.path.join(ROOT, "bench", "data"), exist_ok=True)
    json.dump(res, open(os.path.join(ROOT, "bench", "data", "learn_results.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
