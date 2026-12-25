"""Every way of choosing what to watch, on a real game window.

  python -m bench.live_modes --pos=-1400,200 --size 1300,820

Opens Classic Pool Game and, for auto-find, window, whole screen and box,
compares where CuePilot says each ball and the aim are on the screen with the
game's own state. For screen and box it also checks that CuePilot's lines
don't show up in what it captures.
"""
from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np

from cuepilot import winapi
from cuepilot.capture import Target, find_game
from cuepilot.session import Options, Session

from .classic_pool import ClassicPool
from .live_test import monitor_for, render_widget_origin
from .make_classic_set import SPRITE_OFF


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pos", default="-1400,200")
    ap.add_argument("--size", default="1300,820")
    ap.add_argument("--layouts", type=int, default=3)
    a = ap.parse_args()
    winapi.enable_per_monitor_dpi()
    g = ClassicPool(headless=False, window_pos=tuple(map(int, a.pos.split(","))), window_size=tuple(map(int, a.size.split(","))))
    rng, out = np.random.default_rng(5), {}
    try:
        hwnd = next(h for h in iter(lambda: (time.sleep(0.1), winapi.find_window("Classic Pool Game"))[1], 0) if h)
        time.sleep(1)
        g.set_layout(g.random_layout(rng, 8), 0.4)
        time.sleep(0.3)
        t0 = time.perf_counter()
        found = find_game()
        out["find"] = {"right": found is not None and found.hwnd == hwnd, "s": round(time.perf_counter() - t0, 2)}
        fb = winapi.frame_bounds(hwnd)
        n = monitor_for(fb)[0]
        for name, target in (("window", Target.window(hwnd)), ("screen", Target.screen(n)),
                             ("box", Target.region(fb[0] + 5, fb[1] + 40, fb[2] - 5, fb[3] - 5))):
            s = Session(target, Options(always=True, learn=False, cursor=False), seconds=60)
            s.start()
            balls, aims, seen, lines, delay = [], [], 0, 0, []
            t0 = time.perf_counter()
            while (s.latest is None or s.latest.scene is None) and time.perf_counter() - t0 < 20:      # first look at the table
                time.sleep(0.05)
            for _ in range(a.layouts):
                layout, ang = g.random_layout(rng, int(rng.integers(4, 12))), float(rng.uniform(-math.pi, math.pi))
                g.set_layout(layout, ang)
                time.sleep(1.5)
                p, st = s.latest, g.state()
                if p is None or p.scene is None or p.scene.table is None:
                    continue
                seen += 1
                vp, origin = render_widget_origin(hwnd), np.array(target.bounds()[:2], float)
                scr = lambda q: np.array(vp[:2], float) + (np.array(st["canvas"][:2]) + (np.asarray(q) + SPRITE_OFF) * np.asarray(st["scale"])) * st["dpr"] - 0.5
                have = np.array([b.center + origin for b in p.scene.balls])
                balls += [float(np.hypot(*(have - scr(q[:2])).T).min()) for q in layout if q[2] is not False]
                if p.scene.aim is not None:
                    d = p.scene.aim.angle - st["stick"]["rotation"]
                    aims.append(abs(math.degrees(math.atan2(math.sin(d), math.cos(d)))))
                delay.append((p.t_done - p.t_capture) * 1000)
                f = s.cap.latest if hasattr(s, "cap") else None
                if f is not None and not target.hwnd:                      # our green isn't in this game
                    x0, y0 = (np.array(fb[:2]) - origin).astype(int).clip(0)
                    im = f.image[y0:y0 + fb[3] - fb[1], x0:x0 + fb[2] - fb[0]].astype(int)
                    lines += int(((im[..., 1] - im[..., 2] > 150) & (im[..., 1] - im[..., 0] > 80)).sum())
            s.quit = True
            s.join(5)
            b = np.array(balls)
            out[name] = {"seen": f"{seen}/{a.layouts}", "ball_px": [round(float(np.median(b)), 2), round(float(b.max()), 2)] if len(b) else None,
                         "aim_deg": [round(float(np.median(aims)), 3), round(float(max(aims)), 3)] if aims else None,
                         "read_ms": round(float(np.median(delay)), 1) if delay else None, "own_lines_px": lines, "error": s.status.error}
    finally:
        g.close()
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
