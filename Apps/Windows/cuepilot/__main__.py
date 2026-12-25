"""CuePilot for Windows.

  python -m cuepilot                       control panel; finds the game by itself
  python -m cuepilot live [--window TITLE | --screen N | --region L,T,R,B | --pick] [options]
  python -m cuepilot windows
  python -m cuepilot analyze IMAGE... [--out DIR]
"""
from __future__ import annotations

import argparse
import json
import os
import sys


def _analyze(args) -> int:
    import cv2
    import numpy as np

    from .render import build_guidance, draw_debug
    from .vision import Analyzer

    os.makedirs(args.out, exist_ok=True)
    for path in args.images:
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            print(f"{path}: unreadable", file=sys.stderr)
            continue
        a = Analyzer()
        s = a.analyze(img)
        rec = {"image": path, "timings_ms": {k: round(v, 2) for k, v in s.timings.items()}}
        g = None
        if s.table is not None:
            t = s.table
            rec["cushion_quad"] = np.round(t.corners_px, 2).tolist()
            rec["ball_radius_px"] = round(a.R or 0, 2)
            rec["pockets"] = [{"id": p.id, "center_px": np.round(t.to_img(p.center), 1).tolist(),
                               "detected": p.detected} for p in t.pockets]
            rec["balls"] = [{"center": np.round(b.center, 2).tolist(), "r": round(b.radius, 2), "kind": b.kind}
                            for b in s.balls]
            if s.aim is not None and s.cue_ball is not None:
                rec["aim"] = {"angle_deg": round(float(np.degrees(s.aim.angle)), 3), "source": s.aim.source}
                objs = [b.center for i, b in enumerate(s.balls) if i != s.cue_index]
                g = build_guidance(t, s.aim.start(s.cue_ball.center), s.aim.angle, objs, a.R)
        print(json.dumps(rec))
        name = os.path.splitext(os.path.basename(path))[0] + "_cuepilot.png"
        cv2.imwrite(os.path.join(args.out, name), draw_debug(img, s, g))
    return 0


def main(argv=None) -> int:
    for out in (sys.stdout, sys.stderr):        # a plain console can't show every sign; don't stop over it
        if out is not None:
            out.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(prog="cuepilot")
    sub = ap.add_subparsers(dest="cmd")
    a = sub.add_parser("analyze", help="analyze screenshots and write debug images")
    a.add_argument("images", nargs="+")
    a.add_argument("--out", default="cuepilot_out")
    sub.add_parser("windows", help="list windows and screens")
    lv = sub.add_parser("live", help="run the overlay without the control panel")
    lv.add_argument("--window", help="part of the window title")
    lv.add_argument("--screen", type=int, help="watch a whole screen, numbered from 1")
    lv.add_argument("--region", help="watch a box: left,top,right,bottom in screen px")
    lv.add_argument("--side", choices=("open", "solids", "stripes", "any"), default="open")
    lv.add_argument("--banks", action="store_true", help="suggest one-rail banks too")
    lv.add_argument("--no-lines", action="store_true", help="don't draw the shot being aimed")
    lv.add_argument("--no-best", action="store_true", help="don't suggest a shot")
    lv.add_argument("--hwnd", type=lambda s: int(s, 0))
    lv.add_argument("--pick", action="store_true", help="pick the window under the cursor after 3 s")
    lv.add_argument("--always", action="store_true", help="draw even when the game is not the foreground window")
    lv.add_argument("--cue-bounces", type=int, default=3)
    lv.add_argument("--object-bounces", type=int, default=2)
    lv.add_argument("--thickness", type=int, default=0, help="line width in px (0: by ball size)")
    lv.add_argument("--no-cursor", action="store_true", help="never drive the aim from the mouse")
    lv.add_argument("--stats", help="write per-frame timing stats (jsonl) here")
    lv.add_argument("--seconds", type=float, default=0, help="stop after N seconds")
    lv.add_argument("--marks", action="store_true", help="debug: cross-hairs on every detected ball centre")
    lv.add_argument("--no-learn", action="store_true", help="do not learn bounce/contact from your shots")
    args = ap.parse_args(argv)
    if args.cmd == "analyze":
        return _analyze(args)
    from . import winapi
    winapi.enable_per_monitor_dpi()
    winapi.stay_responsive()
    if args.cmd == "windows":
        for i, (_, rect, dpi) in enumerate(winapi.monitors(), 1):
            print(f"screen {i}    {rect}  {dpi * 100 // 96}%")
        for hwnd, title, rect in winapi.list_windows():
            print(f"0x{hwnd:08X}  {rect}  {title}")
        return 0
    if args.cmd is None:
        if sys.stdout is None:                  # started without a console
            from .panel import SETTINGS
            os.makedirs(os.path.dirname(SETTINGS), exist_ok=True)
            sys.stdout = sys.stderr = open(os.path.join(os.path.dirname(SETTINGS), "log.txt"), "w", encoding="utf-8", buffering=1)
        from .panel import Panel
        Panel().run()
        return 0
    from .app import run_live
    return run_live(args)


if __name__ == "__main__":
    raise SystemExit(main())
