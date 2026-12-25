"""Command-line entry points for the live overlay."""
from __future__ import annotations

import time

from . import winapi
from .capture import Target, find_game
from .session import Options, Session


def resolve(args) -> Target | None:
    """The target the command line asks for. None if it names none."""
    if args.hwnd:
        return Target.window(args.hwnd)
    if args.window:
        h = winapi.find_window(args.window)
        if not h:
            raise ValueError(f"no window matching {args.window!r}")
        return Target.window(h)
    if args.screen:
        return Target.screen(args.screen)
    if args.region:
        v = [int(x) for x in args.region.split(",")]
        if len(v) != 4:
            raise ValueError("--region needs left,top,right,bottom")
        return Target.region(*v)
    if args.pick:
        print("Hover the game window...")
        for n in (3, 2, 1):
            print(n)
            time.sleep(1)
        return Target.window(winapi.window_under_cursor())
    return None


def options(args) -> Options:
    return Options(side=args.side, lines=not args.no_lines, best=not args.no_best, banks=args.banks, always=args.always,
                   cursor=not args.no_cursor, learn=not args.no_learn, cue_bounces=args.cue_bounces,
                   object_bounces=args.object_bounces, thickness=args.thickness, marks=args.marks)


def run_live(args) -> int:
    try:
        target = resolve(args) or find_game()
    except (ValueError, FileNotFoundError) as e:
        print(e)
        return 2
    if target is None:
        print("no pool table on screen")
        return 2
    print(f"watching {target.name}")
    print("Ctrl+Alt+  1 open  2 solids  3 stripes  4 any  T aim for the ball under the mouse  B best shot  H hide  Q quit")
    s = Session(target, options(args), stats=args.stats, seconds=args.seconds)
    s.start()
    last = None
    while s.is_alive():
        s.join(1.0)
        st = s.status
        if st.error:
            print(st.error)
            st.error = None
        now = f"{st.head}  {st.line}  {st.foot}"
        if now != last:
            print(now)
            last = now
    return 0
