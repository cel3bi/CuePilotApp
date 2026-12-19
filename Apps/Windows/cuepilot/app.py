"""Live loop: capture thread -> analysis thread -> overlay at display rate."""
from __future__ import annotations

import json
import math
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np

from . import winapi
from .calibrate import ShotObserver, apply_profile, load_profiles, save_profiles
from .capture import WindowCapture
from .overlay import Overlay
from .render import build_guidance, draw_guidance
from .tracking import CursorAimLearner, SnapAngle
from .vision import Analyzer

MOD_ALT, MOD_CONTROL, MOD_NOREPEAT = 0x1, 0x2, 0x4000
HK_TOGGLE, HK_QUIT = 1, 2


@dataclass
class Published:
    seq: int
    scene: object
    R: float
    origin: tuple
    qpc: int            # capture time (100 ns QPC)
    t_capture: float    # capture time on perf_counter
    t_done: float


def _qpc_to_perf(qpc: int) -> float:
    # both clocks are QPC; convert via the current offset
    return time.perf_counter() - (winapi.qpc_100ns() - qpc) / 1e7


class AnalysisThread(threading.Thread):
    def __init__(self, cap: WindowCapture, profile_key: str | None = None):
        super().__init__(daemon=True)
        self.cap = cap
        self.an = Analyzer()
        self.latest: Published | None = None
        self.stop = False
        self.frames = 0
        self.key = profile_key
        self.profiles = load_profiles() if profile_key else {}
        self.observer = ShotObserver() if profile_key else None
        self.shots = 0

    def run(self):
        seq = 0
        while not self.stop and not self.cap.closed:
            f = self.cap.wait(seq, 0.5)
            if f is None:
                continue
            seq = f.seq
            scene = self.an.analyze_live(f.image)
            self.frames += 1
            if scene.table is not None and self.key:
                prof = self.profiles.get(self.key)
                apply_profile(scene.table, prof)
                if self.observer is not None:
                    objs = [b.center for i, b in enumerate(scene.balls) if i != scene.cue_index]
                    cue = scene.cue_ball.center if scene.cue_ball is not None else None
                    obs = self.observer.feed(scene.table, cue, objs, scene.aim.angle if scene.aim else None,
                                             self.an.R or 0)
                    if obs and (obs["bounce_inset"] or obs["contact"]):
                        from .calibrate import Profile
                        p = self.profiles.setdefault(self.key, Profile())
                        p.bounce_inset.extend(obs["bounce_inset"])
                        p.contact.extend(obs["contact"])
                        self.shots += 1
                        try:
                            save_profiles(self.profiles)
                        except OSError:
                            pass
                        print(f"learned from shot {self.shots}: bounce {p.value('bounce_inset', 1.0):.3f}R "
                              f"(n={len(p.bounce_inset)}), contact {p.value('contact', 2.0):.3f}R (n={len(p.contact)})")
            self.latest = Published(f.seq, scene, self.an.R or 0.0, f.origin, f.qpc, _qpc_to_perf(f.qpc),
                                    time.perf_counter())


def _resolve(args) -> int | None:
    if args.hwnd:
        return args.hwnd
    if args.window:
        h = winapi.find_window(args.window)
        if not h:
            print(f"no window matching {args.window!r}")
        return h
    if args.pick:
        print("Hover the game window... 3")
        for n in (2, 1):
            time.sleep(1)
            print(n)
        time.sleep(1)
        return winapi.window_under_cursor()
    print("use --window, --hwnd or --pick")
    return None


def run_live(args) -> int:
    hwnd = _resolve(args)
    if not hwnd:
        return 2
    print(f"target 0x{hwnd:08X} {winapi.title(hwnd)!r} dpi={winapi.dpi_for_window(hwnd)}")
    cap = WindowCapture(hwnd)
    cap.start()
    key = None if args.no_learn else winapi.title(hwnd).split(" - ")[0].strip() or "default"
    worker = AnalysisThread(cap, key)
    worker.start()
    ov = Overlay()
    state = {"on": True, "quit": False}

    def hotkey(ident):
        if ident == HK_TOGGLE:
            state["on"] = not state["on"]
        elif ident == HK_QUIT:
            state["quit"] = True

    ov.on_hotkey(hotkey)
    ov.register_hotkey(HK_TOGGLE, MOD_CONTROL | MOD_ALT | MOD_NOREPEAT, ord("H"))
    ov.register_hotkey(HK_QUIT, MOD_CONTROL | MOD_ALT | MOD_NOREPEAT, ord("Q"))
    print("Ctrl+Alt+H show/hide, Ctrl+Alt+Q quit")

    smooth = SnapAngle()
    learner = CursorAimLearner()
    stats = open(args.stats, "w") if args.stats else None
    seen_seq = 0
    last_aim_t = 0.0
    aim_angle = None
    aim_src = None
    t_start = time.perf_counter()
    frames_drawn = 0
    last_report = t_start
    try:
        while not state["quit"]:
            if not ov.pump():
                break
            now = time.perf_counter()
            if args.seconds and now - t_start > args.seconds:
                break
            if cap.closed or not winapi.is_window(hwnd):
                print("target window closed")
                break
            cur = winapi.cursor_pos()
            learner.add_cursor(now, *cur)
            pub = worker.latest
            fb = winapi.frame_bounds(hwnd)
            show = state["on"] and fb is not None and not winapi.is_minimized(hwnd) and (
                args.always or winapi.foreground_root() == hwnd)
            if not show or pub is None or pub.scene.table is None or pub.scene.cue_ball is None:
                ov.hide()
                winapi.dwm_flush()
                continue
            scene = pub.scene
            origin = np.array(fb[:2], float)  # where frame (0,0) is on screen now
            cue_img = scene.cue_ball.center
            cue_scr = cue_img + origin
            if pub.seq != seen_seq:
                seen_seq = pub.seq
                if scene.aim is not None:
                    last_aim_t = pub.t_capture
                    if not args.no_cursor:
                        learner.observe(pub.t_capture, cue_scr, scene.aim.angle, 3 * pub.R)
                    aim_angle = smooth(scene.aim.angle, pub.t_capture)
                    aim_src = scene.aim.source
            ang = None
            src = aim_src
            if not args.no_cursor and learner.mode is not None and math.hypot(cur[0] - cue_scr[0], cur[1] - cue_scr[1]) > 2 * pub.R:
                ang = learner.angle(cue_scr, cur)
                src = "cursor-" + learner.mode
            if ang is None and aim_angle is not None and now - last_aim_t < 0.35:
                ang = aim_angle
            if ang is None:
                ov.hide()
                winapi.dwm_flush()
                continue
            objs = [b.center for i, b in enumerate(scene.balls) if i != scene.cue_index]
            g = build_guidance(scene.table, cue_img, ang, objs, pub.R, args.cue_bounces, args.object_bounces)
            q = scene.table.corners_px
            pad = 3 * pub.R + 6
            x0, y0 = np.floor(q.min(axis=0) - pad).astype(int)
            x1, y1 = np.ceil(q.max(axis=0) + pad).astype(int)
            canvas = ov.canvas(origin[0] + x0, origin[1] + y0, x1 - x0, y1 - y0)
            draw_guidance(canvas, g, offset=(x0, y0), thickness=args.thickness)
            if getattr(args, "marks", False):
                for b in scene.balls:
                    c = np.round((b.center - (x0, y0)) * 16).astype(int)
                    for dx, dy in ((96, 0), (0, 96)):
                        cv2.line(canvas, (c[0] - dx, c[1] - dy), (c[0] + dx, c[1] + dy), (255, 0, 255, 255), 1,
                                 cv2.LINE_AA, 4)
            ov.present()
            t_present = time.perf_counter()
            frames_drawn += 1
            if stats:
                stats.write(json.dumps({
                    "t": round(t_present - t_start, 4), "seq": pub.seq, "src": src,
                    "capture_to_analysis_ms": round((pub.t_done - pub.t_capture) * 1000, 2),
                    "capture_to_present_ms": round((t_present - pub.t_capture) * 1000, 2),
                    "analysis_ms": round(scene.timings.get("total", 0), 2),
                    "angle_deg": round(math.degrees(ang), 3),
                    **({"origin": [int(origin[0]), int(origin[1])],
                        "balls": [[round(float(v), 2) for v in b.center] for b in scene.balls],
                        "cue": [round(float(v), 2) for v in cue_img]} if getattr(args, "marks", False) else {}),
                }) + "\n")
            if t_present - last_report > 5:
                fps_a = worker.frames / (t_present - t_start)
                print(f"overlay {frames_drawn / (t_present - t_start):.0f} fps, analysis {fps_a:.0f} fps, aim={src}")
                last_report = t_present
            winapi.dwm_flush()
    finally:
        worker.stop = True
        cap.stop()
        ov.close()
        if stats:
            stats.close()
        if cap.size_mismatch:
            print("note: capture size differs from window bounds:", cap.size_mismatch)
    return 0
