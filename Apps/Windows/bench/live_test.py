"""Live, on-screen test: real game window + CuePilot overlay + desktop capture.

  python -m bench.live_test --monitor 3 --out bench/data/live_m3

1. Opens Classic Pool Game in a real (headed) browser window on the chosen
   monitor and starts `cuepilot live` on it (debug cross-hairs on).
2. Sets ball layouts and moves the page's mouse so the game rotates its cue.
3. Grabs what the monitor really shows with DXGI desktop duplication (game +
   overlay), cropped to the game window only.
4. Measures, in screen pixels:
   - mark_px: overlay cross-hair centre vs the game's true ball centre
   - line_px / line_deg: drawn aim line vs the game's true aim line
   - latency: game cue moves -> overlay line follows (desktop frames)
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import subprocess
import sys
import time

import cv2
import numpy as np

from cuepilot import winapi

from .classic_pool import ClassicPool
from .make_classic_set import SPRITE_OFF

winapi.enable_per_monitor_dpi()
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def render_widget_origin(top: int):
    """Screen origin (physical px) of Chromium's page area inside `top`."""
    found = []

    @ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
    def cb(h, _):
        buf = ctypes.create_unicode_buffer(256)
        winapi.user32.GetClassNameW(h, buf, 256)
        if buf.value == "Chrome_RenderWidgetHostHWND":
            found.append(h)
        return True

    winapi.user32.EnumChildWindows(top, cb, 0)
    if not found:
        return None
    b = winapi.client_bounds(found[0])
    return b


def monitor_for(rect):
    mons = winapi.monitors()
    cx, cy = (rect[0] + rect[2]) / 2, (rect[1] + rect[3]) / 2
    for i, m in enumerate(mons):
        if m[1][0] <= cx < m[1][2] and m[1][1] <= cy < m[1][3]:
            return i + 1, m  # windows-capture numbers outputs in this order, from 1
    raise RuntimeError("window is on no monitor")


class Grabber:
    """DXGI desktop duplication of one monitor, rotated to desktop orientation
    (duplication hands portrait monitors over in their native landscape)."""

    def __init__(self, rect):
        from windows_capture import DxgiDuplicationSession

        self.idx, self.mon = monitor_for(rect)
        self.s = DxgiDuplicationSession(self.idx)
        self.last = None
        self.rot = None  # cv2 rotate code or None

    def _orient(self, img):
        mw, mh = self.mon[1][2] - self.mon[1][0], self.mon[1][3] - self.mon[1][1]
        if (img.shape[1], img.shape[0]) == (mw, mh):
            return img
        return cv2.rotate(img, self.rot if self.rot is not None else cv2.ROTATE_90_CLOCKWISE)

    def pick_rotation(self, ref: np.ndarray, rect):
        """Choose the rotation that makes the screen match a reference crop."""
        f = None
        while f is None:
            f = self.s.acquire_frame(100)
        raw = f.to_bgr().copy()
        mw, mh = self.mon[1][2] - self.mon[1][0], self.mon[1][3] - self.mon[1][1]
        if (raw.shape[1], raw.shape[0]) == (mw, mh):
            return
        best = None
        for code in (cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE):
            c = self.crop(cv2.rotate(raw, code), rect)
            if c.shape != ref.shape:
                continue
            d = float(np.abs(c.astype(int) - ref.astype(int)).mean())
            if best is None or d < best[0]:
                best = (d, code)
        self.rot = best[1]

    def grab(self, timeout_ms=40):
        f = self.s.acquire_frame(timeout_ms)
        if f is not None:
            self.last = (self._orient(f.to_bgr()), time.perf_counter())
        return self.last

    def crop(self, img, rect):
        ox, oy = self.mon[1][0], self.mon[1][1]
        x0, y0, x1, y1 = rect
        return img[y0 - oy:y1 - oy, x0 - ox:x1 - ox]


def find_marks(img: np.ndarray, near: np.ndarray, rad: float):
    """Centre of the magenta cross-hair closest to `near` (image px)."""
    b, g, r = [img[..., k].astype(int) for k in range(3)]
    m = (r > 150) & (b > 150) & (g < 110) & (np.abs(r - b) < 90)
    x0, y0 = int(max(0, near[0] - rad)), int(max(0, near[1] - rad))
    x1, y1 = int(min(img.shape[1], near[0] + rad)), int(min(img.shape[0], near[1] + rad))
    ys, xs = np.nonzero(m[y0:y1, x0:x1])
    if len(xs) < 6:
        return None
    xs, ys = xs + x0, ys + y0
    # the cross is a horizontal and a vertical stroke: centre = (median x of the vertical, median y of the horizontal)
    w = (r[ys, xs] - g[ys, xs]).astype(float)
    cx = np.average(xs, weights=w * (np.abs(ys - np.median(ys)) > 2))
    cy = np.average(ys, weights=w * (np.abs(xs - np.median(xs)) > 2))
    return np.array([cx, cy])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pos", default="2660,200", help="window position (screen px)")
    ap.add_argument("--size", default="1500,900")
    ap.add_argument("--out", default="bench/data/live")
    ap.add_argument("--layouts", type=int, default=6)
    ap.add_argument("--aims", type=int, default=4)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--clean", action="store_true", help="no debug cross-hairs (for screenshots)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    pos = tuple(int(v) for v in a.pos.split(","))
    size = tuple(int(v) for v in a.size.split(","))
    g = ClassicPool(headless=False, window_pos=pos, window_size=size)
    hwnd = None
    for _ in range(50):
        hwnd = winapi.find_window("Classic Pool Game")
        if hwnd:
            break
        time.sleep(0.1)
    fb = winapi.frame_bounds(hwnd)
    vp = render_widget_origin(hwnd)
    print("window", fb, "viewport", vp, "dpi", winapi.dpi_for_window(hwnd))
    grab = Grabber(fb)
    ref = g.screenshot()
    h_, w_ = min(ref.shape[0], vp[3] - vp[1]), min(ref.shape[1], vp[2] - vp[0])
    grab.pick_rotation(ref[:h_, :w_], (vp[0], vp[1], vp[0] + w_, vp[1] + h_))
    print("dxgi output", grab.idx, "rotation", grab.rot)
    stats_path = os.path.join(a.out, "stats.jsonl")
    cmd = [sys.executable, "-m", "cuepilot", "live", "--hwnd", str(hwnd), "--always",
           "--stats", stats_path, "--seconds", "600"]
    if not a.clean:
        cmd += ["--marks", "--no-learn"]
    proc = subprocess.Popen(cmd, cwd=ROOT)
    rng = np.random.default_rng(a.seed)
    results = []
    lat = []
    try:
        time.sleep(3.0)
        for li in range(a.layouts):
            layout = g.random_layout(rng, int(rng.integers(3, 12)))
            g.set_layout(layout, 0.0, track_mouse=True)
            st = g.state()
            white = np.array(layout[-1][:2])
            objs = [np.array(p[:2]) for p in layout[:-1] if p[2] is not False]
            for ai in range(a.aims):
                tgt = objs[int(rng.integers(len(objs)))] if ai % 2 == 0 else white + rng.normal(0, 300, 2)
                v = tgt - white
                ang = math.atan2(v[1], v[0]) + rng.uniform(-0.03, 0.03)
                # mouse in css px: the game aims the cue from the white ball toward the mouse
                m_game = white + 260 * np.array([math.cos(ang), math.sin(ang)])
                m_css = np.asarray(st["offset"]) + m_game * np.asarray(st["scale"])
                # probe points (screen px) and their look before the move
                dpr = st["dpr"]
                vp = render_widget_origin(hwnd)
                cvo0 = np.array(st["canvas"][:2], float)
                u0 = np.array([math.cos(ang), math.sin(ang)])
                probe_scr = np.array(vp[:2]) + (cvo0 + (white + SPRITE_OFF + 5 * 38 * u0) * np.asarray(st["scale"])) * dpr - 0.5
                stick_scr = np.array(vp[:2]) + (cvo0 + (white + SPRITE_OFF - 4 * 38 * u0) * np.asarray(st["scale"])) * dpr - 0.5
                ox, oy = grab.mon[1][0], grab.mon[1][1]
                sx, sy = int(round(stick_scr[0] - ox)), int(round(stick_scr[1] - oy))
                px, py = int(round(probe_scr[0] - ox)), int(round(probe_scr[1] - oy))
                pre = None
                for _ in range(4):
                    pre = grab.grab(30) or pre
                img0 = pre[0]
                base_stick = img0[sy - 1:sy + 2, sx - 1:sx + 2].reshape(-1, 3).astype(int).mean(axis=0)
                probe_was_white = (img0[py - 1:py + 2, px - 1:px + 2].reshape(-1, 3).min(axis=1) > 200).sum() >= 2
                g.page.mouse.move(float(m_css[0]), float(m_css[1]))
                t_game = t_over = None
                t_end = time.perf_counter() + 1.5
                while time.perf_counter() < t_end and (t_game is None or t_over is None):
                    fr = grab.grab(20)
                    if fr is None:
                        continue
                    img, tg = fr
                    sx, sy = int(round(stick_scr[0] - ox)), int(round(stick_scr[1] - oy))
                    px, py = int(round(probe_scr[0] - ox)), int(round(probe_scr[1] - oy))
                    sp = img[sy - 1:sy + 2, sx - 1:sx + 2].reshape(-1, 3).astype(int)
                    pp = img[py - 1:py + 2, px - 1:px + 2].reshape(-1, 3).astype(int)
                    if t_game is None and np.abs(sp.mean(axis=0) - base_stick).max() > 40:
                        t_game = tg
                    if t_over is None and (pp.min(axis=1) > 200).sum() >= 2:
                        t_over = tg
                if t_game and t_over and not probe_was_white:
                    lat.append((t_over - t_game) * 1000)
                time.sleep(0.6)  # settle
                fr = None
                for _ in range(5):
                    fr = grab.grab(60) or fr
                img = fr[0]
                st = g.state()
                vp = render_widget_origin(hwnd)
                fb = winapi.frame_bounds(hwnd)
                rot = st["stick"]["rotation"]
                dpr = st["dpr"]
                cvo = np.array(st["canvas"][:2], float)  # canvas CSS origin (offsetLeft is rounded)
                to_scr = lambda p: np.array(vp[:2], float) + (cvo + np.asarray(p) * np.asarray(st["scale"])) * dpr - 0.5
                crop = grab.crop(img, fb)
                name = f"l{li}_a{ai}"
                cv2.imwrite(os.path.join(a.out, name + ".png"), crop)
                cv2.imwrite(os.path.join(a.out, name + ".jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 85])
                off = np.array([fb[0] - ox, fb[1] - oy])
                rec = {"name": name, "rotation": rot}
                errs = []
                for p, bst in zip(layout, st["balls"]):
                    if p[2] is False:
                        continue
                    truth = to_scr(np.array(p[:2]) + SPRITE_OFF) - np.array([ox, oy])
                    mk = find_marks(img, truth, 14 * dpr)
                    if mk is not None:
                        errs.append(float(np.linalg.norm(mk - truth)))
                        rec.setdefault("mark_vec", []).append([round(float(v), 3) for v in mk - truth])
                rec["mark_px"] = errs
                # mapping only: where the overlay put each mark vs where the analyzer said it is
                try:
                    last = [json.loads(l) for l in open(stats_path) if l.strip()][-1]
                    ms = []
                    for bc in last.get("balls", []):
                        want = np.array(last["origin"], float) + np.array(bc) - np.array([ox, oy])
                        mk = find_marks(img, want, 10)
                        if mk is not None:
                            ms.append(float(np.linalg.norm(mk - want)))
                    rec["map_px"] = ms
                except Exception:
                    pass
                # drawn aim line: bright, near-white pixels along the true line, 2..8 balls out
                wt = to_scr(white + SPRITE_OFF) - np.array([ox, oy])
                u = np.array([math.cos(rot), math.sin(rot)])
                nv = np.array([-u[1], u[0]])
                pts = []
                # only the stretch before the first ball on the true line (game units)
                free = 9 * 38.0
                for p_ in layout[:-1]:
                    if p_[2] is False:
                        continue
                    rel = np.array(p_[:2]) - white
                    along = rel @ u
                    perp = abs(rel @ np.array([-u[1], u[0]]))
                    if along > 0 and perp < 38:
                        free = min(free, along - math.sqrt(38 ** 2 - perp ** 2))
                for ax, lo_, hi_ in ((0, 82.0, 1418.0), (1, 82.0, 743.0)):
                    if u[ax] > 1e-6:
                        free = min(free, (hi_ - white[ax]) / u[ax])
                    elif u[ax] < -1e-6:
                        free = min(free, (lo_ - white[ax]) / u[ax])
                t_hi = free / 38 - 1.0
                if t_hi < 3.0:
                    results.append(rec)
                    print(name, "line too short to measure")
                    continue
                for t in np.arange(1.5, min(9.0, t_hi), 0.25) * 38 * st["scale"][0] * dpr:
                    c = wt + u * t
                    ss = np.arange(-12, 12.01, 0.25)
                    P = c + ss[:, None] * nv
                    pr = cv2.remap(img.astype(np.float32), P[:, 0:1].astype(np.float32), P[:, 1:2].astype(np.float32),
                                   cv2.INTER_LINEAR)[:, 0, :]
                    wv = np.clip(pr.min(axis=1) - 170, 0, None)
                    if wv.sum() > 0 and (pr.min(axis=1) > 200).any():
                        pts.append((t, float((ss * wv).sum() / wv.sum())))
                if len(pts) >= 4:
                    tt, oo = np.array(pts).T
                    k, b0 = np.polyfit(tt, oo, 1)
                    rec["line_deg"] = abs(math.degrees(math.atan(k)))
                    rec["line_px"] = float(np.abs(oo - (k * tt + b0)).mean() + abs(b0 + k * tt.mean()))
                    rec["line_off_px"] = float(np.mean(oo))
                results.append(rec)
                print(name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in rec.items() if k != "mark_px"},
                      "marks", np.round(errs, 2).tolist())
    finally:
        proc.terminate()
        try:
            proc.wait(5)
        except Exception:
            proc.kill()
        g.close()
    marks = np.array([e for r in results for e in r["mark_px"]])
    maps = np.array([e for r in results for e in r.get("map_px", [])])
    vecs = np.array([v for r in results for v in r.get("mark_vec", [])]).reshape(-1, 2)
    lines = np.array([r["line_off_px"] for r in results if "line_off_px" in r])
    ldeg = np.array([r["line_deg"] for r in results if "line_deg" in r])
    summary = {
        "frames": len(results),
        "mark_px": {"n": len(marks), "median": float(np.median(marks)), "p95": float(np.percentile(marks, 95)),
                    "max": float(marks.max())} if len(marks) else None,
        "mark_mean_offset_px": np.round(vecs.mean(axis=0), 3).tolist() if len(vecs) else None,
        "overlay_mapping_px": {"n": len(maps), "median": float(np.median(maps)), "p95": float(np.percentile(maps, 95)),
                               "max": float(maps.max())} if len(maps) else None,
        "aim_line_offset_px": {"n": len(lines), "median_abs": float(np.median(np.abs(lines))),
                               "max_abs": float(np.abs(lines).max())} if len(lines) else None,
        "aim_line_deg": {"median": float(np.median(ldeg)), "max": float(ldeg.max())} if len(ldeg) else None,
        "overlay_after_game_ms": {"n": len(lat), "median": float(np.median(lat)), "p95": float(np.percentile(lat, 95))}
        if lat else None,
    }
    if os.path.exists(stats_path):
        rows = [json.loads(l) for l in open(stats_path) if l.strip()]
        if rows:
            c2p = np.array([r["capture_to_present_ms"] for r in rows])
            ana = np.array([r["analysis_ms"] for r in rows])
            dur = rows[-1]["t"] - rows[0]["t"]
            summary["pipeline"] = {"capture_to_present_ms_median": float(np.median(c2p)),
                                   "capture_to_present_ms_p95": float(np.percentile(c2p, 95)),
                                   "analysis_ms_median": float(np.median(ana)),
                                   "overlay_fps": len(rows) / max(dur, 1e-6),
                                   "analysis_fps": len({r["seq"] for r in rows}) / max(dur, 1e-6)}
    print(json.dumps(summary, indent=1))
    json.dump({"summary": summary, "rows": results}, open(os.path.join(a.out, "live_results.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
