"""Phone-style 8-ball frames (portrait iMessage-type pool game) with exact answers.

Matches the look of the popular phone 8-ball game as seen in public
screenshots: portrait table, teal cloth, cushions drawn as a bright strip
with a shadow band on the cloth, mahogany rails with diamonds, cream pocket
plates, thin wooden cue, the game's white guide (cue line to a hollow ghost
ball, object-ball line, short cue-ball tick), grey phone UI with a cue-shaped
power meter and a white spin button. Mirror artefacts (blur, compression)
are optional. Labels use the same schema as render.py.

  python -m bench.synth.phone8 --out DIR --count N --seed S [--preview]
"""
from __future__ import annotations

import argparse
import json
import math
import os

import cv2
import numpy as np

from . import truth as T
from .render import BALL_RGB, FRONT, ball_rot, draw_ball, rnd, unit

FELT = (123, 129, 58)          # BGR, sampled from screenshots
CUSHION = (130, 136, 61)
CUSHION_EDGE = (110, 115, 51)
SHADOW = (73, 76, 32)
RAIL = (42, 43, 77)
PLATE = (159, 177, 184)
BG = (165, 165, 165)
SHAFT = (103, 134, 208)
PHONES = [(750, 1334), (828, 1792), (1170, 2532), (1179, 2556), (1290, 2796)]


def _aa_line(img, a, b, col, th):
    cv2.line(img, tuple(int(round(v * 16)) for v in a), tuple(int(round(v * 16)) for v in b), col, th,
             cv2.LINE_AA, 4)


def _aa_circle(img, c, r, col, th):
    cv2.circle(img, tuple(int(round(v * 16)) for v in c), int(round(r * 16)), col, th, cv2.LINE_AA, 4)


def _style(rng):
    white = np.array([246.0, 246, 246]) * rng.uniform(0.98, 1.0)
    return dict(light=unit((rng.uniform(-0.3, 0.3), rng.uniform(-0.5, -0.1), 1.0)), amb=0.42, dif=0.62,
                ks=rng.uniform(0.5, 0.8), shin=rng.uniform(30, 60), band=0.55, dots=False, white=white,
                cue=np.array([252.0, 252, 252]), ink=np.array([25.0, 25, 25]),
                cols={n: np.array(c[::-1], float) for n, c in BALL_RGB.items()})


def render_phone(seed: int, **ov):
    rng = np.random.default_rng(seed)
    Wp, Hp = ov.get("phone", PHONES[rng.integers(len(PHONES))])
    # mirrored window size: the phone screen scaled to fit a desktop window
    win_h = ov.get("win_h", int(rng.uniform(900, 2000)))
    s = win_h / Hp
    Wi, Hi = int(round(Wp * s)), win_h
    k = Wi / 750.0  # layout scale relative to the 750-px reference screenshot
    img = np.empty((Hi, Wi, 3), np.float32)
    g = np.linspace(150, 185, Hi)[:, None, None] + rng.uniform(-8, 8)
    img[:] = g
    # ---------------- geometry (image px)
    bed_w = Wi * rng.uniform(0.585, 0.605)
    L, W = 2.0 * bed_w, bed_w
    R = bed_w / 34.5 * rng.uniform(0.96, 1.04)
    x0 = (Wi - bed_w) / 2 + rng.uniform(-3, 3) * k
    cy = Hi * rng.uniform(0.48, 0.55)
    y0 = cy - L / 2
    strip = 15 * k
    rail = 45 * k
    sh_w = {"l": 15 * k, "t": 14 * k, "r": 10 * k, "b": 10 * k}
    # table space (x along the long side = image down, y = image right) -> image
    H = np.array([[0, 1, x0], [1, 0, y0], [0, 0, 1]], float)
    to_img = lambda p: np.array([x0 + p[1], y0 + p[0]])
    corner_tip = R * rng.uniform(1.7, 2.1)
    side_tip = R * rng.uniform(1.5, 1.8)
    pk = T.pockets(L, W, R, corner_tip, side_tip, R * rng.uniform(0.5, 0.9), R * rng.uniform(0.7, 1.0))
    outer = (x0 - strip - rail, y0 - strip - rail, x0 + W + strip + rail, y0 + L + strip + rail)
    # ---------------- rails (mahogany with grain) and drop shadow
    cv2.rectangle(img, (int(outer[0] + 6 * k), int(outer[1] + 8 * k)), (int(outer[2] + 6 * k), int(outer[3] + 8 * k)),
                  (120, 120, 120), -1)
    img = cv2.GaussianBlur(img, (0, 0), 6 * k)
    r_img = np.zeros_like(img)
    r_img[:] = RAIL
    grain = cv2.resize(rng.normal(0, 1, (max(2, int(Hi / 6)), 3)).astype(np.float32), (Wi, Hi))
    r_img += grain[..., None] * np.array([4, 4, 9], np.float32)
    mask = np.zeros((Hi, Wi), np.uint8)
    rr = int(24 * k)
    ox0, oy0, ox1, oy1 = (int(v) for v in outer)
    cv2.rectangle(mask, (ox0 + rr, oy0), (ox1 - rr, oy1), 255, -1)
    cv2.rectangle(mask, (ox0, oy0 + rr), (ox1, oy1 - rr), 255, -1)
    for cx_, cy_ in ((ox0 + rr, oy0 + rr), (ox1 - rr, oy0 + rr), (ox0 + rr, oy1 - rr), (ox1 - rr, oy1 - rr)):
        cv2.circle(mask, (cx_, cy_), rr, 255, -1)
    m = (mask > 0)[..., None]
    img = np.where(m, r_img, img)
    # cushion strip (bright teal) and bed
    cv2.rectangle(img, (int(x0 - strip), int(y0 - strip)), (int(x0 + W + strip), int(y0 + L + strip)), CUSHION, -1)
    cv2.rectangle(img, (int(x0 - strip), int(y0 - strip)), (int(x0 + W + strip), int(y0 + L + strip)),
                  CUSHION_EDGE, max(1, int(2 * k)))
    # bed with exact (sub-pixel) nose edges: coverage-weighted fill
    yy, xx = np.mgrid[0:Hi, 0:Wi].astype(np.float32)
    cov = (np.clip(xx + 0.5 - x0, 0, 1) * np.clip(x0 + W - xx + 0.5, 0, 1) *
           np.clip(yy + 0.5 - y0, 0, 1) * np.clip(y0 + L - yy + 0.5, 0, 1))
    felt = np.empty_like(img)
    felt[:] = FELT
    felt += rng.normal(0, 1.5, (Hi, Wi, 1)).astype(np.float32)
    # shadow band on the cloth along each cushion
    dl, dr, dt, db = xx - x0, x0 + W - xx, yy - y0, y0 + L - yy
    shade = np.zeros((Hi, Wi), np.float32)
    for d, key in ((dl, "l"), (dr, "r"), (dt, "t"), (db, "b")):
        shade = np.maximum(shade, np.clip(1 - d / sh_w[key], 0, 1) ** 1.6)
    felt = felt * (1 - shade[..., None]) + np.array(SHADOW, np.float32) * shade[..., None]
    # head string at 3/4 of the length
    hs = y0 + 0.75 * L
    band = np.clip(1.2 * k - np.abs(yy - hs), 0, 1)
    felt += band[..., None] * np.array([12, 12, 8], np.float32)
    img = img * (1 - cov[..., None]) + felt * cov[..., None]
    # diamonds
    for i in (1, 2, 3, 5, 6, 7):
        for x in (x0 - strip - rail / 2, x0 + W + strip + rail / 2):
            yd = y0 + L * i / 8
            cv2.fillPoly(img, [np.int32([(x, yd - 3 * k), (x + 2 * k, yd), (x, yd + 3 * k), (x - 2 * k, yd)])],
                         (215, 215, 215), cv2.LINE_AA)
    for i in (1, 2, 3):
        for y in (y0 - strip - rail / 2, y0 + L + strip + rail / 2):
            xd = x0 + W * i / 4
            cv2.fillPoly(img, [np.int32([(xd - 3 * k, y), (xd, y - 2 * k), (xd + 3 * k, y), (xd, y + 2 * k)])],
                         (215, 215, 215), cv2.LINE_AA)
    # pockets: cream plates then black holes
    for p in pk:
        c = to_img(p["center"])
        hr = p["hole_radius"]
        if p["id"][1] == "c":
            sx = -1 if c[0] < x0 + W / 2 else 1
            cv2.rectangle(img, (int(c[0] - 0 * sx), int(c[1] - hr - 8 * k)),
                          (int(c[0] + sx * (strip + rail * 0.85)), int(c[1] + hr + 8 * k)), PLATE, -1)
        else:
            sx = -1 if c[0] < x0 + W / 2 else 1
            sy = -1 if c[1] < y0 + L / 2 else 1
            pts = np.int32([c + (sx * (rail + strip) * 1.05, 0) + (0, -sy * hr * 0.6),
                            c + (sx * (rail + strip) * 1.05, sy * (rail + strip) * 1.05),
                            c + (-sx * hr * 0.6, sy * (rail + strip) * 1.05), c])
            cv2.fillPoly(img, [pts], PLATE, cv2.LINE_AA)
        _aa_circle(img, c, hr, (2, 2, 2), -1)
    # ---------------- balls
    sty = _style(rng)
    n = int(ov.get("n", rng.integers(1, 16)))
    rack = rng.random() < 0.08
    from .render import place_balls
    balls = place_balls(rng, L, W, R, pk, n + 1, rng.random() < 0.97, rack)
    for num, p in balls.items():
        c = to_img(p)
        sh = np.zeros((Hi, Wi), np.float32)
        cv2.circle(sh, (int(c[0] + 0.2 * R), int(c[1] + 0.35 * R)), int(R), 1.0, -1, cv2.LINE_AA)
        sh = cv2.GaussianBlur(sh, (0, 0), 0.25 * R) * 0.35
        img = img * (1 - sh[..., None])
    img = np.clip(img, 0, 255).astype(np.uint8)
    for num, p in balls.items():
        rot = FRONT if num == 0 else ball_rot(rng, 0.8)
        draw_ball(img, to_img(p), R, num, sty, rot)
    # ---------------- aim, cue, guide
    cue_t = balls.get(0)
    objs = {k_: v for k_, v in balls.items() if k_ != 0}
    lab_cue, tr = None, None
    if cue_t is not None:
        from .render import aim_angle
        aim_t = aim_angle(rng, np.array(cue_t), objs, pk, R)
        d_t = np.array([math.cos(aim_t), math.sin(aim_t)])
        tr = T.shot(cue_t, aim_t, objs, L, W, R, pk, cue_bounces=4, obj_bounces=3)
        d_i = np.array([d_t[1], d_t[0]])  # table -> image direction (swap)
        c_i = to_img(cue_t)
        show_guide = ov.get("guide", rng.random() < 0.85)
        show_stick = ov.get("stick", rng.random() < 0.9 or not show_guide)
        gw = max(1, int(round(2.4 * k)))
        if show_guide:
            spread = rng.uniform(3, 6) if tr["ghost"] is not None else 0
            if tr["ghost"] is not None and len(tr["cue_path"]) == 2:         # a cushion first? the guide stops there
                gh = to_img(tr["ghost"])
                end = gh - d_i * R
                _aa_line(img, c_i + d_i * R, end, (252, 252, 252), gw)
                _aa_circle(img, gh, R, (252, 252, 252), gw)
                o = to_img(objs[tr["first_hit"]])
                nvec = unit(o - gh)
                _aa_line(img, o + nvec * R, o + nvec * R * spread, (252, 252, 252), gw)
                if tr["cue_after_dir"] is not None:
                    t_i = np.array([tr["cue_after_dir"][1], tr["cue_after_dir"][0]])
                    _aa_line(img, gh + t_i * R, gh + t_i * R * 2.2, (252, 252, 252), gw)
            else:
                end = to_img(tr["cue_path"][1])
                _aa_line(img, c_i + d_i * R, end - d_i * R, (252, 252, 252), gw)
                _aa_circle(img, end, R, (252, 252, 252), gw)
        tip = None
        if show_stick:
            gap = R * rng.uniform(0.2, 2.2)
            tip = c_i - d_i * (R + gap)
            Ls = rng.uniform(0.9, 1.3) * Hi
            hw0, hw1 = 2.6 * k, 5.5 * k
            nrm = np.array([-d_i[1], d_i[0]])

            def seg(a, b, col):
                pa, pb = tip - d_i * a, tip - d_i * b
                wa, wb = hw0 + (hw1 - hw0) * a / Ls, hw0 + (hw1 - hw0) * b / Ls
                cv2.fillPoly(img, [np.int32(np.round(np.array([pa + nrm * wa, pb + nrm * wb, pb - nrm * wb,
                                                                pa - nrm * wa]) * 16))], col, cv2.LINE_AA, 4)
            seg(0, 7 * k, (243, 243, 243))
            seg(7 * k, 0.55 * Ls, SHAFT)
            seg(0.55 * Ls, Ls, (40, 50, 70))
        lab_cue = {"stick": bool(show_stick), "guideline": bool(show_guide), "angle_table": float(aim_t),
                   "angle_px": float(math.atan2(d_i[1], d_i[0])), "tip_px": None if tip is None else tip.tolist()}
    # ---------------- phone UI (distractors outside the table)
    ui = img
    av = int(70 * k)
    cv2.rectangle(ui, (0, int(outer[1] + 40 * k)), (av, int(outer[1] + 40 * k + av)), (150, 40, 160), -1)
    cv2.rectangle(ui, (Wi - av, int(outer[1] + 40 * k)), (Wi, int(outer[1] + 40 * k + av)), (90, 120, 110), -1)
    cv2.putText(ui, "You", (int(15 * k), int(outer[1] + 32 * k)), cv2.FONT_HERSHEY_DUPLEX, 0.8 * k, (150, 40, 160),
                max(1, int(2 * k)), cv2.LINE_AA)
    px0, py0, px1, py1 = int(18 * k), int(cy - 240 * k), int(66 * k), int(cy + 240 * k)
    cv2.rectangle(ui, (px0, py0), (px1, py1), (95, 95, 95), -1)
    cv2.line(ui, ((px0 + px1) // 2, py0 + int(10 * k)), ((px0 + px1) // 2, py0 + int(300 * k)), SHAFT, max(2, int(6 * k)))
    cv2.line(ui, ((px0 + px1) // 2, py0 + int(300 * k)), ((px0 + px1) // 2, py1 - int(10 * k)), (40, 50, 70),
             max(2, int(8 * k)))
    sc = (int(Wi - 40 * k), int(cy + 30 * k))
    cv2.circle(ui, sc, int(38 * k), (238, 238, 238), -1, cv2.LINE_AA)
    cv2.circle(ui, sc, int(7 * k), (40, 40, 220), -1, cv2.LINE_AA)
    # ---------------- mirror artefacts
    deg = {"blur": None, "jpeg": None}
    if ov.get("degrade", rng.random() < 0.6):
        deg["blur"] = float(rng.uniform(0.3, 0.9))
        ui = cv2.GaussianBlur(ui, (0, 0), deg["blur"])
        deg["jpeg"] = int(rng.integers(55, 92))
        ui = cv2.imdecode(cv2.imencode(".jpg", ui, [cv2.IMWRITE_JPEG_QUALITY, deg["jpeg"]])[1], cv2.IMREAD_COLOR)
    # ---------------- labels (same schema as render.py)
    corners_t = [(0, 0), (L, 0), (L, W), (0, W)]
    lab = {
        "image": None, "seed": seed, "style": {"felt": "phone8", "frame": "phone8", "rack": bool(rack)},
        "width": Wi, "height": Hi, "dpi_scale": float(s), "perspective": False, "rotated": True,
        "H_table_to_image": H.tolist(),
        "table": {"cushion_corners_px": [to_img(c).tolist() for c in corners_t], "length": L, "width": W,
                  "ball_radius": R, "scale_px": 1.0},
        "ball_radius_px": R,
        "pockets": [{"id": p["id"], "center_table": list(p["center"]), "center_px": to_img(p["center"]).tolist(),
                     "capture_radius": p["capture_radius"]} for p in pk],
        "balls": [{"kind": "cue" if num == 0 else ("eight" if num == 8 else ("stripe" if num > 8 else "solid")),
                   "number": num, "center_table": list(p), "center_px": to_img(p).tolist(), "radius_px": R}
                  for num, p in balls.items()],
        "cue": lab_cue, "degrade": deg,
        "truth": None,
    }
    if tr is not None:
        tp = lambda pts: [to_img(q).tolist() for q in pts] if pts else None
        lab["truth"] = {"cue_path_table": tr["cue_path"], "cue_path_px": tp(tr["cue_path"]),
                        "first_hit": tr["first_hit"], "ghost_table": tr["ghost"],
                        "ghost_px": to_img(tr["ghost"]).tolist() if tr["ghost"] is not None else None,
                        "object_path_table": tr["object_path"], "object_path_px": tp(tr["object_path"]),
                        "cue_after_dir_table": tr["cue_after_dir"], "object_pocket": tr["object_pocket"],
                        "cue_pocket": tr["cue_pocket"]}
    else:
        lab["truth"] = {"cue_path_px": [], "first_hit": None, "ghost_px": None, "object_path_px": None}
    return ui, rnd(lab)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--count", type=int, default=200)
    ap.add_argument("--seed", type=int, default=5000)
    ap.add_argument("--preview", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tiles = []
    for i in range(a.count):
        img, lab = render_phone(a.seed + i)
        name = f"{i:06d}"
        lab["image"] = name + ".png"
        cv2.imwrite(os.path.join(a.out, name + ".png"), img)
        with open(os.path.join(a.out, name + ".json"), "w") as f:
            json.dump(lab, f)
        if a.preview and len(tiles) < 8:
            tiles.append(cv2.resize(img, (300, int(300 * img.shape[0] / img.shape[1]))))
    if tiles:
        h = min(t.shape[0] for t in tiles)
        cv2.imwrite(os.path.join(a.out, "preview.png"), np.hstack([t[:h] for t in tiles]))
    print("wrote", a.count, "frames to", a.out)


if __name__ == "__main__":
    main()
