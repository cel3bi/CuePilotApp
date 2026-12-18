"""Draw guidance lines. Used by the live overlay (BGRA, premultiplied) and
by the proof/debug images (BGR)."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .geometry import ShotPrediction, Table, predict_shot

SHIFT = 4                     # cv2 sub-pixel bits
SCALE = 1 << SHIFT

# BGR colours
AIM = (255, 255, 255)
OBJECT = (40, 220, 255)
CUE_AFTER = (255, 200, 80)
POT = (90, 255, 90)
EDGE = (0, 0, 0)


@dataclass
class Guidance:
    table: Table
    cue_px: np.ndarray
    aim_angle: float          # image radians
    balls_px: list            # object ball centres (image px)
    prediction: ShotPrediction
    R_px: float


def build_guidance(table: Table, cue_px, aim_angle: float, balls_px, R_px: float,
                   cue_bounces: int = 3, object_bounces: int = 2) -> Guidance:
    cue_t = table.to_table(np.asarray(cue_px, float))
    tip = table.to_table(np.asarray(cue_px, float) + 10 * np.array([np.cos(aim_angle), np.sin(aim_angle)]))
    aim_t = tip - cue_t
    objs_t = [table.to_table(np.asarray(b, float)) for b in balls_px]
    pred = predict_shot(table, cue_t, aim_t, objs_t, cue_bounces=cue_bounces, object_bounces=object_bounces)
    return Guidance(table, np.asarray(cue_px, float), aim_angle, list(balls_px), pred, R_px)


def _pts(table: Table, pts, offset) -> np.ndarray:
    p = table.to_img(np.asarray(pts, float)) - offset
    return np.round(p * SCALE).astype(np.int32)


def _poly(img, pts, color, thick, edge=True):
    if len(pts) < 2:
        return
    a = 255
    col = tuple(color) + ((a,) if img.shape[2] == 4 else ())
    ecol = EDGE + ((a,) if img.shape[2] == 4 else ())
    if edge:
        cv2.polylines(img, [pts], False, ecol, thick + 2, cv2.LINE_AA, SHIFT)
    cv2.polylines(img, [pts], False, col, thick, cv2.LINE_AA, SHIFT)


def _circle(img, c, r, color, thick, edge=True):
    a = (255,) if img.shape[2] == 4 else ()
    ci = tuple(int(v) for v in c)
    ri = int(round(r * SCALE))
    if edge:
        cv2.circle(img, ci, ri, EDGE + a, thick + 2, cv2.LINE_AA, SHIFT)
    cv2.circle(img, ci, ri, tuple(color) + a, thick, cv2.LINE_AA, SHIFT)


def draw_guidance(img: np.ndarray, g: Guidance, offset=(0, 0), thickness: int = 2,
                  show_pockets: bool = False) -> None:
    """Draw onto img (BGR or BGRA-premultiplied, transparent black for overlay).
    offset: image px of img's top-left corner in captured-frame coordinates."""
    t = g.table
    off = np.asarray(offset, float)
    pr = g.prediction
    R_img = g.R_px
    _poly(img, _pts(t, pr.cue.points, off), AIM, thickness)
    if pr.ghost is not None:
        gc = _pts(t, [pr.ghost], off)[0]
        _circle(img, gc, R_img, AIM, thickness)
        if pr.object_path is not None:
            _poly(img, _pts(t, pr.object_path.points, off), OBJECT, thickness + 1)
            if pr.object_path.pocket:
                pk = next(p for p in t.pockets if p.id == pr.object_path.pocket)
                _circle(img, _pts(t, [pk.center], off)[0], R_img * 1.25, POT, thickness + 1)
        if pr.cue_after is not None:
            _poly(img, _pts(t, pr.cue_after.points, off), CUE_AFTER, max(1, thickness - 1))
    elif pr.cue.pocket:
        pk = next(p for p in t.pockets if p.id == pr.cue.pocket)
        _circle(img, _pts(t, [pk.center], off)[0], R_img * 1.25, (60, 60, 255), thickness + 1)
    if show_pockets:
        for pk in t.pockets:
            c = _pts(t, [pk.center], off)[0]
            r = pk.radius * t.px_per_unit(pk.center)
            _circle(img, c, r, (255, 0, 255) if pk.detected else (128, 0, 128), 1, edge=False)


def draw_debug(img: np.ndarray, scene, guidance: Guidance | None = None) -> np.ndarray:
    """BGR debug view: cushion quad, pockets, balls with kinds, aim."""
    out = img.copy()
    if scene.table is None:
        cv2.putText(out, "no table", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
        return out
    t = scene.table
    q = np.round(t.corners_px * SCALE).astype(np.int32)
    cv2.polylines(out, [q], True, (255, 0, 255), 1, cv2.LINE_AA, SHIFT)
    colours = {"cue": (255, 255, 255), "eight": (60, 60, 60), "solid": (0, 165, 255), "stripe": (255, 120, 0),
               "ball": (200, 200, 200)}
    for b in scene.balls:
        _circle(out, np.round(b.center * SCALE), b.radius, colours[b.kind], 1, edge=False)
        cv2.drawMarker(out, tuple(int(v) for v in np.round(b.center)), (0, 0, 255), cv2.MARKER_CROSS, 6, 1)
    if guidance is not None:
        draw_guidance(out, guidance, show_pockets=True)
    else:
        for pk in t.pockets:
            c = _pts(t, [pk.center], (0, 0))[0]
            _circle(out, c, pk.radius * t.px_per_unit(pk.center), (255, 0, 255), 1, edge=False)
    return out
