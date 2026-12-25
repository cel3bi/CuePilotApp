"""Screen-pixel analysis: table, cushions, pockets, balls, cue and aim.

Everything works in image pixels of the captured frame (BGR uint8). The
table detector returns a Table (cushion-nose quad + homography); the ball
detector refines centres to sub-pixel accuracy; the aim detector reads the
cue stick and/or the game's own guide line.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from .geometry import Pocket, Table, default_pockets, table_from_quad, tip_from_hole

# ----------------------------------------------------------------- models


@dataclass
class Felt:
    chroma: np.ndarray      # (r, g) chromaticity of the bed cloth
    sigma: float            # chroma spread
    brightness: float       # median B+G+R of the bed
    lab: np.ndarray         # median Lab of the bed


@dataclass
class Ball:
    center: np.ndarray      # image px
    radius: float           # image px
    kind: str = "ball"      # cue | eight | solid | stripe | ball
    white: float = 0.0
    dark: float = 0.0
    fit_rms: float = 0.0
    rays: int = 0


@dataclass
class Aim:
    angle: float            # image radians, direction the cue ball will travel
    source: str             # stick | guide | stick+guide
    confidence: float
    stick_tip: np.ndarray | None = None
    length: float = 0.0
    stick: float | None = None      # the stick's own angle, before any correction
    shift: np.ndarray | None = None  # px from the measured cue ball to the line it runs on

    def start(self, c) -> np.ndarray:
        return np.asarray(c, float) + (0 if self.shift is None else self.shift)


@dataclass
class Scene:
    table: Table | None
    felt: Felt | None = None
    balls: list[Ball] = field(default_factory=list)
    cue_index: int | None = None
    aim: Aim | None = None
    timings: dict = field(default_factory=dict)
    kinds: list | None = None       # per ball, two-colour sets mapped to solid/stripe
    names: dict | None = None       # what the two sides are called

    @property
    def cue_ball(self) -> Ball | None:
        return None if self.cue_index is None else self.balls[self.cue_index]


# ----------------------------------------------------------- table finding


def _chroma(img: np.ndarray):
    f = img.astype(np.float32)
    s = f.sum(axis=2) + 1.0
    return f[..., 2] / s, f[..., 1] / s, s


def find_felt_region(img: np.ndarray):
    """Return (mask_small, scale, felt-colour Lab) of the most table-like
    uniform colour region, or None."""
    h, w = img.shape[:2]
    s = 480.0 / max(h, w)
    small = cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    feat = (lab * np.array([0.35, 1.0, 1.0], np.float32)).reshape(-1, 3)
    rng = np.random.default_rng(7)
    sample = feat[rng.choice(len(feat), min(len(feat), 12000), replace=False)]
    k = 8
    _, _, centers = cv2.kmeans(sample, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 25, 0.5),
                               2, cv2.KMEANS_PP_CENTERS)
    d = ((feat[:, None, :] - centers[None]) ** 2).sum(-1)
    labels = d.argmin(1).reshape(sh, sw)
    best = None
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    ko = max(5, int(0.025 * min(sh, sw)) | 1)
    kopen = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ko, ko))
    chroma_ab = lab[..., 1:3]
    for c in range(k):
        m = (labels == c).astype(np.uint8)
        if m.sum() < 0.02 * sh * sw:
            continue
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kern)
        n, cc, st, _ = cv2.connectedComponentsWithStats(m, connectivity=4)
        if n < 2:
            continue
        seed = (cc == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
        # regrow by chroma so a vignette split by k-means rejoins the bed
        pix = lab[seed > 0]
        med = np.median(pix, axis=0)
        dab0 = np.hypot(pix[:, 1] - med[1], pix[:, 2] - med[2])
        tol = float(np.clip(3.0 * 1.4826 * np.median(dab0), 6.0, 14.0))
        dab = np.hypot(chroma_ab[..., 0] - med[1], chroma_ab[..., 1] - med[2])
        dl = lab[..., 0] - med[0]
        grow = ((dab < tol) & (dl > -55) & (dl < 40)).astype(np.uint8)
        grow = cv2.morphologyEx(grow, cv2.MORPH_CLOSE, kern)
        # cut thin attachments (cue sticks, lines, bars) before judging the shape
        grow = cv2.morphologyEx(grow, cv2.MORPH_OPEN, kopen)
        n, cc, st, _ = cv2.connectedComponentsWithStats(grow, connectivity=4)
        if n < 2:
            continue
        overlap = np.bincount(cc[seed > 0].ravel(), minlength=n)
        overlap[0] = 0
        i = int(np.argmax(overlap))
        if i == 0:
            continue
        comp = (cc == i).astype(np.uint8)
        cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnt = max(cnts, key=cv2.contourArea)
        filled = cv2.contourArea(cnt)
        if filled < 0.03 * sh * sw:
            continue
        (_, _), (rw, rh), _ = cv2.minAreaRect(cnt)
        if min(rw, rh) < 8:
            continue
        rect_fill = filled / (rw * rh)
        ar = max(rw, rh) / min(rw, rh)
        ar_score = np.exp(-0.5 * ((ar - 2.0) / 0.4) ** 2)
        own = st[i, cv2.CC_STAT_AREA] / filled
        x, y, bw, bh = st[i, :4]
        touches = (x <= 1) + (y <= 1) + (x + bw >= sw - 1) + (y + bh >= sh - 1)
        # a table sits inside the window with rails around it; the backdrop touches the edges
        edge_pen = (1.0, 0.5, 0.06, 0.02, 0.01)[int(touches)]
        score = filled * rect_fill ** 3 * ar_score * min(1.0, own / 0.6) * edge_pen
        chroma = np.hypot(med[1] - 128, med[2] - 128)
        score *= 0.6 + 0.4 * min(1.0, chroma / 20.0)
        if best is None or score > best[0]:
            best = (score, comp, med)
    if best is None:
        return None
    _, comp, med = best
    return comp, s, med


def _fit_line_ransac(pts: np.ndarray, tol: float, iters: int = 200, rng=None, min_frac: float = 0.35):
    rng = rng or np.random.default_rng(3)
    n = len(pts)
    if n < 4:
        return None
    best_in = None
    for _ in range(iters):
        i, j = rng.choice(n, 2, replace=False)
        d = pts[j] - pts[i]
        nd = np.linalg.norm(d)
        if nd < 1e-6:
            continue
        nrm = np.array([-d[1], d[0]]) / nd
        res = np.abs((pts - pts[i]) @ nrm)
        inl = res < tol
        if best_in is None or inl.sum() > best_in.sum():
            best_in = inl
    if best_in is None or best_in.sum() < max(4, min_frac * n):
        return None
    p = pts[best_in]
    c = p.mean(axis=0)
    _, _, vt = np.linalg.svd(p - c)
    return c, vt[0], best_in.mean()


def _intersect(l1, l2):
    (p, d), (q, e) = l1, l2
    A = np.array([d, -e]).T
    if abs(np.linalg.det(A)) < 1e-9:
        return None
    t = np.linalg.solve(A, q - p)
    return p + t[0] * d


def _bilinear(img: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    return cv2.remap(img, xs.astype(np.float32), ys.astype(np.float32), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)


def find_cushion_lines(img: np.ndarray, rough: np.ndarray, lab_full: np.ndarray, bed_lab: np.ndarray):
    """Refine each side of a rough felt quad to the cushion nose.

    Scans inward-normal profiles and takes the first sharp colour step met
    when walking from the bed outwards.
    """
    q = rough
    c = q.mean(axis=0)
    short = min(np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[1]))
    lines = []
    span_in = 0.14 * short
    span_out = 0.05 * short
    step = 0.5
    offs = np.arange(-span_in, span_out, step)
    strip = np.arange(-2.0, 2.01, 1.0)
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        side = b - a
        slen = np.linalg.norm(side)
        u = side / slen
        nrm = np.array([-u[1], u[0]])
        if (c - a) @ nrm > 0:
            nrm = -nrm  # outward
        long_side = slen > 1.4 * short
        if long_side:
            ts = np.r_[np.linspace(0.12, 0.40, 14), np.linspace(0.60, 0.88, 14)]
        else:
            ts = np.linspace(0.22, 0.78, 20)
        pts = []
        bases = a[None, :] + side[None, :] * ts[:, None]
        # (samples, strip, offsets, 2): a strip of 5 parallel profiles per sample
        P = (bases[:, None, None, :] + offs[None, None, :, None] * nrm + strip[None, :, None, None] * u)
        ns = len(ts)
        flat = P.reshape(ns * len(strip), len(offs), 2)
        allprof = _bilinear(lab_full, flat[..., 0], flat[..., 1]).reshape(ns, len(strip), len(offs), 3).mean(axis=1)
        sids = []
        mags = []
        for si, (t, base, prof) in enumerate(zip(ts, bases, allprof)):
            k = 3
            cs = np.cumsum(np.r_[np.zeros((1, 3)), prof], axis=0)
            m = len(prof)
            idx = np.arange(k, m - k)
            inner = (cs[idx] - cs[idx - k]) / k
            outer = (cs[idx + k] - cs[idx]) / k
            stepmag = np.linalg.norm(outer - inner, axis=1)
            # noise from the inner bed part of the profile
            ref = stepmag[: max(5, len(stepmag) // 3)]
            noise = np.median(ref) + 1.4826 * np.median(np.abs(ref - np.median(ref)))
            thr = max(7.0, 3.5 * noise)
            bed_in = np.linalg.norm((inner - bed_lab) * np.array([0.5, 1, 1]), axis=1) < 22
            good = (stepmag > thr) & bed_in
            look = max(8, int(0.15 * short / step))
            # every sharp edge with cloth on its inner side is a candidate; a run of
            # neighbouring samples is one edge
            jj = np.nonzero(good)[0]
            if len(jj) == 0:
                continue
            runs = np.split(jj, np.nonzero(np.diff(jj) > 1)[0] + 1)
            for run in runs:
                j = int(run[np.argmax(stepmag[run])])
                pj = idx[j]
                # gradual ramps (cushion shadows, vignettes) are not edges
                # a thin thing lying on the cloth (guide line, cue) has the same
                # colour on both sides; the cushion side never comes back to it
                r1 = max(1, pj - 2 * k)
                ref_in = np.median(prof[max(0, r1 - 12):r1], axis=0)
                # and right at the edge (a cushion shadow there differs from open cloth)
                ref_near = prof[max(0, r1 - 3):r1 + 1].mean(axis=0)
                seg = prof[pj + k + 2:pj + k + 2 + look]
                if len(seg) >= 8 and np.linalg.norm((ref_near - ref_in) * np.array([0.5, 1, 1])) < 7:
                    cs2 = np.cumsum(np.r_[np.zeros((1, 3)), seg], axis=0)
                    win = (cs2[6:] - cs2[:-6]) / 6
                    back = np.linalg.norm((win - ref_in) * np.array([0.5, 1, 1]), axis=1) < 7
                    run8 = np.convolve(back.astype(int), np.ones(8, int), mode="valid")
                    if len(run8) and run8.max() >= 8:
                        continue
                frac = 0.0
                if 0 < j < len(stepmag) - 1:
                    y0, y1, y2 = stepmag[j - 1], stepmag[j], stepmag[j + 1]
                    den = y0 - 2 * y1 + y2
                    if den < -1e-9:
                        frac = float(np.clip(0.5 * (y0 - y2) / den, -0.5, 0.5))
                off = offs[pj] + (frac - 0.5) * step  # boundary sits between samples
                pts.append(base + nrm * off)
                sids.append(si)
                mags.append(float(stepmag[j]))
        if len(pts) < 6:
            return None
        P = np.array(pts)
        S = np.array(sids)
        M = np.array(mags)
        # candidate lines along the side, each with its share of profiles that see it
        def find_lines(tol):
            out = []
            keep = np.ones(len(P), bool)
            for _ in range(5):
                if keep.sum() < 4:
                    break
                f_ = _fit_line_ransac(P[keep], tol=tol, min_frac=min(1.0, 0.25 * ns / keep.sum()))
                if f_ is None:
                    break
                nrm_f = np.array([-f_[1][1], f_[1][0]])
                inl = keep & (np.abs((P - f_[0]) @ nrm_f) <= tol)
                support = len(set(S[inl].tolist())) / ns
                out.append((f_[0], f_[1], support, float(np.median(M[inl]))))
                keep &= ~inl
            return [cd for cd in out if abs(cd[1] @ u) > np.cos(np.radians(4)) and cd[2] >= 0.35]

        cands = find_lines(0.9) or find_lines(1.6)
        if not cands:
            return None
        # the nose runs along the whole rail: among lines most profiles see, with
        # real contrast (not the start of a soft shadow), take the innermost. A
        # cushion top or rail edge further out is just as continuous.
        best = max(cd[2] for cd in cands)
        cmax = max(cd[3] for cd in cands)
        elig = [cd for cd in cands if cd[2] >= min(0.5, best - 0.15) and cd[3] >= 0.4 * cmax]
        fit = min(elig or cands, key=lambda cd: (cd[0] - a) @ nrm)
        lines.append((fit[0], fit[1], fit[2]))
    quad = []
    for i in range(4):
        p = _intersect(lines[i - 1][:2], lines[i][:2])
        if p is None:
            return None
        quad.append(p)
    # corner i is shared by side i-1 and side i -> quad[i] matches rough[i]
    return np.array(quad), [l[2] for l in lines]


def detect_pockets(img: np.ndarray, table: Table, bright: float, start=None) -> None:
    """Locate the dark pocket holes around the cushion quad; updates table.pockets.
    start: pockets to begin from, when something better than the usual spots is known."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    L, W, R = table.L, table.W, table.R
    h, w = gray.shape
    px = table.px_per_unit((L / 2, W / 2))
    dark_thr = min(70.0, 0.4 * bright / 3.0)
    out = []
    for pk in start or default_pockets(L, W, R):
        exp_img = table.to_img(pk.center)
        rad = 0.07 * W * px
        x0, y0 = int(max(0, exp_img[0] - rad)), int(max(0, exp_img[1] - rad))
        x1, y1 = int(min(w, exp_img[0] + rad)), int(min(h, exp_img[1] + rad))
        if x1 - x0 < 5 or y1 - y0 < 5:
            out.append(pk)
            continue
        roi = gray[y0:y1, x0:x1]
        m = (roi < dark_thr).astype(np.uint8)
        n, cc, st, cen = cv2.connectedComponentsWithStats(m)
        best = None
        for j in range(1, n):
            area = st[j, cv2.CC_STAT_AREA]
            if area < 0.5 * (R * px) ** 2:
                continue
            ctr = cen[j] + (x0, y0)
            dist = np.linalg.norm(ctr - exp_img)
            if dist > rad:
                continue
            sc = area / (1 + dist)
            if best is None or sc > best[0]:
                best = (sc, j, area)
        if best is None:
            out.append(pk)
            continue
        _, j, area = best
        comp = (cc == j).astype(np.uint8)
        cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        (cx, cy), rr = cv2.minEnclosingCircle(max(cnts, key=cv2.contourArea))
        eq = np.sqrt(area / np.pi)
        r_img = 0.5 * (rr + eq)
        ctr_t = table.to_table(np.array([cx + x0, cy + y0]))
        r_t = r_img / px
        # sanity: pocket radius between 0.8R and 3.5R
        if not (0.8 * R < r_t < 3.5 * R):
            out.append(pk)
            continue
        side = pk.id[1] == "c"
        off = max(0.0, -ctr_t[1], ctr_t[1] - W) if side else max(0.0, (max(-ctr_t[0], ctr_t[0] - L) + max(-ctr_t[1], ctr_t[1] - W)) / 2)
        out.append(Pocket(pk.id, ctr_t, tip_from_hole(r_t, min(off, 0.95 * r_t), R), True, r_t))
    table.pockets = out
    find_jaws(img, table)


def _cushion_end(c, d) -> float | None:
    """c: colours (places, across, 3), the first three on the cloth side of the
    nose and the rest on the cushion side, walking out of a pocket. The place
    where the cushion starts, or None."""
    bed, cush = np.median(c[:, :3], 1), np.median(c[:, 3:], 1)
    far = d > 0.55 * d[-1]
    look = np.median(cush[far], 0)
    step = np.abs(look - np.median(bed[far], 0)).max()
    if step < 12:                               # cushion and cloth look the same
        return None
    bad = np.flatnonzero(np.abs(cush - look).max(1) >= 0.5 * step)
    # walk back towards the pocket; three wrong places in a row end the cushion
    run = [k for k in bad if k + 2 < len(d) and k + 1 in bad and k + 2 in bad]
    k = run[-1] + 3 if run else 0
    return float(d[k]) if 0 < k < 0.55 * len(d) else None


def find_jaws(img: np.ndarray, table: Table) -> None:
    """Measure where the cushions end at each pocket (pocket.tip)."""
    L, W, R = float(table.L), float(table.W), float(table.R)
    across = np.array([-0.55, -0.4, -0.25, 0.2, 0.3, 0.4]) * R
    seen = {k.id: [] for k in table.pockets}
    for rail in "tblr":
        long = rail in "tb"
        n = np.array({"t": (0, -1), "b": (0, 1), "l": (-1, 0), "r": (1, 0)}[rail], float)
        o = np.array({"t": (0, 0), "b": (0, W), "l": (0, 0), "r": (L, 0)}[rail], float)
        u, size = np.array([1.0, 0.0] if long else [0.0, 1.0]), L if long else W
        for at, way, pid in (((0, 1, rail + "l"), (L, -1, rail + "r"), (L / 2, -1, rail + "c"), (L / 2, 1, rail + "c")) if long
                             else ((0, 1, "t" + rail), (W, -1, "b" + rail))):
            d = np.arange(0, min(9 * R, size / 2 - 3 * R), 0.1 * R)
            if len(d) < 30:
                continue
            p = table.to_img((o + (at + way * d[:, None, None]) * u + across[None, :, None] * n).reshape(-1, 2)).astype(np.float32).reshape(len(d), 6, 2)
            v = _cushion_end(cv2.remap(img, p[..., 0], p[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32), d / R)
            if v is not None:
                seen[pid].append(v)
    for side in (False, True):
        P = [k for k in table.pockets if (k.id[1] == "c") == side]
        every = [v for k in P for v in seen[k.id]]
        hole = float(np.median([k.hole for k in P])) / R
        usual = float(np.median(every)) if len(every) >= 2 + (not side) else None
        for k in P:
            if usual is None:                   # nothing to see: go by the hole
                k.tip = min(k.tip, k.hole + 0.5 * R)
                continue
            v = float(np.mean(seen[k.id])) if len(seen[k.id]) == 2 else usual
            k.tip = max(1.2, min(v if abs(v - usual) < 0.4 else usual, hole + 0.5)) * R


@dataclass
class TableFix:
    table: Table
    felt: Felt
    rough: np.ndarray
    side_support: list
    confidence: float


def detect_table(img: np.ndarray) -> TableFix | None:
    found = find_felt_region(img)
    if found is None:
        return None
    comp, s, _ = found
    cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnt = max(cnts, key=cv2.contourArea).astype(np.float32) / s
    rough = cv2.boxPoints(cv2.minAreaRect(cnt))
    from .geometry import order_quad
    rough = order_quad(rough.astype(float))
    # bed colour from the inner 60% of the rough quad
    lab_full = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    ctr = rough.mean(axis=0)
    inner = ctr + 0.6 * (rough - ctr)
    mask = np.zeros(img.shape[:2], np.uint8)
    cv2.fillConvexPoly(mask, inner.round().astype(np.int32), 1)
    pix = lab_full[mask > 0]
    med = np.median(pix, axis=0)
    dist = np.linalg.norm((pix - med) * (0.5, 1, 1), axis=1)
    keep = dist < max(8.0, 3 * np.median(dist))
    bed_lab = np.median(pix[keep], axis=0)
    res = find_cushion_lines(img, rough, lab_full, bed_lab)
    if res is None:
        return None
    quad, support = res
    table = table_from_quad(quad)
    if not (1.5 < table.L / table.W < 2.6):
        return None
    # felt chroma model
    bgr = img[mask > 0].astype(np.float32)[keep]
    ssum = bgr.sum(axis=1) + 1
    ch = np.c_[bgr[:, 2] / ssum, bgr[:, 1] / ssum]
    cmed = np.median(ch, axis=0)
    cd = np.linalg.norm(ch - cmed, axis=1)
    # floor: a faint UI tint on the cloth must not count as "not felt"
    sigma = max(0.02, 1.4826 * np.median(cd))
    felt = Felt(cmed, float(sigma), float(np.median(ssum)), bed_lab)
    conf = float(np.clip(np.mean(support), 0, 1))
    return TableFix(table, felt, rough, support, conf)


# -------------------------------------------------------------------- balls


def nonfelt_map(roi: np.ndarray, felt: Felt, local_bright: np.ndarray) -> np.ndarray:
    r, g, s = _chroma(roi)
    dc = np.hypot(r - felt.chroma[0], g - felt.chroma[1]) / felt.sigma
    br = s / local_bright
    sc = np.clip((dc - 3.0) / 3.0, 0, 1)
    hi = np.clip((br - 1.3) / 0.35, 0, 1)
    lo = np.clip((0.42 - br) / 0.2, 0, 1)
    return np.maximum(np.maximum(sc, hi), lo).astype(np.float32)


def _local_brightness(roi: np.ndarray, felt: Felt, sigma_px: float) -> np.ndarray:
    h, w = roi.shape[:2]
    f = 4
    small = cv2.resize(roi, (max(1, w // f), max(1, h // f)), interpolation=cv2.INTER_AREA)
    r, g, s = _chroma(small)
    dc = np.hypot(r - felt.chroma[0], g - felt.chroma[1]) / felt.sigma
    m = ((dc < 3) & (s > 0.45 * felt.brightness) & (s < 1.5 * felt.brightness)).astype(np.float32)
    sg = max(1.0, sigma_px / f)
    num = cv2.GaussianBlur(s * m, (0, 0), sg)
    den = cv2.GaussianBlur(m, (0, 0), sg)
    lb = np.where(den > 0.05, num / np.maximum(den, 1e-6), felt.brightness)
    return cv2.resize(lb.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)


def _estimate_radius(mask: np.ndarray, L_px: float, S: np.ndarray | None = None,
                     G: np.ndarray | None = None) -> float | None:
    """Ball radius from the blobs' own edges: from each distance-transform
    peak, cast rays and take where the non-felt score drops below 0.5."""
    m = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    dt = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    rmin, rmax = L_px / 130, L_px / 14
    pk = (dt >= cv2.dilate(dt, np.ones((5, 5), np.uint8))) & (dt > max(2.0, 0.5 * rmin))
    ys, xs = np.nonzero(pk)
    if len(xs) == 0:
        return None
    order = np.argsort(-dt[ys, xs])
    chosen = []
    for i in order:
        p = np.array([xs[i], ys[i]], float)
        if all(np.linalg.norm(p - c) > 0.8 * dt[ys[i], xs[i]] + 2 for c in chosen):
            chosen.append(p)
        if len(chosen) >= 40:
            break
    src = (S if S is not None else m.astype(np.float32))
    ang = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    rs = np.arange(1.0, rmax, 0.5)
    ests = []
    for c in chosen:
        xs_ = c[0] + np.cos(ang)[:, None] * rs[None, :]
        ys_ = c[1] + np.sin(ang)[:, None] * rs[None, :]
        if G is not None:
            # strongest edge on each ray beyond the solid core: shaded ball rims
            # fade into the cloth colour, but the outline is still the sharpest edge
            core = dt[int(c[1]), int(c[0])]
            prof = _bilinear(G, xs_, ys_)
            lo, hi = np.searchsorted(rs, 0.75 * core), np.searchsorted(rs, min(rmax, 2.2 * core + 2))
            if hi - lo < 3:
                continue
            j = prof[:, lo:hi].argmax(axis=1) + lo
            peak = prof[np.arange(len(ang)), j]
            ok = peak > max(10.0, 0.3 * np.median(peak))
            if ok.mean() < 0.4:
                continue
            r = rs[j[ok]]
        else:
            prof = _bilinear(src.astype(np.float32), xs_, ys_)
            below = prof < 0.5
            first = np.where(below.any(axis=1), below.argmax(axis=1), -1)
            ok = first > 0
            if ok.mean() < 0.4:
                continue
            r = rs[first[ok]]
        est = float(np.percentile(r, 35))
        spread = float(np.percentile(r, 65) - np.percentile(r, 20))
        # a ball measures the same in every direction; a cue's width doesn't
        iso = float(np.percentile(r, 85) - np.percentile(r, 10))
        if rmin < est < rmax and spread < 0.25 * est + 1.5 and iso < 0.45 * est + 1.5:
            ests.append(est + (0.0 if G is not None else 0.25))
    if not ests:
        return None
    return float(np.median(ests))


def _hough_radius(roi: np.ndarray, L_px: float) -> float | None:
    """Coarse ball radius: the most common circle size inside the cushions."""
    f = min(1.0, 900.0 / L_px)
    g = cv2.resize(roi, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else roi
    g = cv2.GaussianBlur(cv2.cvtColor(g, cv2.COLOR_BGR2GRAY), (0, 0), 1.0)
    Ls = L_px * f
    c = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT_ALT, dp=1.5, minDist=Ls / 60, param1=60, param2=0.7,
                         minRadius=int(Ls / 130), maxRadius=int(Ls / 14))
    if c is None:
        return None
    cc = c[0]
    hh, ww = g.shape[:2]
    keep = (cc[:, 0] - cc[:, 2] > 2) & (cc[:, 1] - cc[:, 2] > 2) & (cc[:, 0] + cc[:, 2] < ww - 3) & (cc[:, 1] + cc[:, 2] < hh - 3)
    if not keep.any():
        return None
    lr = np.log(cc[keep, 2] / f)
    counts = [(np.sum(np.abs(lr - x) < 0.08), x) for x in lr]
    best = max(counts)[1]
    return float(np.exp(np.median(lr[np.abs(lr - best) < 0.08])))


def _refine_center(S: np.ndarray, c: np.ndarray, R: float, nrays: int = 72):
    ang = np.linspace(0, 2 * np.pi, nrays, endpoint=False)
    rs = np.arange(0.45 * R, 1.7 * R, 0.25)
    dx, dy = np.cos(ang)[:, None], np.sin(ang)[:, None]
    xs = c[0] + dx * rs[None, :]
    ys = c[1] + dy * rs[None, :]
    prof = _bilinear(S, xs, ys)
    above = prof >= 0.5
    pts = []
    for k in range(nrays):
        a = above[k]
        if not a[0]:
            continue
        idx = np.nonzero(~a)[0]
        if len(idx) == 0:
            continue
        j = idx[0]
        p0, p1 = prof[k, j - 1], prof[k, j]
        t = (p0 - 0.5) / max(p0 - p1, 1e-6)
        r = rs[j - 1] + t * (rs[j] - rs[j - 1])
        if 0.7 * R < r < 1.35 * R:
            pts.append((xs[k, 0] + (r - rs[0]) * dx[k, 0], ys[k, 0] + (r - rs[0]) * dy[k, 0]))
    if len(pts) < 12:
        return c, R, len(pts), 99.0
    P = np.array(pts)
    keep = np.ones(len(P), bool)
    for _ in range(3):
        Q = P[keep]
        A = np.c_[Q, np.ones(len(Q))]
        bvec = -(Q ** 2).sum(axis=1)
        sol, *_ = np.linalg.lstsq(A, bvec, rcond=None)
        cx, cy = -sol[0] / 2, -sol[1] / 2
        rr = np.sqrt(max(cx * cx + cy * cy - sol[2], 1e-6))
        res = np.abs(np.hypot(P[:, 0] - cx, P[:, 1] - cy) - rr)
        mad = 1.4826 * np.median(res[keep])
        new = res < max(0.8, 2.5 * mad)
        if new.sum() < 10 or (new == keep).all():
            keep = new if new.sum() >= 10 else keep
            break
        keep = new
    Q = P[keep]
    A = np.c_[Q, np.ones(len(Q))]
    sol, *_ = np.linalg.lstsq(A, -(Q ** 2).sum(axis=1), rcond=None)
    cx, cy = -sol[0] / 2, -sol[1] / 2
    rr = np.sqrt(max(cx * cx + cy * cy - sol[2], 1e-6))
    rms = float(np.sqrt(np.mean((np.hypot(Q[:, 0] - cx, Q[:, 1] - cy) - rr) ** 2)))
    if np.hypot(cx - c[0], cy - c[1]) > 0.6 * R or not (0.75 * R < rr < 1.3 * R):
        return c, R, len(Q), 99.0
    return np.array([cx, cy]), float(rr), int(keep.sum()), rms


def _classify(roi: np.ndarray, c: np.ndarray, r: float):
    x0, y0 = int(max(0, c[0] - r)), int(max(0, c[1] - r))
    x1, y1 = int(min(roi.shape[1], c[0] + r + 1)), int(min(roi.shape[0], c[1] + r + 1))
    patch = roi[y0:y1, x0:x1].astype(np.float32)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    m = (xx - c[0]) ** 2 + (yy - c[1]) ** 2 <= (0.78 * r) ** 2
    p = patch[m]
    if len(p) == 0:
        return 0.0, 0.0, 0.0
    mx, mn = p.max(axis=1), p.min(axis=1)
    sat = (mx - mn) / np.maximum(mx, 1)
    white = float(np.mean((sat < 0.28) & (mx > 140)))
    dark = float(np.mean(mx < 70))
    colour = float(np.mean((sat > 0.35) & (mx > 60)))
    return white, dark, colour


def _refine_center_grad(G: np.ndarray, c: np.ndarray, R: float, nrays: int = 72):
    """Circle fit on gradient-magnitude peaks along rays (colour-blind)."""
    ang = np.linspace(0, 2 * np.pi, nrays, endpoint=False)
    rs = np.arange(0.7 * R, 1.3 * R, 0.25)
    dx, dy = np.cos(ang)[:, None], np.sin(ang)[:, None]
    xs = c[0] + dx * rs[None, :]
    ys = c[1] + dy * rs[None, :]
    prof = _bilinear(G, xs, ys)
    j = prof.argmax(axis=1)
    peak = prof[np.arange(nrays), j]
    good = (peak > max(12.0, 0.35 * np.median(peak))) & (j > 0) & (j < len(rs) - 1)
    if good.sum() < 0.55 * nrays:
        return None
    r = rs[j]
    P = np.c_[c[0] + np.cos(ang) * r, c[1] + np.sin(ang) * r][good]
    keep = np.ones(len(P), bool)
    for _ in range(3):
        Q = P[keep]
        A = np.c_[Q, np.ones(len(Q))]
        sol, *_ = np.linalg.lstsq(A, -(Q ** 2).sum(axis=1), rcond=None)
        cx, cy = -sol[0] / 2, -sol[1] / 2
        rr = np.sqrt(max(cx * cx + cy * cy - sol[2], 1e-6))
        res = np.abs(np.hypot(P[:, 0] - cx, P[:, 1] - cy) - rr)
        new = res < max(0.8, 2.5 * 1.4826 * np.median(res[keep]))
        if new.sum() < 0.45 * nrays:
            return None
        if (new == keep).all():
            break
        keep = new
    rms = float(np.sqrt(np.mean(res[keep] ** 2)))
    if np.hypot(cx - c[0], cy - c[1]) > 0.5 * R or not (0.85 * R < rr < 1.15 * R) or rms > max(1.0, 0.07 * R):
        return None
    return np.array([cx, cy]), float(rr), int(keep.sum()), rms


def _hough_extra(roi: np.ndarray, play: np.ndarray, R: float, have: list):
    """Circles the colour map missed (balls close to the cloth colour)."""
    if R < 4:
        return []
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    f = float(np.clip(12.0 / R, 0.25, 1.0))
    g = cv2.resize(gray, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else gray
    g = cv2.GaussianBlur(g, (0, 0), 1.0)
    Rs = R * f
    circles = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT_ALT, dp=1.5, minDist=1.6 * Rs, param1=60, param2=0.6,
                               minRadius=int(max(2, 0.8 * Rs)), maxRadius=int(np.ceil(1.25 * Rs)))
    if circles is None:
        return []
    out = []
    for x, y, r in circles[0]:
        c = (np.array([x, y]) + 0.5) / f - 0.5
        xi, yi = int(round(c[0])), int(round(c[1]))
        if not (0 <= yi < play.shape[0] and 0 <= xi < play.shape[1]) or not play[yi, xi]:
            continue
        if any(np.linalg.norm(c - h) < 1.3 * R for h in have):
            continue
        out.append(c)
    return out


def detect_balls(img: np.ndarray, fix: TableFix, R_hint: float | None = None, pockets=None):
    """Coarse detection at reduced scale, then a full-resolution circle fit
    per ball. Returns (balls, cue_index, R_px)."""
    table, felt = fix.table, fix.felt
    q = table.corners_px
    h, w = img.shape[:2]
    x0, y0 = np.floor(q.min(axis=0)).astype(int) - 2
    x1, y1 = np.ceil(q.max(axis=0)).astype(int) + 3
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    roi = img[y0:y1, x0:x1]
    rh, rw = roi.shape[:2]
    L_px = table.L * table.px_per_unit((table.L / 2, table.W / 2))
    if not R_hint:
        # first look at this table: size the balls once at full resolution
        lb_full = _local_brightness(roi, felt, 3 * L_px / 45)
        play_full = np.zeros(roi.shape[:2], np.uint8)
        cv2.fillConvexPoly(play_full, (q - (x0, y0)).round().astype(np.int32), 1)
        play_full = cv2.erode(play_full, np.ones((5, 5), np.uint8))
        S_full = nonfelt_map(roi, felt, lb_full)
        m_full = ((S_full > 0.5) & (play_full > 0)).astype(np.uint8)
        R_s = _estimate_radius(m_full, L_px, S_full)
        R_h = _hough_radius(roi, L_px)
        cands = [r for r in (R_s, R_h) if r]
        if len(cands) == 2 and abs(R_s / R_h - 1) < 0.12:
            cands = [R_s]
        if not cands:
            cands = [L_px / 45]
        if len(cands) == 1:
            R_hint = cands[0]
        else:
            # the two estimates disagree: keep the size that more balls actually fit
            best = None
            for rc in cands:
                res = detect_balls(img, fix, rc, pockets)
                good = sum(1 for b in res[0] if b.fit_rms < 0.06 * rc + 0.5)
                if best is None or good > best[0]:
                    best = (good, res)
            return best[1]
    f = float(np.clip(8.0 / R_hint, 0.2, 1.0))
    small = cv2.resize(roi, (max(1, round(rw * f)), max(1, round(rh * f))), interpolation=cv2.INTER_AREA) if f < 1 else roi
    fx, fy = small.shape[1] / rw, small.shape[0] / rh
    R0s = (R_hint or L_px / 45) * fx
    lb = _local_brightness(small, felt, 3 * R0s)
    S = nonfelt_map(small, felt, lb)
    play = np.zeros(small.shape[:2], np.uint8)
    qs = (q - (x0, y0)) * (fx, fy)
    cv2.fillConvexPoly(play, qs.round().astype(np.int32), 1)
    play = cv2.erode(play, np.ones((3, 3), np.uint8))
    mask = ((S > 0.5) & (play > 0)).astype(np.uint8)
    Rs = R_hint * fx if R_hint else (_estimate_radius(mask, L_px * fx) or R0s)
    k = max(3, int(round(1.2 * Rs)) | 1)
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    dt = cv2.distanceTransform(opened, cv2.DIST_L2, 5)
    peaks = (dt >= cv2.dilate(dt, np.ones((3, 3), np.uint8))) & (dt > 0.6 * Rs)
    ys, xs = np.nonzero(peaks)
    order = np.argsort(-dt[ys, xs])
    centers = []
    for i in order:
        p = np.array([xs[i], ys[i]], float)
        if all(np.linalg.norm(p - c) > 1.45 * Rs for c in centers):
            centers.append(p)
    R = Rs / fx
    balls = []
    pad = int(np.ceil(1.9 * R)) + 2
    for c in centers:
        cf = (c + 0.5) / (fx, fy) - 0.5  # small px centre -> roi px
        lbv = float(lb[int(c[1]), int(c[0])])
        px0, py0 = int(max(0, cf[0] - pad)), int(max(0, cf[1] - pad))
        px1, py1 = int(min(rw, cf[0] + pad + 1)), int(min(rh, cf[1] + pad + 1))
        patch = roi[py0:py1, px0:px1]
        Sp = cv2.GaussianBlur(nonfelt_map(patch, felt, np.float32(lbv)), (0, 0), 0.7)
        cc, rr, nr, rms = _refine_center(Sp, cf - (px0, py0), R)
        if rms > max(1.2, 0.08 * R):
            continue  # no clean circular edge: text, lines, UI marks
        ok = True
        cc = cc + (px0, py0)
        white, dark, colour = _classify(roi, cc, rr if ok else R)
        balls.append(Ball(cc + (x0, y0), rr if ok else R, "ball", white, dark, rms, nr))
    # colour-blind second pass: gradient circles of the expected size
    play_full = np.zeros(roi.shape[:2], np.uint8)
    cv2.fillConvexPoly(play_full, (q - (x0, y0)).round().astype(np.int32), 1)
    play_full = cv2.erode(play_full, np.ones((3, 3), np.uint8))
    have = [b.center - (x0, y0) for b in balls]
    extra = _hough_extra(roi, play_full, R, have)
    pad2 = int(np.ceil(1.5 * R)) + 3
    for c in extra:
        px0, py0 = int(max(0, c[0] - pad2)), int(max(0, c[1] - pad2))
        px1, py1 = int(min(rw, c[0] + pad2 + 1)), int(min(rh, c[1] + pad2 + 1))
        lab_p = cv2.cvtColor(roi[py0:py1, px0:px1], cv2.COLOR_BGR2LAB).astype(np.float32)
        G = np.zeros(lab_p.shape[:2], np.float32)
        for ch in range(3):
            G += cv2.magnitude(cv2.Sobel(lab_p[..., ch], cv2.CV_32F, 1, 0, ksize=3),
                               cv2.Sobel(lab_p[..., ch], cv2.CV_32F, 0, 1, ksize=3))
        G /= 8.0
        fit = _refine_center_grad(G, c - (px0, py0), R)
        if fit is None:
            continue
        cc, rr, nr, rms = fit
        cc = cc + (px0, py0)
        white, dark, colour = _classify(roi, cc, rr)
        balls.append(Ball(cc + (x0, y0), rr, "ball", white, dark, rms, nr))
    # a resting ball lies wholly inside the cushion noses (pocket holes do not)
    px_u = table.px_per_unit((table.L / 2, table.W / 2))
    inside = []
    for b in balls:
        tp = table.to_table(b.center)
        m = 0.7 * b.radius / px_u
        if m <= tp[0] <= table.L - m and m <= tp[1] <= table.W - m:
            inside.append(b)
    balls = inside
    uniq = []
    for b in sorted(balls, key=lambda b: b.fit_rms):
        if all(np.linalg.norm(b.center - u.center) > 1.2 * R for u in uniq):
            uniq.append(b)
    balls = uniq
    if pockets is not None:
        # nothing rests inside a pocket hole; dark holes otherwise read as balls
        keep = []
        for b in balls:
            t = table.to_table(b.center)
            if all(np.linalg.norm(t - pk.center) > 0.92 * pk.hole for pk in pockets if pk.detected):
                keep.append(b)
        balls = keep
    radii = [b.radius for b in balls if b.fit_rms < 1.5]
    R_fit = float(np.median(radii)) if radii else R
    cue = None
    if balls:
        j = int(np.argmax([b.white for b in balls]))
        if balls[j].white > 0.55:
            cue = j
    for i, b in enumerate(balls):
        if i == cue:
            b.kind = "cue"
        elif b.dark > 0.45:
            b.kind = "eight"
        elif 0.2 < b.white < 0.8:
            b.kind = "stripe"
        else:
            b.kind = "solid"
    return balls, cue, R_fit


# ----------------------------------------------------------------- aiming

_LSD = None


def _lsd():
    global _LSD
    if _LSD is None:
        _LSD = cv2.createLineSegmentDetector()
    return _LSD


def _axis_profiles(gray: np.ndarray, c: np.ndarray, dirv: np.ndarray, off: float, t0: float, t1: float, R: float):
    """Cross-sections of a line-like structure along dirv (pointing away from
    the cue ball). Returns (axis points, widths, contrast) per station."""
    nv = np.array([-dirv[1], dirv[0]])
    ts = np.linspace(t0, t1, 9)
    ss = np.arange(-1.6 * R, 1.6 * R + 0.01, 0.5)
    P = c + ts[:, None, None] * dirv + (off + ss)[None, :, None] * nv
    prof = _bilinear(gray, P[..., 0], P[..., 1])
    axis, widths, contrast = [], [], []
    mid = int(np.argmin(np.abs(ss)))
    for k in range(len(ts)):
        pr = prof[k]
        ref = np.median(np.r_[pr[:6], pr[-6:]])
        dv = np.abs(pr - ref)
        peak = dv[max(0, mid - int(0.6 * R / 0.5)):mid + int(0.6 * R / 0.5) + 1].max()
        if peak < 18:
            continue
        thr = max(12.0, 0.45 * peak)
        on = dv > thr
        j = mid
        if not on[j]:
            near = np.nonzero(on)[0]
            if len(near) == 0:
                continue
            j = near[np.argmin(np.abs(near - mid))]
            if abs(j - mid) * 0.5 > 0.6 * R:
                continue
        a = j
        while a > 0 and on[a - 1]:
            a -= 1
        b = j
        while b < len(pr) - 1 and on[b + 1]:
            b += 1
        if a == 0 or b == len(pr) - 1:
            continue  # runs off the profile: not a line
        # sub-sample edges
        def edge(i_in, i_out):
            v0, v1 = dv[i_in] - thr, dv[i_out] - thr
            return ss[i_in] + (ss[i_out] - ss[i_in]) * v0 / max(v0 - v1, 1e-6)
        lo, hi = edge(a, a - 1), edge(b, b + 1)
        widths.append(hi - lo)
        axis.append(c + ts[k] * dirv + (off + (lo + hi) / 2) * nv)
        contrast.append(float(np.median(pr[a:b + 1]) - ref))
    return np.array(axis), np.array(widths), np.array(contrast)


def _refine_stick_axis(gray: np.ndarray, c: np.ndarray, adir: np.ndarray, off: float, hw: float, t0: float,
                       R: float, max_t: float):
    """Second pass along the whole visible stick (felt, rails, frame): the two
    strongest edges near the predicted half-width at each station give an
    axis point; a robust line through them gives the angle."""
    h, w = gray.shape
    nv = np.array([-adir[1], adir[0]])
    step = max(2.0, 0.6 * R)
    ts = np.arange(t0, max_t, step)
    base = c[None, :] + ts[:, None] * adir + off * nv
    inside = (base[:, 0] > 2) & (base[:, 0] < w - 3) & (base[:, 1] > 2) & (base[:, 1] < h - 3)
    if inside.sum() < 6:
        return None
    ts, base = ts[inside], base[inside]
    stop = np.nonzero(~inside)[0]
    win = max(2.0, 0.35 * hw + 1.0)
    ss = np.arange(-hw - win - 1.0, hw + win + 1.0 + 1e-6, 0.25)
    P = base[:, None, :] + ss[None, :, None] * nv
    prof = _bilinear(gray, P[..., 0], P[..., 1])
    prof = cv2.GaussianBlur(prof, (0, 0), sigmaX=2.4, sigmaY=0.01)  # 0.6 px along the profile
    g = np.abs(np.gradient(prof, axis=1))
    pts, tt = [], []
    for k in range(len(ts)):
        def edge(lo, hi):
            m = (ss >= lo) & (ss <= hi)
            idx = np.nonzero(m)[0]
            j = idx[np.argmax(g[k, idx])]
            if g[k, j] < 4.0 or j == 0 or j == len(ss) - 1:
                return None
            y0, y1, y2 = g[k, j - 1], g[k, j], g[k, j + 1]
            den = y0 - 2 * y1 + y2
            frac = 0.5 * (y0 - y2) / den if abs(den) > 1e-9 else 0.0
            return ss[j] + float(np.clip(frac, -0.5, 0.5)) * 0.25
        a = edge(-hw - win, -hw + win)
        b = edge(hw - win, hw + win)
        if a is None or b is None or not (0.5 * hw < (b - a) / 2 < 1.6 * hw):
            continue
        pts.append(base[k] + nv * (a + b) / 2)
        tt.append(ts[k])
    if len(pts) < 6:
        return None
    P = np.array(pts)
    keep = np.ones(len(P), bool)
    for _ in range(4):
        mu = P[keep].mean(axis=0)
        _, _, vt = np.linalg.svd(P[keep] - mu)
        d = vt[0] if vt[0] @ adir > 0 else -vt[0]
        res = np.abs((P - mu) @ np.array([-d[1], d[0]]))
        new = res < max(0.6, 2.5 * 1.4826 * np.median(res[keep]))
        if new.sum() < 6 or (new == keep).all():
            break
        keep = new
    return d, int(keep.sum()), float(np.ptp(np.array(tt)[keep]))


def detect_aim(img: np.ndarray, cue: Ball, R: float, table: Table | None = None, hint: float | None = None,
               tol_deg: float = 9.0) -> Aim | None:
    """Read the aim from the cue stick (behind the ball) and/or a guide line
    (in front of it). Line segments find candidates; cross-section profiles
    give each structure's width and a sub-pixel axis.

    hint: rough direction the ball will travel (from the model). It settles
    which line is the aim; the pixels then give the exact angle."""
    h, w = img.shape[:2]
    half = int(16 * R)
    c = cue.center
    x0, y0 = int(max(0, c[0] - half)), int(max(0, c[1] - half))
    x1, y1 = int(min(w, c[0] + half)), int(min(h, c[1] + half))
    gray = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    f = float(np.clip(10.0 / R, 0.25, 1.0))
    gs = cv2.resize(gray, (max(8, round(gray.shape[1] * f)), max(8, round(gray.shape[0] * f))),
                    interpolation=cv2.INTER_AREA) if f < 1 else gray
    segs = _lsd().detect(gs)[0]
    if segs is None:
        return None
    sx, sy = gray.shape[1] / gs.shape[1], gray.shape[0] / gs.shape[0]
    segs = segs.reshape(-1, 4).astype(float)
    segs = (segs + 0.5) * (sx, sy, sx, sy) - 0.5
    cl = c - (x0, y0)  # cue centre in roi coords
    p, q = segs[:, :2], segs[:, 2:]
    d = q - p
    ln = np.linalg.norm(d, axis=1)
    ok = ln > 1.6 * R
    p, q, d, ln = p[ok], q[ok], d[ok], ln[ok]
    if len(ln) == 0:
        return None
    u = d / ln[:, None]
    nrm = np.c_[-u[:, 1], u[:, 0]]
    perp = np.abs(((cl - p) * nrm).sum(axis=1))
    side = (p + q) / 2 - cl
    keep = (perp < 1.1 * R) & (np.linalg.norm(side, axis=1) > 1.2 * R)
    if not keep.any():
        return None
    p, q, u, ln, side = p[keep], q[keep], u[keep], ln[keep], side[keep]
    flip = (u * side).sum(axis=1) < 0
    u[flip] = -u[flip]
    theta = np.arctan2(u[:, 1], u[:, 0])
    groups = []
    for i in np.argsort(-ln):
        for g in groups:
            if abs(np.angle(np.exp(1j * (theta[i] - g["theta"])))) < np.radians(3):
                g["idx"].append(i)
                break
        else:
            groups.append({"theta": theta[i], "idx": [i]})
    grayf = gray.astype(np.float32)
    gray_full = None
    found = []
    for g in groups:
        idx = np.array(g["idx"])
        if ln[idx].sum() < 2.5 * R:
            continue
        ang = float(np.angle((ln[idx] ** 2 * np.exp(1j * theta[idx])).sum()))
        dirv = np.array([np.cos(ang), np.sin(ang)])
        nv = np.array([-dirv[1], dirv[0]])
        ends = np.r_[p[idx] - cl, q[idx] - cl]
        start = float((ends @ dirv).min())
        reach = float((ends @ dirv).max())
        off = float(np.average(((p[idx] + q[idx]) / 2 - cl) @ nv, weights=ln[idx]))
        t0 = max(start + 0.3 * R, 1.15 * R)
        t1 = min(reach - 0.3 * R, t0 + 12 * R)
        if t1 - t0 < 1.5 * R:
            continue
        axis, widths, contrast = _axis_profiles(grayf, cl, dirv, off, t0, t1, R)
        if len(axis) < 4:
            continue
        mu = axis.mean(axis=0)
        _, sv, vt = np.linalg.svd(axis - mu)
        adir = vt[0] if vt[0] @ dirv > 0 else -vt[0]
        resid = np.abs((axis - mu) @ np.array([-adir[1], adir[0]]))
        if np.median(resid) > max(1.0, 0.1 * R):
            continue
        width = float(np.median(widths))
        off_fit = float((mu - cl) @ np.array([-adir[1], adir[0]]))
        if gray_full is None:
            gray_full = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        if width > 3.0 and width < 2.2 * R:
            ref = _refine_stick_axis(gray_full, c, adir, off_fit, width / 2, t0, R, 60 * R)
            if ref is not None and ref[1] >= len(axis) and abs(np.angle(np.exp(1j * (np.arctan2(ref[0][1], ref[0][0]) - np.arctan2(adir[1], adir[0]))))) < np.radians(1.5):
                adir = ref[0]
        # features that tell a guide line from a cue
        ts_ax = (axis - cl) @ adir
        taper = float(np.polyfit(ts_ax, widths, 1)[0]) if len(widths) >= 4 else 0.0
        pts_img = axis + (x0, y0)
        cols = np.array([img[int(round(y)), int(round(x))] for x, y in pts_img
                         if 0 <= int(round(y)) < h and 0 <= int(round(x)) < w], float)
        mx, mn = cols.max(axis=1), cols.min(axis=1)
        white = bool(np.median(mn) > 160 and np.median(mx - mn) < 60)
        nv2 = np.array([-adir[1], adir[0]])
        end_t = reach
        misses = 0
        t_ = reach
        off_img = c + off_fit * nv2
        while t_ < 90 * R:
            pa = off_img + adir * t_
            if not (1 <= pa[0] < w - 2 and 1 <= pa[1] < h - 2):
                end_t = None  # runs out of the window
                break
            sd = (width / 2 + 0.6 * R) * nv2
            v = _bilinear(gray_full, np.array([[pa[0], pa[0] + sd[0], pa[0] - sd[0]]]),
                          np.array([[pa[1], pa[1] + sd[1], pa[1] - sd[1]]]))[0]
            if abs(v[0] - 0.5 * (v[1] + v[2])) > 18:
                end_t, misses = t_, 0
            else:
                misses += 1
                if misses >= 3:
                    break
            t_ += 0.5 * R
        end_in = None
        if table is not None and end_t is not None:
            e = table.to_table(off_img + adir * end_t)
            end_in = bool(-0.2 * table.R < e[0] < table.L + 0.2 * table.R and -0.2 * table.R < e[1] < table.W + 0.2 * table.R)
        elif end_t is None:
            end_in = False
        guideness = (2.0 * white + (width <= 0.3 * R) + (abs(taper) < 0.01) + (start < 1.7 * R)
                     + (1.5 if end_in else (-1.5 if end_in is False else 0.0)))
        found.append(dict(angle=float(np.arctan2(adir[1], adir[0])), width=width, start=start, reach=reach,
                          contrast=float(np.median(contrast)), n=len(axis), off=off_fit,
                          span=float(np.ptp((axis - mu) @ adir)), white=white, taper=taper, end_in=end_in,
                          g=float(guideness)))
    if not found:
        return None
    if hint is not None:
        turn = lambda a, b: abs(float(np.angle(np.exp(1j * (a - b)))))
        tol = np.radians(tol_deg)
        ahead = [f for f in found if turn(f["angle"], hint) < tol and abs(f["off"]) < 0.4 * R and f["start"] < 3 * R]
        behind = [f for f in found if turn(f["angle"] + np.pi, hint) < tol and abs(f["off"]) < 0.7 * R and f["start"] > 0.5 * R]
        weigh = lambda f: f["span"] * f["n"] * (1 - 0.5 * abs(f["off"]) / R)
        g, st = max(ahead, key=weigh, default=None), max(behind, key=weigh, default=None)
        if g is None and st is None:
            return None
        if g is not None and (st is None or turn(st["angle"] + np.pi, g["angle"]) < np.radians(1.5) or g["span"] > 4 * R):
            ang, src, f_ = g["angle"], "guide" if st is None else "stick+guide", g
        else:
            ang, src, f_ = st["angle"] + np.pi, "stick", st
        ang = float(np.angle(np.exp(1j * ang)))
        tip = None if st is None else c - np.array([np.cos(ang), np.sin(ang)]) * st["start"]
        return Aim(ang, src, float(min(1.0, f_["span"] / (5 * R))), tip, f_["span"])
    # a cue on one side and a guide line on the other: the more guide-like is the guide
    for f in found:
        f["guide"] = f["g"] >= 3.5 and f["start"] < 2.2 * R and abs(f["off"]) < 0.35 * R
    found.sort(key=lambda f: -f["span"] * f["n"])
    for i, f1 in enumerate(found):
        for f2 in found[i + 1:]:
            if abs(np.angle(np.exp(1j * (f1["angle"] - f2["angle"] - np.pi)))) < np.radians(4):
                gi, si = (f1, f2) if f1["g"] >= f2["g"] else (f2, f1)
                gi["guide"], si["guide"] = True, False
    guides = [f for f in found if f["guide"]]
    # a cue points at the ball (small axis offset), starts outside it, and has body
    sticks = [f for f in found if not f["guide"] and max(3.0, 0.18 * R) < f["width"] < 2.2 * R
              and 0.8 * R < f["start"] < 6 * R and abs(f["off"]) < 0.6 * R]
    stick = max(sticks, key=lambda f: f["span"] * f["n"], default=None)
    guide = max(guides, key=lambda f: f["span"] * f["n"], default=None)
    if stick is not None:
        ang = float(np.angle(np.exp(1j * (stick["angle"] + np.pi))))  # the ball leaves away from the stick
        conf = float(min(1.0, stick["span"] / (6 * R)))
        src = "stick"
        if guide is not None and abs(np.angle(np.exp(1j * (guide["angle"] - ang)))) < np.radians(3):
            ang, src, conf = guide["angle"], "stick+guide", 1.0
        tip = c - np.array([np.cos(ang), np.sin(ang)]) * stick["start"]
        return Aim(ang, src, conf, tip, stick["span"])
    if guide is not None:
        return Aim(guide["angle"], "guide", float(min(1.0, guide["span"] / (4 * R))), None, guide["span"])
    return None


# ------------------------------------------------------------------ driver


def _grad_lab(patch: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).astype(np.float32)
    G = np.zeros(lab.shape[:2], np.float32)
    for k in range(3):
        G += cv2.magnitude(cv2.Sobel(lab[..., k], cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(lab[..., k], cv2.CV_32F, 0, 1, ksize=3))
    return G / 8.0


def _rail_edges(img, a, b, n, long: bool, offs):
    """How strong and how continuous an edge is along a rail, for lines
    parallel to a-b at each offset: the median step across the line."""
    ts = np.r_[np.linspace(0.12, 0.42, 14), np.linspace(0.58, 0.88, 14)] if long else np.linspace(0.2, 0.8, 24)
    P = ((a + (b - a) * ts[:, None])[:, None] + offs[None, :, None] * n).astype(np.float32)
    v = cv2.remap(img, P[..., 0], P[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    return np.median(np.linalg.norm(v[:, 3:] - v[:, :-3], axis=2), axis=0)


def rail_look(img, quad) -> np.ndarray:
    """Colours on and just beside the four cushion lines."""
    q = np.asarray(quad, float)
    out = []
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        n = np.array([a[1] - b[1], b[0] - a[0]]) / np.linalg.norm(b - a)
        t = np.linspace(0.08, 0.92, 24)[:, None, None]
        out.append((a + (b - a) * t + np.arange(-3.0, 3.5)[None, :, None] * n).transpose(1, 0, 2))
    p = np.round(np.concatenate(out)).astype(int)              # (28 lines, 24 places)
    h, w = img.shape[:2]
    return img[np.clip(p[..., 1], 0, h - 1), np.clip(p[..., 0], 0, w - 1)].astype(np.int16)


def fit_ball(img, c, r0):
    """(centre, radius, support, rms) of the round outline at c, or None."""
    h, w = img.shape[:2]
    pad = int(math.ceil(1.6 * r0)) + 3
    x0, y0 = max(0, int(c[0]) - pad), max(0, int(c[1]) - pad)
    x1, y1 = min(w, int(c[0]) + pad + 1), min(h, int(c[1]) + pad + 1)
    if x1 - x0 < 6 or y1 - y0 < 6:
        return None
    f = _refine_center_grad(_grad_lab(img[y0:y1, x0:x1]), c - (x0, y0), r0)
    if f is None or np.hypot(*(f[0] + (x0, y0) - c)) >= 0.4 * r0:
        return None
    return f[0] + (x0, y0), f[1], f[2], f[3]


def edge_radius(img, centers, R: float) -> float | None:
    """Ball size over all balls: where the colour is halfway between ball and
    cloth. (A circle fit settles on the steepest shading, a little inside.)"""
    C = np.asarray(centers, float).reshape(-1, 2)
    n, m = len(C), 48
    if n == 0 or R < 3.5:
        return None
    th, k = np.arange(m) * 2 * np.pi / m, np.arange(0.72, 1.45, 0.02)
    X = C[:, 0, None, None] + np.cos(th)[None, :, None] * k * R
    Y = C[:, 1, None, None] + np.sin(th)[None, :, None] * k * R
    v = cv2.remap(img, X.reshape(n * m, -1).astype(np.float32), Y.reshape(n * m, -1).astype(np.float32), cv2.INTER_LINEAR,
                  borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    out = v[:, k > 1.3]
    bed = np.median(out, axis=1)
    d = np.abs(v - bed[:, None]).max(2)
    top = np.median(d[:, (k > 0.78) & (k < 0.92)], axis=1)
    ok = (np.abs(out - bed[:, None]).max((1, 2)) < 22) & (top > 30)
    near = np.stack([np.hypot(X[:, :, -1] - c[0], Y[:, :, -1] - c[1]) for c in C])       # rays that run towards another ball
    near[np.arange(n), np.arange(n)] = np.inf
    ok &= (near.min(0) > 1.5 * R).ravel()
    r = np.full(n * m, np.nan)
    for i in np.flatnonzero(ok):
        j = np.flatnonzero(d[i] >= 0.5 * top[i])
        if len(j) and j[-1] < len(k) - 1:
            j = j[-1]
            r[i] = k[j] + (d[i, j] - 0.5 * top[i]) / max(1e-6, d[i, j] - d[i, j + 1]) * 0.02
    per = [np.nanmedian(q) for q in r.reshape(n, m) if np.isfinite(q).sum() >= 10]
    e = float(np.median(per)) if per else 0.0
    return e * R if 0.95 < e < 1.13 else None                # a ring drawn round the balls, or no clear edge


def place_balls(img, centers, R: float):
    """Exact ball centres, now that the ball size is known: slide a circle of
    that size until it lies on the outline. The first steps go by colour more
    than brightness, because a ball's shaded side can be as dark as its shadow
    and a ring drawn round it brighter than either; the last one goes by
    brightness, which is sharper."""
    C0 = np.asarray(centers, float).reshape(-1, 2)
    C, n, m = C0.copy(), len(C0), 64
    if n == 0 or R < 3.5:
        return C
    a, K = (np.arange(m) + 0.5) * 2 * np.pi / m, 0.6 + 0.025 * np.arange(33)
    U, h, i = np.c_[np.cos(a), np.sin(a)], max(1, int(round(0.7 / (0.025 * R)))), np.arange(n * m)
    A = np.c_[U, np.ones(m)]
    D = C[None] - C[:, None]
    L = np.hypot(D[..., 0], D[..., 1])
    near = (L > 0.5 * R) & (L < 2.35 * R)                    # no reading towards a ball that touches this one
    free = ~(near[:, None] & (np.einsum("ijk,mk->imj", D / np.maximum(L, 1e-9)[..., None], U) > 0.93)).any(2)
    for reach, colour in ((0.14, True), (0.08, True), (0.05, True), (0.04, False)):
        x, y = [(C[:, k, None, None] + U[:, k][None, :, None] * K * R).reshape(n * m, -1).astype(np.float32) for k in (0, 1)]
        v = cv2.remap(img, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        if colour:
            v = 60 * np.log(v + 16)
            mean = v.mean(2, keepdims=True)
            v = np.concatenate([v - mean, 0.3 * mean], 2)
        g = np.zeros(v.shape[:2], np.float32)
        g[:, h:-h] = np.abs(v[:, 2 * h:] - v[:, :-2 * h]).sum(2)
        s = g * np.exp(-0.5 * ((K - 1) / reach) ** 2)
        j = np.clip(s.argmax(1), 1, len(K) - 2)
        p, q, r = s[i, j - 1], s[i, j], s[i, j + 1]
        off = ((K[j] + 0.025 * np.clip(0.5 * (p - r) / np.minimum(p - 2 * q + r, -1e-6), -1, 1) - 1) * R).reshape(n, m)
        g = g[i, j].reshape(n, m)
        w = np.minimum(1, g / np.maximum(30.0, np.median(g, 1))[:, None]) * (g > 18) * free
        ok = (w > 0.3).sum(1) >= 20
        if not ok.any():
            break
        k = w
        for _ in range(5):
            B = A[None] * k[..., None]
            z = np.linalg.solve(B.transpose(0, 2, 1) @ B + np.diag([0.3, 0.3, m * (0.15 / (0.03 * R)) ** 2]),
                                np.einsum("nmk,nm->nk", B, off * k)[..., None])[..., 0]
            e = np.abs(off - z @ A.T)
            t = np.array([np.median(e[b][w[b] > 0.3]) if ok[b] else 1.0 for b in range(n)])
            k = w / np.maximum(1, e / (1.3 * np.maximum(0.1, 1.4826 * t))[:, None]) ** 1.5
        to = C + z[:, :2]
        ok &= np.hypot(*(to - C0).T) <= 0.4 * R
        C[ok] = to[ok]
    return C


def _two_to_one(sides):
    """Of the edges near each side of a rectangle, the four best supported
    together, with a little extra for a table twice as long as wide."""
    n = [np.array([-q[1][1], q[1][0]]) for q in sides[:2]]
    a, b = [np.array([s for s, _ in q[3]]) for q in sides[:4:2]], [np.array([s for s, _ in q[3]]) for q in sides[1:4:2]]
    w = np.abs(np.subtract.outer(*[np.array([p @ n[0] for _, p in q[3]]) for q in sides[:4:2]]))
    l = np.abs(np.subtract.outer(*[np.array([p @ n[1] for _, p in q[3]]) for q in sides[1:4:2]]))
    v = np.add.outer(np.add.outer(*a), np.add.outer(*b)) + 0.3 * np.exp(
        -0.5 * ((l[None, None] / np.maximum(w, 1)[..., None, None] - 2) / 0.025) ** 2)
    i, k, j, m = np.unravel_index(int(np.argmax(v)), v.shape)
    return float(v.max()), [q[3][x][1] for q, x in zip(sides, (i, j, k, m))]


def settle_quad(img: np.ndarray, quad: np.ndarray, R: float):
    """Put cushion lines that rest on nothing onto something visible.
    Returns (quad, True if it's a true rectangle).

    A cushion is a visible edge, so each line may move a cushion's width to
    find one, the nearer the better. And a table seen straight on is a
    rectangle: if one fits what's visible as well as the four free lines do,
    it's the better answer. Most tables are twice as long as wide, which
    settles which of two edges is the cushion's nose and which its back."""
    quad = np.asarray(quad, float)
    far = max(1.6 * R, 0.024 * np.linalg.norm(quad[1] - quad[0]))
    offs = np.arange(-far - 0.75, far + 0.76, 0.5)
    at = offs[:-3] + 0.75
    prior = np.exp(-0.5 * (at / (0.75 * far)) ** 2)
    mid = quad.mean(0)

    def side(i, d=None):
        """(point, direction, support) of the best line, and [(support, point)] of every edge near it"""
        a, b = quad[i], quad[(i + 1) % 4]
        if d is not None:                                  # same middle and length, new direction
            m, h = (a + b) / 2, np.linalg.norm(b - a) / 2 * d
            a, b = m - h, m + h
        u = (b - a) / np.linalg.norm(b - a)
        n = np.array([-u[1], u[0]])
        n = -n if (mid - a) @ n > 0 else n
        e = _rail_edges(img, a, b, n, i % 2 == 0, offs)
        s = e / (e + 2 + 0.1 * e.max() + 1.5 * np.percentile(e, 30)) * prior          # against how rough the picture is there
        k = int(np.argmax(s))
        top = [j for j in range(1, len(s) - 1) if s[j] >= s[j - 1] and s[j] > s[j + 1] and s[j] > 0.15]
        top = sorted(set(top) | {k}, key=lambda j: -s[j])[:6]
        return a + n * at[k], u, float(s[k]), [(float(s[j]), a + n * at[j]) for j in top]

    free = [side(i) for i in range(4)]
    dirs = [f[1] for f in free]
    # turned so that all four should agree
    t = [math.atan2(d[1], d[0]) - i * math.pi / 2 for i, d in enumerate(dirs)]
    s = 1 if abs(math.sin(t[1] - t[0])) < 0.5 and math.cos(t[1] - t[0]) > 0 else -1
    t = [math.atan2(d[1], d[0]) - s * i * math.pi / 2 for i, d in enumerate(dirs)]
    t = [t[0] + math.atan2(math.sin(x - t[0]), math.cos(x - t[0])) for x in t]
    best, flat, score = free, False, sum(q[2] for q in free)
    if max(t) - min(t) < math.radians(8):
        square = round(np.median(t) / (math.pi / 2)) * math.pi / 2
        tries = ([square] if abs(np.median(t) - square) < math.radians(2.5) else []) + t
        for j, x in enumerate(tries):
            r = [side(i, np.array([math.cos(x + s * i * math.pi / 2), math.sin(x + s * i * math.pi / 2)])) for i in range(4)]
            v, pick = _two_to_one(r)
            if v + (0.0 if flat else 0.25) > score:
                # a table is rarely turned on screen, so a turned one has to be clearly better
                best, flat, score = [(p, q[1]) for p, q in zip(pick, r)], True, v + (0.1 if j == 0 and len(tries) > 4 else 0.0)
    out = [_intersect((best[i - 1][0], best[i - 1][1]), (best[i][0], best[i][1])) for i in range(4)]
    if any(p is None for p in out):
        return quad, False
    return (_noses(img, quad, np.array(out)) if flat else np.array(out)), flat


def _twice(q) -> float:
    """1 for a rectangle twice as long as wide, falling to 0 a few percent off."""
    a = np.linalg.norm(q[1] - q[0]) / np.linalg.norm(q[2] - q[1])
    return math.exp(-0.5 * ((a - 2) / 0.025) ** 2)


def _noses(img, quad, rect):
    """Cushions are the same width on all four sides. Where a nose edge and a
    back edge show up the same distance apart all round, the inner one is the
    nose, however faint: cloth-covered cushions barely differ from the bed."""
    L = np.linalg.norm(rect[1] - rect[0])
    far, wide = 0.024 * L + 1, 0.036 * L
    offs = np.arange(-far - 0.75, far + wide + 3, 0.5)
    at = offs[:-3] + 0.75
    m = int((at <= far).sum())
    c, lines, inner, outer = quad.mean(0), [], [], []
    for i in range(4):
        a, b = rect[i], rect[(i + 1) % 4]
        u = (b - a) / np.linalg.norm(b - a)
        n = np.array([-u[1], u[0]])
        n = -n if (c - a) @ n > 0 else n
        k = ((quad[i] + quad[(i + 1) % 4]) / 2 - a) @ n                # measured from the model's own line
        a, b = a + n * k, b + n * k
        e = _rail_edges(img, a, b, n, i % 2 == 0, offs)
        e = e / (e + 1.5 + 1.5 * np.percentile(e, 40))
        inner.append(e[:m] * np.exp(-0.5 * (at[:m] / (0.75 * far)) ** 2))
        outer.append(np.lib.stride_tricks.sliding_window_view(np.pad(e, 2, mode="edge"), 5).max(1))
        lines.append((a, u, n))
    ws = np.arange(int(0.026 * L), int(2 * wide))
    g = np.array([[np.sqrt(inner[i] * outer[i][k:k + m]) for i in range(4)] for k in ws])
    v = g.max(2)
    j = int(np.argmax(v.sum(1)))
    p = [(a + n * at[k], u) for (a, u, n), k in zip(lines, g[j].argmax(1))]
    out = np.array([_intersect(p[i - 1], p[i]) for i in range(4)])
    # surer when it makes the table 2:1, less sure when it already was
    return out if v[j].min() > 0.6 and v[j].sum() + 0.4 * (_twice(out) - _twice(rect)) > 3.4 else rect


def refine_nose(img: np.ndarray, quad: np.ndarray, reach: float = 0.0055, turn: float = 1.5) -> np.ndarray:
    """Slide each cushion line onto the strongest edge within `reach` of the
    table's length. The model already chose the line, so the search is short."""
    side = np.linalg.norm(quad[1] - quad[0])
    d = max(2.0, reach * side)
    offs = np.arange(-d - 1.5, d + 1.51, 0.5)
    f = img.astype(np.float32)
    c0 = quad.mean(0)
    lines = []
    for i in range(4):
        a, b = quad[i], quad[(i + 1) % 4]
        u = (b - a) / np.linalg.norm(b - a)
        n = np.array([-u[1], u[0]])
        n = -n if (c0 - a) @ n > 0 else n
        ts = np.r_[np.linspace(0.12, 0.42, 14), np.linspace(0.58, 0.88, 14)] if i % 2 == 0 else np.linspace(0.2, 0.8, 24)
        P = (a + (b - a) * ts[:, None])[:, None] + offs[None, :, None] * n
        prof = _bilinear(f, P[..., 0], P[..., 1])
        g = np.linalg.norm(prof[:, 3:] - prof[:, :-3], axis=2)         # step over 1.5 px
        o = offs[:-3] + 0.75
        # vote across profiles: the nose is the same offset along the whole rail
        w = np.median(g, axis=0) * np.exp(-0.5 * (o / (0.75 * d)) ** 2)
        k = int(np.argmax(w))
        if w[k] < 6 or k in (0, len(w) - 1):
            lines.append((a, u))
            continue
        lo, hi = max(0, k - 3), min(len(o), k + 4)
        j = g[:, lo:hi].argmax(1) + lo
        ok = g[np.arange(len(ts)), j] > 0.5 * w[k]
        if ok.sum() < 8:
            lines.append((a + n * o[k], u))
            continue
        fr = np.zeros(len(j))
        m = (j > 0) & (j < g.shape[1] - 1)
        y0, y1, y2 = (g[np.arange(len(j)), np.clip(j + q, 0, g.shape[1] - 1)] for q in (-1, 0, 1))
        den = y0 - 2 * y1 + y2
        fr[m & (den < -1e-6)] = np.clip(0.5 * (y0 - y2)[m & (den < -1e-6)] / den[m & (den < -1e-6)], -0.5, 0.5)
        pts = a + (b - a) * ts[:, None] + n * (o[j] + 0.5 * fr)[:, None]
        fit = _fit_line_ransac(pts[ok], tol=0.8, min_frac=0.4)
        if fit is None or abs(fit[1] @ u) < np.cos(np.radians(turn)):
            lines.append((a + n * o[k], u))
        else:
            lines.append((fit[0], fit[1]))
    out = [_intersect(lines[i - 1], lines[i]) for i in range(4)]
    if any(p is None for p in out):
        return quad
    out = np.array(out)
    return out if np.abs(out - quad).max() < 3 * d + 2 else quad


def skip_lip(img: np.ndarray, quad: np.ndarray, R: float) -> np.ndarray:
    """Some tables have a thin bright line drawn along the nose, and its outer
    edge is the stronger one. The cloth stops at the inner edge."""
    wide = 0.15 * R + 4
    offs = np.arange(-wide - 3, 3.01, 0.5)
    c, lines = quad.mean(0), []
    for i in range(4):
        a, b = quad[i], quad[(i + 1) % 4]
        u = (b - a) / np.linalg.norm(b - a)
        n = np.array([-u[1], u[0]])
        n = -n if (c - a) @ n > 0 else n
        ts = np.r_[np.linspace(0.12, 0.42, 14), np.linspace(0.58, 0.88, 14)] if i % 2 == 0 else np.linspace(0.2, 0.8, 24)
        P = ((a + (b - a) * ts[:, None])[:, None] + offs[None, :, None] * n).astype(np.float32)
        v = np.median(cv2.remap(img, P[..., 0], P[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32).mean(2), 0)
        top = v[(offs >= -1.5) & (offs <= -0.5)].max()
        bed, back = np.median(v[offs < -wide]), v[offs >= 1.5].min()
        half, d = (top + bed) / 2, 0.0
        if top - bed > 10 and top - back > 10:
            k = int(np.argmax(np.where((offs >= -1.5) & (offs <= -0.5), v, -1)))      # above half, so the walk moves
            while k > 0 and v[k] > half:
                k -= 1
            if offs[k] > -wide:
                d = offs[k] + 0.5 * (half - v[k]) / (v[k + 1] - v[k])
        lines.append((a + n * d, u))
    out = [_intersect(lines[i - 1], lines[i]) for i in range(4)]
    return quad if any(p is None for p in out) else np.array(out)


@dataclass
class Board:
    """One reading of the board. Never changed after it's made, so the aim
    thread can use it while the next one is being read."""
    table: Table
    raw_quad: np.ndarray            # corners as the model gave them
    balls: list
    cue: int | None
    R: float
    hint: float | None              # rough aim, image radians
    kinds: list                     # per ball, two-colour sets mapped to solid/stripe
    names: dict                     # what the two sides are called
    shape: tuple
    read: object = None
    sure: bool = False              # the hint was checked against the pixels
    rails: np.ndarray | None = None # colours along the cushions, to notice the table moving
    fitted: float = 0.0             # when the cushions were last measured


class Analyzer:
    """Stateful analyzer: finds the board once, re-reads it when it changes,
    and reads the aim on every frame.

    model: "auto" uses the trained recogniser when its files are present and
    falls back to the hand-written detector; True insists on it; False skips it.
    """

    def __init__(self, model="auto"):
        self.net = None
        if model:
            from .boardnet import BoardNet, model_dir
            if model is True or model_dir():
                self.net = BoardNet()
        self.board: Board | None = None
        self.teams = None
        self.hint = None
        self.fix: TableFix | None = None
        self.R: float | None = None
        self.frame_shape = None
        self._check_counter = 0
        self.balls: list[Ball] = []
        self.cue: int | None = None
        self.ball_time = 0.0
        self.cue_patch = None
        self.tilt = 0.0                 # how far a raised stick's picture leans in this game, see aimline.lean
        self.leans: list = []
        self.centred = False            # does the game's guide line start at the ball's centre? see aimline.guide_is_centred
        self.offs: list = []
        self.sizes: list = []           # ball size, every reading of this table
        self.lost = True                # no aim being followed right now: worth a thorough look
        self._rest = 0.0                # when the next one may start

    def reset(self):
        self.board = self.teams = self.hint = None
        self._rest = 0.0
        self.fix = None
        self.R = None
        self.sizes = []
        self.balls, self.cue = [], None

    # ------------------------------------------------------ trained model
    def read_board(self, img: np.ndarray) -> Board | None:
        """Read table, balls and rough aim. None if there's no board."""
        old = self.board if self.board is not None and self.board.shape == img.shape else None
        rails = None if old is None else rail_look(img, old.table.corners_px)
        # a moved cushion changes a whole line of these; a ball or the stick only part of one
        still = old is not None and old.rails is not None and (np.abs(rails - old.rails).max(-1) > 20).mean(1).max() < 0.5
        rd = self.net.read(img, old.raw_quad, 1 if still else 2) if old is not None else None
        if rd is None or rd.line_conf < 0.45:
            f = self.net.find(img)
            rd = self.net.read(img, f[0]) if f is not None else None
        if rd is None or rd.line_conf < 0.3 or (len(rd.balls) == 0 and len(rd.pockets) < 3):
            self.board = None
            return None
        now = time.perf_counter()
        same = still and now - old.fitted < 5 and \
            np.abs(rd.quad - old.raw_quad).max() < 0.02 * np.linalg.norm(old.raw_quad[1] - old.raw_quad[0])
        # sub-pixel centres from the full-resolution outline
        r0 = float(np.median([b[1] for b in rd.balls])) if rd.balls else float(np.linalg.norm(rd.quad[1] - rd.quad[0])) / 45
        if same:
            table, raw = old.table, old.raw_quad
        else:
            table, raw = table_from_quad(skip_lip(img, refine_nose(img, settle_quad(img, rd.quad, r0)[0]), r0)), rd.quad
            if still and np.abs(table.corners_px - old.table.corners_px).max() < 1.0:      # looked again, nothing new
                table, raw, same = old.table, old.raw_quad, True
        balls = []
        h, w = img.shape[:2]
        for c, r, kind, score, probs in rd.balls:
            c = np.asarray(c, float)
            if not (-3 <= c[0] < w + 3 and -3 <= c[1] < h + 3):
                continue
            fit = fit_ball(img, c, r0) if r0 >= 3.5 else None
            b = Ball(c, r0, kind, float(probs[0]), float(probs[1]), 99.0, 0)
            if fit is not None:
                b = Ball(fit[0], fit[1], kind, float(probs[0]), float(probs[1]), fit[3], fit[2])
            balls.append(b)
        fitted = [b.radius for b in balls if b.fit_rms < 1.5]
        R = float(np.median(fitted)) if fitted else r0
        if not same:
            self.sizes = []
        # the balls are one size: settle on the middle of what's been read so far
        self.sizes = self.sizes[-39:] + [edge_radius(img, [b.center for b in balls], R) or R]
        R = float(np.median(self.sizes))
        if same and abs(R / old.R - 1) < 0.02:
            if abs(R / old.R - 1) > 0.002:
                table.R = R / table.px_per_unit((table.L / 2, table.W / 2))
            else:
                R = old.R
        else:
            table.R = R / table.px_per_unit((table.L / 2, table.W / 2))
            seen = default_pockets(table.L, table.W, table.R)
            for p, _ in rd.pockets:                  # start each pocket where the model saw it
                q = np.asarray(table.to_table(p), float)
                k = min(seen, key=lambda k: float(np.hypot(*(k.center - q))))
                if np.hypot(*(k.center - q)) < 2.5 * table.R:
                    k.center = q
            detect_pockets(img, table, float(np.median(img.sum(axis=2)[::16, ::16])), seen)
        for b, c in zip(balls, place_balls(img, [b.center for b in balls], R)):
            # a ball lying still: average the jitter away
            p = None if old is None else next((o.center for o in old.balls if np.hypot(*(o.center - c)) < max(0.8, 0.06 * r0)), None)
            b.center = c if p is None else p + 0.4 * (c - p)
        cue = next((i for i, b in enumerate(balls) if b.kind == "cue"), None)
        if self.teams is None:
            from .teams import Teams
            self.teams = Teams()
        kinds = self.teams(img, balls)
        hint = rd.aim if rd.aim_conf > 0.4 else None
        if cue is not None and self.lost:
            hint = self._rough_aim(img, balls[cue].center, R, hint, self.touching(balls, cue, R), table.corners_px,
                                   [b.center for i, b in enumerate(balls) if i != cue])
        self.board = Board(table, raw, balls, cue, R, hint, kinds, self.teams.names, img.shape, rd, self.lost,
                           old.rails if same else rail_look(img, table.corners_px),
                           old.fitted if same and now - old.fitted < 5 else now)
        self.R, self.balls, self.cue = R, balls, cue
        self.fix = TableFix(table, None, table.corners_px, [rd.line_conf], rd.line_conf)
        self.frame_shape = img.shape
        return self.board

    def read_aim(self, img, board: Board, hint: float | None, slop: float = 7.0) -> Aim | None:
        """Exact aim near a rough direction, or None if no line is there."""
        if hint is None or board.cue is None:
            return None
        from .aimline import chosen, fit_aim, good_guide, guide_is_centred, lean, on_guide, tilt_from
        c, quad = board.balls[board.cue].center, board.table.corners_px
        r = fit_aim(img, c, board.R, hint, slop=slop, quad=quad, tilt=self.tilt, touching=self.touching(board.balls, board.cue, board.R),
                    balls=[b.center for i, b in enumerate(board.balls) if i != board.cue])
        if r is None or r[2] < 0.25 or chosen(r, board.R) < 1.8:
            return None
        angle, source, score, guide, stick = r
        if stick is not None and stick.score > 0.8 and stick.span > 6 * board.R and good_guide(guide, board.R):
            d = math.atan2(math.sin(stick.angle - guide.angle), math.cos(stick.angle - guide.angle))
            x = lean(c, stick.angle, quad)
            if abs(d) < math.radians(4) and (not self.leans or abs(x - self.leans[-1][0]) > 0.01):
                self.leans = self.leans[-59:] + [(x, d)]
                self.tilt = tilt_from(self.leans) or self.tilt
        if source != "stick" and good_guide(guide, board.R):
            p = np.asarray(c, float)
            if all(np.hypot(*(p - q)) > 2 * board.R for q, _ in self.offs):          # one note per place the ball has been
                self.offs = self.offs[-59:] + [(p, (lean(c, guide.angle, quad), guide.offset / board.R))]
                self.centred = guide_is_centred([v for _, v in self.offs])
        return Aim(angle, source, score, stick=None if stick is None else stick.angle, shift=on_guide(r, board.R) if self.centred else None)

    def find_aim(self, img, board: Board) -> Aim | None:
        """Exact aim from the board's rough one.
        None when there's no line to measure: a guess isn't worth drawing."""
        return self.read_aim(img, board, board.hint)

    @staticmethod
    def touching(balls, cue, R) -> bool:
        return any(i != cue and np.hypot(*(b.center - balls[cue].center)) < 2.5 * R for i, b in enumerate(balls))

    def _rough_aim(self, img, c, R, hint, touching, quad, others=()):
        """The model's rough aim, checked against the pixels. If no clear line
        runs that way, look all the way round the ball for one."""
        from .aimline import chosen, fit_aim, good_guide, sweep
        have = 0.0
        if hint is not None:
            r = fit_aim(img, c, R, hint, quad=quad, touching=touching, balls=others)
            if r is not None:
                have = chosen(r, R)
                if have > 6 and (r[1] != "guide" or not touching and good_guide(r[3], R)):
                    return r[0]
                if r[1] == "guide":                         # could be the object ball's path; a stick settles it
                    have *= 0.5
        t = time.perf_counter()
        if t < self._rest:
            return hint
        s = sweep(img, c, R, hint, quad, others)
        self._rest = 4 * time.perf_counter() - 3 * t                # a quarter of the time at most
        if s is None or s[1] <= have + 0.3:
            return hint
        if not touching:                                    # found a steeply raised stick? the guide may be a few degrees off it
            r = fit_aim(img, c, R, s[0], slop=16.0, touching=False, balls=others)
            if r is not None and r[1] == "guide" and good_guide(r[3], R):
                return r[0]
        return s[0]

    def scene(self, board: Board, aim: Aim | None, timings: dict) -> "Scene":
        return Scene(board.table, None, board.balls, board.cue, aim, timings, board.kinds, board.names)

    def _analyze_model(self, img: np.ndarray, want_aim: bool) -> Scene:
        import time
        t0 = time.perf_counter()
        b = self.read_board(img)
        t1 = time.perf_counter()
        if b is None:
            return Scene(None, timings={"total": (t1 - t0) * 1000})
        aim = None
        if want_aim and b.hint is not None and b.cue is not None:
            aim = self.find_aim(img, b)
        self.hint = aim.angle if aim is not None else None
        t2 = time.perf_counter()
        self.ball_time = t2
        return self.scene(b, aim, {"balls": (t1 - t0) * 1000, "aim": (t2 - t1) * 1000, "total": (t2 - t0) * 1000})

    @staticmethod
    def patch(img, board: Board):
        """Small grey cut-out of the cue ball, to notice it moving."""
        b = board.balls[board.cue]
        r = int(board.R * 0.7)
        x, y = int(b.center[0]), int(b.center[1])
        return cv2.cvtColor(img[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1], cv2.COLOR_BGR2GRAY).astype(np.int16)

    @staticmethod
    def moved(a, b) -> bool:
        return a is None or b is None or a.shape != b.shape or np.abs(a - b).mean() > 12

    def _cue_patch(self, img):
        b = self.balls[self.cue]
        r = int(self.R * 0.7)
        x, y = int(b.center[0]), int(b.center[1])
        return cv2.cvtColor(img[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1], cv2.COLOR_BGR2GRAY).astype(np.int16)

    def analyze_live(self, img: np.ndarray, ball_period: float = 0.12) -> Scene:
        """Per-frame entry point: aim every frame, balls when stale or moved.
        (The live app reads the board on its own thread; see session.py.)"""
        import time
        now = time.perf_counter()
        stale = self.fix is None or self.frame_shape != img.shape or self.cue is None or not self.balls
        stale = stale or now - self.ball_time > ball_period or self.moved(self._cue_patch(img), self.cue_patch)
        if not stale:
            t0 = time.perf_counter()
            if self.net is not None:
                # follow the last angle; when the line isn't there any more, look again
                aim = self.read_aim(img, self.board, self.hint, 9.0)
                if aim is not None and aim.confidence >= 0.6:
                    self.hint = aim.angle
                    ms = (time.perf_counter() - t0) * 1000
                    return self.scene(self.board, aim, {"aim": ms, "total": ms})
            else:
                aim = detect_aim(img, self.balls[self.cue], self.R, self.fix.table)
                ms = (time.perf_counter() - t0) * 1000
                return Scene(self.fix.table, self.fix.felt, self.balls, self.cue, aim, {"aim": ms, "total": ms})
        sc = self.analyze(img)
        if self.cue is not None:
            self.cue_patch = self._cue_patch(img)
        return sc

    def _table_still_valid(self, img: np.ndarray) -> bool:
        fix = self.fix
        q = fix.table.corners_px
        c = q.mean(axis=0)
        pts = c + 0.8 * (q - c)
        pts = np.r_[pts, [(pts[0] + pts[1]) / 2, (pts[2] + pts[3]) / 2, c]]
        h, w = img.shape[:2]
        good = 0
        for x, y in pts:
            xi, yi = int(np.clip(x, 0, w - 1)), int(np.clip(y, 0, h - 1))
            patch = img[max(0, yi - 3):yi + 4, max(0, xi - 3):xi + 4].reshape(-1, 3).astype(np.float32)
            s = patch.sum(axis=1) + 1
            ch = np.c_[patch[:, 2] / s, patch[:, 1] / s]
            dc = np.linalg.norm(ch - fix.felt.chroma, axis=1) / fix.felt.sigma
            good += np.mean(dc < 4) > 0.5
        return good >= 4

    def analyze(self, img: np.ndarray, *, want_aim: bool = True) -> Scene:
        import time
        if self.net is not None:
            if self.frame_shape is not None and self.frame_shape != img.shape:
                self.reset()
            return self._analyze_model(img, want_aim)
        t0 = time.perf_counter()
        tm = {}
        if self.fix is None or self.frame_shape != img.shape:
            self.fix = None
        else:
            self._check_counter += 1
            if self._check_counter % 15 == 0 and not self._table_still_valid(img):
                self.fix = None
        if self.fix is None:
            self.fix = detect_table(img)
            self.frame_shape = img.shape
            self.R = None
            tm["table"] = (time.perf_counter() - t0) * 1000
            if self.fix is None:
                return Scene(None, timings=tm)
        fix = self.fix
        t1 = time.perf_counter()
        px = fix.table.px_per_unit((fix.table.L / 2, fix.table.W / 2))
        if self.R is None:
            _, _, R = detect_balls(img, fix, None)
            self.R = R
            fix.table.R = R / px
            detect_pockets(img, fix.table, fix.felt.brightness)
        balls, cue, R = detect_balls(img, fix, self.R, fix.table.pockets)
        if abs(R - self.R) > 0.05 * self.R:
            self.R = R
            fix.table.R = R / px
            detect_pockets(img, fix.table, fix.felt.brightness)
        tm["balls"] = (time.perf_counter() - t1) * 1000
        self.balls, self.cue = balls, cue
        self.ball_time = time.perf_counter()
        aim = None
        if want_aim and cue is not None:
            t2 = time.perf_counter()
            aim = detect_aim(img, balls[cue], self.R, fix.table)
            tm["aim"] = (time.perf_counter() - t2) * 1000
        tm["total"] = (time.perf_counter() - t0) * 1000
        return Scene(fix.table, fix.felt, balls, cue, aim, tm)
