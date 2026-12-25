import json
import math
import os

import cv2
import numpy as np
import torch

from model import FIND, FIND_CH, KINDS, READ, READ_BOX, READ_CH, STRIDE


def hmap(H, p):
    q = np.c_[np.atleast_2d(p), np.ones(len(np.atleast_2d(p)))] @ H.T
    return q[:, :2] / q[:, 2:3]


def long_first(q):
    """Nose corners starting with a long side, as seen on screen."""
    q = np.asarray(q, float)
    a = np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[3] - q[2])
    b = np.linalg.norm(q[2] - q[1]) + np.linalg.norm(q[0] - q[3])
    return q if a >= b else np.roll(q, -1, 0)


def splat(m, x, y, sig):
    """Unit-peak gaussian; the peak cell is exactly 1."""
    h, w = m.shape
    cx, cy = int(x), int(y)
    if not (0 <= cx < w and 0 <= cy < h):
        return
    k = int(3 * sig) + 1
    x0, x1, y0, y1 = max(0, cx - k), min(w, cx + k + 1), max(0, cy - k), min(h, cy + k + 1)
    gx, gy = np.meshgrid(np.arange(x0, x1) - cx, np.arange(y0, y1) - cy)
    np.maximum(m[y0:y1, x0:x1], np.exp(-(gx ** 2 + gy ** 2) / (2 * sig * sig)), out=m[y0:y1, x0:x1])


def colour_aug(x):
    """Random brightness, tint and channel order for a whole batch (float, on the GPU)."""
    B = len(x)
    u = lambda lo, hi, *n: torch.rand(B, *n, 1, 1, device=x.device) * (hi - lo) + lo
    on = lambda p: torch.rand(B, 1, 1, 1, device=x.device) < p
    x = torch.where(on(0.6), x * u(0.65, 1.35, 1) + u(-25, 25, 1), x)
    x = torch.where(on(0.4), x * u(0.85, 1.15, 3), x)
    x = torch.where(on(0.1), x[:, torch.randperm(3, device=x.device)], x)
    return x.clamp(0, 255)


def batches(data, size, workers, shuffle):
    """Batches from a few threads. OpenCV releases the GIL, and threads cost
    none of the 1.6 GB that every worker process does."""
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor
    n = len(data)
    idx = np.random.permutation(n) if shuffle else np.arange(n)
    make = lambda k: [torch.stack(c).pin_memory() for c in zip(*(data[int(j)] for j in idx[k:k + size]))]
    with ThreadPoolExecutor(workers) as ex:
        q, ks = deque(), iter(range(0, n - size + 1, size))
        for k in ks:
            q.append(ex.submit(make, k))
            if len(q) > workers + 2:
                yield q.popleft().result()
        while q:
            yield q.popleft().result()


class Boards(torch.utils.data.Dataset):
    def __init__(self, root, mode, train=True, val=800):
        self.root, self.mode, self.train = root, mode, train
        rows = [json.loads(r) for r in open(os.path.join(root, "labels.jsonl"))]
        rows.sort(key=lambda r: hash_name(r["image"]))
        rows = rows[val:] if train else rows[:val]
        self.rows = rows if mode == "find" else [r for r in rows if r["lab"]]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        cv2.setNumThreads(1)
        r = self.rows[i]
        rng = np.random.default_rng(None if self.train else i)
        img = cv2.imread(os.path.join(self.root, r["image"]))
        return self.find(rng, img, r["lab"]) if self.mode == "find" else self.read(rng, img, r["lab"])

    def find(self, rng, img, lab):
        H, W = FIND
        h, w = img.shape[:2]
        s = min(W / w, H / h)
        ox, oy = (W - w * s) / 2, (H - h * s) / 2
        M = np.array([[s, 0, ox], [0, s, oy], [0, 0, 1.0]])
        if self.train:
            k = rng.uniform(0.75, 1.25)
            T = np.array([[k, 0, W / 2 * (1 - k) + rng.uniform(-30, 30)], [0, k, H / 2 * (1 - k) + rng.uniform(-30, 30)], [0, 0, 1.0]])
            if rng.random() < 0.5:
                T = np.array([[-1, 0, W], [0, 1, 0], [0, 0, 1.0]]) @ T
            if rng.random() < 0.3:
                T = np.array([[1, 0, 0], [0, -1, H], [0, 0, 1.0]]) @ T
            if rng.random() < 0.25:
                T = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1.0]]) @ T
            M = T @ M
        x = warp(img, M, (W, H), s)
        y = np.zeros((FIND_CH, H // STRIDE, W // STRIDE), np.float32)
        if lab:
            q = (hmap(M, lab["corners"]) + 0.5) / STRIDE - 0.5
            cv2.fillPoly(y[0], [np.round(q * 16).astype(np.int32)], 1.0, cv2.LINE_8, 4)
            for c in q:
                splat(y[1], c[0] + 0.5, c[1] + 0.5, 1.5)
        return tens(x), torch.from_numpy(y)

    def read(self, rng, img, lab):
        H, W = READ
        bx, by, bw, bh = READ_BOX
        dst = np.array([(bx, by), (bx + bw, by), (bx + bw, by + bh), (bx, by + bh)], float)
        q = long_first(lab["corners"])
        if self.train:
            q = np.roll(q, 2 * rng.integers(2), 0)
            if rng.random() < 0.5:
                q = q[[1, 0, 3, 2]]
        side = np.linalg.norm(q[1] - q[0])
        jit = (rng.choice([0.006, 0.02, 0.045]) if self.train else 0.02) * side
        g = q + rng.normal(0, 1, 2) * jit * 0.6 + np.clip(rng.normal(0, 1, (4, 2)), -2, 2) * jit * 0.6
        M = cv2.getPerspectiveTransform(g.astype(np.float32), dst.astype(np.float32)).astype(float)
        x = warp(img, M, (W, H), bw / side)
        h4, w4 = H // STRIDE, W // STRIDE
        cell = lambda p: (hmap(M, p) + 0.5) / STRIDE
        y = np.zeros((3, h4, w4), np.float32)                 # ball, ghost, pocket heat
        at = np.zeros((48, 7), np.float32)                    # per ball: cx, cy (cell), dx, dy, logr, kind, valid
        cuec = None
        n = 0
        for b in lab["balls"]:
            c = cell([b["c"]])[0]
            if not (0 <= c[0] < w4 and 0 <= c[1] < h4) or n >= 48:
                continue
            e = hmap(M, [[b["c"][0] + b["r"], b["c"][1]], [b["c"][0], b["c"][1] + b["r"]]]) - hmap(M, [b["c"]])
            r = math.sqrt(abs(np.linalg.det(e))) / STRIDE
            splat(y[0], c[0], c[1], max(0.6, 0.32 * r))
            at[n] = (int(c[0]), int(c[1]), c[0] - int(c[0]), c[1] - int(c[1]), math.log(max(r, 0.3)), KINDS.index(b["kind"]), 1)
            n += 1
            if b["kind"] == "cue":
                cuec = (c, r)
        if lab["ghost"]:
            splat(y[1], *cell([lab["ghost"]])[0], 0.9)
        for p in lab["pockets"]:
            splat(y[2], *cell([p])[0], 1.2)
        # nose lines: position across, per cell along (cells), -1 = no target
        qc = hmap(M, q) / STRIDE + 0.5 / STRIDE
        lines = np.full((4, w4), -1, np.float32)
        for k, (i, j, ax, m, lim) in enumerate(((0, 1, 0, w4, h4), (3, 2, 0, w4, h4), (0, 3, 1, h4, w4), (1, 2, 1, h4, w4))):
            a, b = qc[i], qc[j]
            t = np.arange(m) + 0.5
            v = a[1 - ax] + (t - a[ax]) / (b[ax] - a[ax] + 1e-9) * (b[1 - ax] - a[1 - ax])
            ok = (t > min(a[ax], b[ax]) + 2) & (t < max(a[ax], b[ax]) - 2) & (v > 0.6) & (v < lim - 0.6)
            lines[k, :m][ok] = v[ok]
        aim = np.zeros(6, np.float32)                         # cx, cy, r, ux, uy, state (0 none, 1 no cue ball, 2 seen)
        if cuec is None:
            aim[5] = 1
        else:
            aim[:3] = (*cuec[0], max(cuec[1], 0.8))
            if lab["angle"] is not None:
                cb = next(b["c"] for b in lab["balls"] if b["kind"] == "cue")
                v = np.diff(hmap(M, [cb, [cb[0] + math.cos(lab["angle"]), cb[1] + math.sin(lab["angle"])]]), axis=0)[0]
                v /= np.linalg.norm(v)
                aim[3:] = (*v, 2)
        return tens(x), torch.from_numpy(y), torch.from_numpy(at), torch.from_numpy(lines), torch.from_numpy(aim)


def hash_name(s):
    import zlib
    return zlib.crc32(s.encode())


def warp(img, M, size, scale):
    """Perspective warp with a pre-shrink so small balls don't alias."""
    if scale < 0.6:
        k = max(scale * 1.25, 0.05)
        img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        M = M @ np.array([[1 / k, 0, 0.5 / k - 0.5], [0, 1 / k, 0.5 / k - 0.5], [0, 0, 1.0]])
    return cv2.warpPerspective(img, M, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(114, 114, 114))


def tens(x):
    return torch.from_numpy(x.transpose(2, 0, 1).copy())
