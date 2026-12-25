"""Training batches made on the GPU from the packed frames (see pack.py)."""
import math
import os
import queue
import threading

import numpy as np
import torch
import torch.nn.functional as F

from model import FIND, READ, READ_BOX, STRIDE
from pack import FS, RB, RH, RW


def bgr(yuv, h, w):
    """I420 bytes (B, h*3/2, w) -> float BGR 0..255 (B, 3, h, w)."""
    B = len(yuv)
    y = yuv[:, :h].float()[:, None]
    uv = yuv[:, h:].reshape(B, 2, h // 2, w // 2).float() - 128
    uv = F.interpolate(uv, size=(h, w), mode="bilinear", align_corners=False)
    y = 1.164 * (y - 16)
    u, v = uv[:, :1], uv[:, 1:]
    return torch.cat([y + 2.018 * u, y - 0.391 * u - 0.813 * v, y + 1.596 * v], 1).clamp(0, 255)


def homography(src, dst):
    """Batched 4-point perspective transform, src -> dst, both (B, 4, 2)."""
    B = len(src)
    x, y = src[..., 0], src[..., 1]
    u, v = dst[..., 0], dst[..., 1]
    o, z = torch.ones_like(x), torch.zeros_like(x)
    A = torch.cat([torch.stack([x, y, o, z, z, z, -u * x, -u * y], -1), torch.stack([z, z, z, x, y, o, -v * x, -v * y], -1)], 1)
    k = torch.linalg.solve(A, torch.cat([u, v], 1)[..., None])[..., 0]
    return torch.cat([k, k.new_ones(B, 1)], 1).view(B, 3, 3)


def tf(M, p):
    """Apply (B,3,3) to points (B,N,2)."""
    q = torch.cat([p, torch.ones_like(p[..., :1])], -1) @ M.transpose(1, 2)
    return q[..., :2] / q[..., 2:]


def warp(img, M, h, w):
    """Resample img (B,3,H,W) so that out(M p) = img(p); pixel centres at integers."""
    B, _, H, W = img.shape
    gy, gx = torch.meshgrid(torch.arange(h, device=img.device, dtype=torch.float64), torch.arange(w, device=img.device, dtype=torch.float64), indexing="ij")
    p = tf(torch.linalg.inv(M), torch.stack([gx, gy], -1).view(1, -1, 2).expand(B, -1, -1))
    g = torch.stack([(2 * p[..., 0] + 1) / W - 1, (2 * p[..., 1] + 1) / H - 1], -1).view(B, h, w, 2).float()
    return F.grid_sample(img - 114, g, mode="bilinear", align_corners=False) + 114


def splat(c, sig, h, w):
    """(B,N,2) cell positions (nan = none), sig (B,N): unit-peak gaussians, peak cell exactly 1."""
    ok = torch.isfinite(c).all(-1) & (c[..., 0] >= 0) & (c[..., 0] < w) & (c[..., 1] >= 0) & (c[..., 1] < h)
    i = torch.where(ok[..., None], c, torch.full_like(c, -1e4)).floor()
    gx = (torch.arange(w, device=c.device)[None, None] - i[..., :1]).float()
    gy = (torch.arange(h, device=c.device)[None, None] - i[..., 1:]).float()
    s = (2 * sig * sig)[..., None].float()
    return (torch.exp(-gy ** 2 / s)[..., :, None] * torch.exp(-gx ** 2 / s)[..., None, :]).amax(1)


class Packed:
    def __init__(self, roots, mode, train=True, val=800, dev="cuda"):
        """roots: one or more packed folders, comma separated. The first `val` frames of the first are held back."""
        self.mode, self.train, self.dev = mode, train, dev
        self.pix, ids, lab, base = [], [], [], 0
        for i, root in enumerate(roots.split(",")):
            z = np.load(os.path.join(root, "labels.npz"))
            n = len(z["ri"])
            m = n if mode == "find" else len(z["balls"])
            self.pix.append((base, np.memmap(os.path.join(root, mode + ".yuv"), np.uint8, "r", shape=(m, FS * 3 // 2, FS) if mode == "find" else (m, RH * 3 // 2, RW))))
            k = np.arange(n)[val if i == 0 else 0:] if train else np.arange(n)[:val if i == 0 else 0]   # packed in hashed order
            if mode == "read":
                k = z["ri"][k]
                k = k[k >= 0]
            ids.append(k + base)
            lab.append({q: z[q] for q in (("fq",) if mode == "find" else ("balls", "pockets", "ghost", "aim"))})
            base += m
        self.ids = np.concatenate(ids)
        self.lab = {q: torch.from_numpy(np.concatenate([l[q] for l in lab])).to(dev) for q in lab[0]}

    def pixels(self, k):
        out = np.empty((len(k),) + self.pix[0][1].shape[1:], np.uint8)
        at = np.searchsorted([b for b, _ in self.pix], k, "right") - 1
        for i, (b, m) in enumerate(self.pix):
            s = at == i
            if s.any():
                out[s] = m[k[s] - b]
        return out

    def batches(self, size):
        """Endless when training. One thread reads ahead from disk."""
        q = queue.Queue(6)
        stop = threading.Event()

        def feed():
            while not stop.is_set():
                ids = np.random.permutation(self.ids) if self.train else self.ids
                for a in range(0, len(ids) - size + 1, size):
                    k = np.sort(ids[a:a + size])
                    item = (k, torch.from_numpy(self.pixels(k)).pin_memory())
                    while not stop.is_set():
                        try:
                            q.put(item, timeout=0.5)
                            break
                        except queue.Full:
                            pass
                    if stop.is_set():
                        return
                if not self.train:
                    q.put(None)
                    return
        threading.Thread(target=feed, daemon=True).start()
        try:
            while (it := q.get()) is not None:
                k = torch.from_numpy(it[0]).to(self.dev)
                x = it[1].to(self.dev, non_blocking=True)
                yield self.find(k, x) if self.mode == "find" else self.read(k, x)
        finally:
            stop.set()

    def _rand(self, B, *n):
        return torch.rand(B, *n, device=self.dev, dtype=torch.float64)

    @torch.no_grad()
    def find(self, k, x):
        B, (H, W) = len(k), FIND
        img = bgr(x, FS, FS)
        s = W / FS
        M = torch.zeros(B, 3, 3, device=self.dev, dtype=torch.float64)
        M[:, 0, 0] = M[:, 1, 1] = s
        M[:, 0, 2] = M[:, 1, 2] = s / 2 - 0.5
        M[:, 2, 2] = 1
        if self.train:
            z = 0.75 + 0.5 * self._rand(B)
            T = torch.zeros_like(M)
            T[:, 0, 0] = T[:, 1, 1] = z
            T[:, 0, 2] = W / 2 * (1 - z) + 60 * self._rand(B) - 30
            T[:, 1, 2] = H / 2 * (1 - z) + 60 * self._rand(B) - 30
            T[:, 2, 2] = 1
            for p, G in ((0.5, [[-1, 0, W - 1], [0, 1, 0], [0, 0, 1]]), (0.3, [[1, 0, 0], [0, -1, H - 1], [0, 0, 1]]), (0.25, [[0, 1, 0], [1, 0, 0], [0, 0, 1]])):
                G = torch.tensor(G, device=self.dev, dtype=torch.float64)
                T = torch.where(self._rand(B, 1, 1) < p, G @ T, T)
            M = T @ M
        out = warp(img, M, H, W)
        h, w = H // STRIDE, W // STRIDE
        q = (tf(M, self.lab["fq"][k].double()) + 0.5) / STRIDE
        gy, gx = torch.meshgrid(torch.arange(h, device=self.dev) + 0.5, torch.arange(w, device=self.dev) + 0.5, indexing="ij")
        n = torch.roll(q, -1, 1) - q
        side = n[..., 0, None, None] * (gy - q[..., 1, None, None]) - n[..., 1, None, None] * (gx - q[..., 0, None, None])
        mask = ((side > 0).all(1) | (side < 0).all(1)).float()                        # nan corners (no table) give 0
        return out, torch.stack([mask, splat(q, torch.full(q.shape[:2], 1.5, device=self.dev), h, w)], 1)

    @torch.no_grad()
    def read(self, k, x):
        B, (H, W) = len(k), READ
        img = bgr(x, RH, RW)
        rx, ry, rw, rh = RB
        bx, by, bw, bh = READ_BOX
        q = torch.tensor([(rx, ry), (rx + rw, ry), (rx + rw, ry + rh), (rx, ry + rh)], device=self.dev, dtype=torch.float64)[None].repeat(B, 1, 1)
        dst = torch.tensor([(bx, by), (bx + bw, by), (bx + bw, by + bh), (bx, by + bh)], device=self.dev, dtype=torch.float64)[None].repeat(B, 1, 1)
        if self.train:
            q = torch.where(self._rand(B, 1, 1) < 0.5, torch.roll(q, 2, 1), q)
            q = torch.where(self._rand(B, 1, 1) < 0.5, q[:, [1, 0, 3, 2]], q)
            jit = torch.tensor([0.006, 0.02, 0.045], device=self.dev, dtype=torch.float64)[torch.randint(3, (B,), device=self.dev)][:, None, None] * rw
        else:
            jit = torch.full((B, 1, 1), 0.02 * rw, device=self.dev, dtype=torch.float64)
            torch.manual_seed(int(k[0]))
        N = lambda *s: torch.randn(*s, device=self.dev, dtype=torch.float64)
        g = q + N(B, 1, 2) * jit * 0.6 + N(B, 4, 2).clamp(-2, 2) * jit * 0.6
        M = homography(g, dst)
        out = warp(img, M, H, W)
        h, w = H // STRIDE, W // STRIDE
        cell = lambda p: (tf(M, p) + 0.5) / STRIDE
        b = self.lab["balls"][k].double()
        ex, ey = torch.tensor([1.0, 0], device=self.dev, dtype=torch.float64), torch.tensor([0, 1.0], device=self.dev, dtype=torch.float64)
        c = cell(b[..., :2])
        u, v = cell(b[..., :2] + b[..., 2:3] * ex) - c, cell(b[..., :2] + b[..., 2:3] * ey) - c
        r = (u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]).abs().sqrt()
        ok = (b[..., 4] >= 0) & (c[..., 0] >= 0) & (c[..., 0] < w) & (c[..., 1] >= 0) & (c[..., 1] < h)
        nan = torch.full_like(c, math.nan)
        i = c.floor()
        at = torch.cat([i, c - i, r.clamp(min=0.3).log()[..., None], b[..., 4:5], ok[..., None].double()], -1)
        at = torch.where(ok[..., None], at, torch.zeros_like(at)).float()
        one = lambda s, n: torch.full((B, n), s, device=self.dev, dtype=torch.float64)
        heat = torch.stack([splat(torch.where(ok[..., None], c, nan), (0.32 * r).clamp(min=0.6), h, w),
                            splat(cell(self.lab["ghost"][k].double()[:, None]), one(0.9, 1), h, w),
                            splat(cell(self.lab["pockets"][k].double()), one(1.2, 6), h, w)], 1)
        qc = cell(q)
        lines = torch.full((B, 4, w), -1.0, device=self.dev)
        for e, (i0, i1, ax, m, lim) in enumerate(((0, 1, 0, w, h), (3, 2, 0, w, h), (0, 3, 1, h, w), (1, 2, 1, h, w))):
            p0, p1 = qc[:, i0], qc[:, i1]
            t = torch.arange(m, device=self.dev, dtype=torch.float64)[None] + 0.5
            a0, a1 = p0[:, ax, None], p1[:, ax, None]
            y = p0[:, 1 - ax, None] + (t - a0) / (a1 - a0 + 1e-9) * (p1[:, 1 - ax, None] - p0[:, 1 - ax, None])
            good = (t > torch.minimum(a0, a1) + 2) & (t < torch.maximum(a0, a1) - 2) & (y > 0.6) & (y < lim - 0.6)
            lines[:, e, :m] = torch.where(good, y, torch.full_like(y, -1)).float()
        cue = (b[..., 4] == 0) & ok
        has = cue.any(1)
        ci = cue.float().argmax(1)
        cc, cr = c[torch.arange(B), ci], r[torch.arange(B), ci].clamp(min=0.8)
        A = self.lab["aim"][k].double()
        d = F.normalize(tf(M, A[:, None, 2:])[:, 0] - tf(M, A[:, None, :2])[:, 0], dim=1)
        seen = torch.isfinite(d).all(1) & has
        aim = torch.zeros(B, 6, device=self.dev, dtype=torch.float64)
        aim[:, :2], aim[:, 2] = cc, cr
        aim[:, 3:5] = torch.where(seen[:, None], d, torch.zeros_like(d))
        aim[:, 5] = torch.where(seen, 2.0, torch.where(has, 0.0, 1.0))
        return out, heat, at, lines, aim.float()
