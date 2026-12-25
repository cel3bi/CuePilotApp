"""python pack.py OUT DATA_DIR...: decode every frame once into two flat files
(the straightened table with a wide margin, and the whole window), so training
needs almost no CPU. All cropping, jitter and labels are then done on the GPU."""
import json
import math
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from dataset import hash_name, hmap, long_first, warp
from model import KINDS

RW, RH, RB = 840, 540, (120, 120, 600, 300)      # reader canvas and where the nose box sits in it
FS = 480                                         # finder canvas
NB = 24


def one(job):
    root, r = job
    img, lab = cv2.imread(os.path.join(root, r["image"])), r["lab"]
    h, w = img.shape[:2]
    s = min(FS / w, FS / h)
    F = np.array([[s, 0, (FS - w * s) / 2], [0, s, (FS - h * s) / 2], [0, 0, 1.0]])
    f = cv2.cvtColor(warp(img, F, (FS, FS), s), cv2.COLOR_BGR2YUV_I420)
    if not lab:
        return f, None, None
    q = long_first(lab["corners"])
    x, y, bw, bh = RB
    M = cv2.getPerspectiveTransform(q.astype(np.float32), np.float32([(x, y), (x + bw, y), (x + bw, y + bh), (x, y + bh)])).astype(float)
    c = cv2.cvtColor(warp(img, M, (RW, RH), bw / np.linalg.norm(q[1] - q[0])), cv2.COLOR_BGR2YUV_I420)
    b = np.zeros((NB, 5), np.float32)
    b[:, 4] = -1
    for i, v in enumerate(lab["balls"][:NB]):
        p = hmap(M, [v["c"], [v["c"][0] + v["r"], v["c"][1]], [v["c"][0], v["c"][1] + v["r"]]])
        b[i] = (*p[0], math.sqrt(abs(np.linalg.det(p[1:] - p[0]))), 0, KINDS.index(v["kind"]))
    pk = np.full((6, 2), np.nan, np.float32)
    if lab["pockets"]:
        pk[:len(lab["pockets"])] = hmap(M, lab["pockets"])
    cue = next((v["c"] for v in lab["balls"] if v["kind"] == "cue"), None)
    gh = hmap(M, [lab["ghost"]])[0] if lab["ghost"] else (np.nan, np.nan)
    aim = (np.nan,) * 4
    if cue is not None and lab["angle"] is not None:
        k = 0.05 * np.linalg.norm(q[1] - q[0])       # a point further along the aim line
        aim = (*hmap(M, [cue])[0], *hmap(M, [[cue[0] + k * math.cos(lab["angle"]), cue[1] + k * math.sin(lab["angle"])]])[0])
    return f, c, dict(fq=hmap(F, q), balls=b, pockets=pk, ghost=gh, aim=aim)


def main(out, *roots):
    cv2.setNumThreads(1)
    os.makedirs(out, exist_ok=True)
    jobs = [(d, json.loads(l)) for d in roots for l in open(os.path.join(d, "labels.jsonl"))]
    jobs.sort(key=lambda j: hash_name(j[1]["image"]))
    n, L = len(jobs), {k: [] for k in ("fq", "balls", "pockets", "ghost", "aim", "ri")}
    ff = open(os.path.join(out, "find.yuv"), "wb")
    fr = open(os.path.join(out, "read.yuv"), "wb")
    m = 0
    with ThreadPoolExecutor(6) as ex:
        for a in range(0, n, 96):                       # chunks, so finished frames don't pile up in memory
            for f, c, l in ex.map(one, jobs[a:a + 96]):
                ff.write(f.tobytes())
                L["ri"].append(m if l else -1)
                L["fq"].append(l["fq"] if l else np.full((4, 2), np.nan))
                if l:
                    fr.write(c.tobytes())
                    m += 1
                    for k in ("balls", "pockets", "ghost", "aim"):
                        L[k].append(l[k])
            if a % 1920 == 0:
                print(a, "/", n, flush=True)
    np.savez(os.path.join(out, "labels.npz"), **{k: np.asarray(v, np.int64 if k == "ri" else np.float32) for k, v in L.items()})
    print(n, "frames,", m, "with a table")


if __name__ == "__main__":
    main(*sys.argv[1:])
