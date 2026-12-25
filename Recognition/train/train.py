"""python train.py PACK OUT --mode read|find [--steps N]   (PACK is made by pack.py)"""
import argparse
import math
import os
import time

import torch
import torch.nn.functional as F

from dataset import colour_aug
from gpu_data import Packed
from model import FIND_CH, READ_CH, BoardNet


def focal(logit, y):
    p = torch.sigmoid(logit).clamp(1e-5, 1 - 1e-5)
    pos = y > 0.999
    loss = torch.where(pos, -(1 - p) ** 2 * p.log(), -(1 - y) ** 4 * p ** 2 * (1 - p).log())
    return loss.sum() / pos.sum().clamp(min=1)


def line_loss(logits, tgt):
    """logits: B, across, along for one side; tgt: B, along (position across, in cells)."""
    lp = F.log_softmax(logits, 1)                  # across is dim 1
    n = lp.shape[1]
    ok = tgt >= 0
    t = (tgt - 0.5).clamp(0, n - 1.001)
    i = t.floor().long()
    f = t - i
    a = lp.gather(1, i[:, None])[:, 0]
    b = lp.gather(1, (i + 1)[:, None])[:, 0]
    return -(((1 - f) * a + f * b) * ok).sum() / ok.sum().clamp(min=1)


def read_loss(o, y, at, lines, aim):
    B, _, H, W = o.shape
    L = dict(ball=focal(o[:, 0], y[:, 0]), ghost=0.5 * focal(o[:, 8], y[:, 1]), pocket=0.3 * focal(o[:, 9], y[:, 2]))
    b, k = (at[..., 6] > 0).nonzero(as_tuple=True)
    if len(b):
        a = at[b, k]
        v = o[b, :, a[:, 1].long(), a[:, 0].long()]
        L["kind"] = F.cross_entropy(v[:, 1:5], a[:, 5].long(), weight=o.new_tensor([2.0, 2.0, 1.0, 1.0]))
        L["off"] = F.l1_loss(v[:, 5:7], a[:, 2:4]) * 2
        L["rad"] = F.l1_loss(v[:, 7], a[:, 4])
    L["line"] = 0.25 * (line_loss(o[:, 10], lines[:, 0, :W]) + line_loss(o[:, 11], lines[:, 1, :W])
                        + line_loss(o[:, 12].transpose(1, 2), lines[:, 2, :H]) + line_loss(o[:, 13].transpose(1, 2), lines[:, 3, :H]))
    gy, gx = torch.meshgrid(torch.arange(H, device=o.device) + 0.5, torch.arange(W, device=o.device) + 0.5, indexing="ij")
    d2 = (gx[None] - aim[:, 0, None, None]) ** 2 + (gy[None] - aim[:, 1, None, None]) ** 2
    m = (d2 <= aim[:, 2, None, None].clamp(min=1.0) ** 2) & (aim[:, 5] != 1)[:, None, None]
    seen = (aim[:, 5] == 2)[:, None, None].expand_as(m)
    L["seen"] = 0.5 * F.binary_cross_entropy_with_logits(o[:, 16][m], seen[m].float()) if m.any() else o.sum() * 0
    ms = m & seen
    if ms.any():
        u = F.normalize(o[:, 14:16], dim=1, eps=1e-4)
        dot = (u * aim[:, 3:5, None, None]).sum(1)
        L["aim"] = 2 * (1 - dot[ms]).mean()
    return L


def find_loss(o, y):
    m = y[:, 0]
    p = torch.sigmoid(o[:, 0])
    dice = 1 - (2 * (p * m).sum((1, 2)) + 1) / (p.sum((1, 2)) + m.sum((1, 2)) + 1)
    return dict(mask=F.binary_cross_entropy_with_logits(o[:, 0], m), dice=dice.mean(), corner=0.3 * focal(o[:, 1], y[:, 1]))


def main():
    torch.set_num_threads(2)
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("out")
    ap.add_argument("--mode", default="read")
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--init", help="weights to start from")
    ap.add_argument("--start", type=int, default=0, help="step those weights were saved at")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.cuda.set_per_process_memory_fraction(0.3)  # leave the card usable for everything else
    torch.backends.cudnn.benchmark = True
    net = BoardNet(READ_CH if a.mode == "read" else FIND_CH).cuda().to(memory_format=torch.channels_last)
    net.out.bias.data[[0, 8, 9] if a.mode == "read" else [1]] = -4.0
    if a.init:
        net.load_state_dict(torch.load(a.init, map_location="cuda"))
    ema = {k: v.detach().clone() for k, v in net.state_dict().items()}
    tr, va = Packed(a.data, a.mode, True), Packed(a.data, a.mode, False)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-3)
    lr = lambda i: min(1, (i + 1) / 500) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1, (i + a.start) / a.steps))))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr)
    run = lambda o, b: read_loss(o, *b[1:]) if a.mode == "read" else find_loss(o, b[1])
    step, t0, acc = a.start, time.time(), {}
    while step < a.steps:
        for b in tr.batches(a.batch):
            x = (colour_aug(b[0]) / 255 - 0.45) / 0.25
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = net(x.to(memory_format=torch.channels_last))
            L = run(o.float(), b)
            loss = sum(L.values())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            sched.step()
            step += 1
            with torch.no_grad():
                d = min(0.999, (1 + step) / (10 + step))
                for k, v in net.state_dict().items():
                    if v.dtype.is_floating_point:
                        ema[k].lerp_(v, 1 - d)
                    else:
                        ema[k].copy_(v)
            for k, v in L.items():
                acc[k] = acc.get(k, 0) + float(v.detach())
            if step % 500 == 0:
                print(f"{step} {(time.time() - t0) / (step - a.start) * 1000:.0f} ms/step " + " ".join(f"{k} {v / 500:.3f}" for k, v in acc.items()), flush=True)
                acc = {}
            if step % 1000 == 0 or step >= a.steps:          # resume with --init that file --start that step
                torch.save(ema, os.path.join(a.out, f"{a.mode}.pt"))
            if step % 5000 == 0 or step >= a.steps:
                m = BoardNet(READ_CH if a.mode == "read" else FIND_CH).cuda().eval()
                m.load_state_dict(ema)
                tot, n = {}, 0
                with torch.no_grad():
                    for b in va.batches(a.batch):
                        for k, v in run(m((b[0] / 255 - 0.45) / 0.25), b).items():
                            tot[k] = tot.get(k, 0) + float(v)
                        n += 1
                print(f"  val@{step} " + " ".join(f"{k} {v / n:.3f}" for k, v in tot.items()), flush=True)
            if step >= a.steps:
                break


if __name__ == "__main__":
    main()
