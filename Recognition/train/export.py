"""python export.py RUN_DIR OUT_DIR: write find/read as ONNX (Windows app) and
as one flat weight file the browser runtime can read (boardnet.bin + .json)."""
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.utils.fusion

from model import FIND, FIND_CH, READ, READ_CH, BoardNet, Sep


def fold(net):
    """Merge batch norms into their convolutions."""
    for m in net.modules():
        if isinstance(m, nn.Sequential) and len(m) >= 2 and isinstance(m[0], nn.Conv2d) and isinstance(m[1], nn.BatchNorm2d):
            m[0] = torch.nn.utils.fusion.fuse_conv_bn_eval(m[0], m[1])
            m[1] = nn.Identity()
    return net


def ops(net):
    """The network as a flat list the browser runtime steps through."""
    L, blobs = [], []

    def conv(c, relu, inp, out, res=None):
        w, b = c.weight.detach().numpy().astype(np.float16), c.bias.detach().numpy().astype(np.float32)
        L.append(dict(op="dw" if c.groups > 1 else "pw" if c.kernel_size[0] == 1 else "conv", i=inp, o=out, ci=c.in_channels, co=c.out_channels,
                      s=c.stride[0], d=c.dilation[0], relu=relu, add=res, n=[w.size, b.size]))
        blobs.extend([w.tobytes(), b.astype(np.float32).tobytes()])

    def sep(m, x):
        conv(m.dw[0], True, x, "t")
        conv(m.pw[0], True, "t", x if m.res else "u", x if m.res else None)
        return x if m.res else "u"

    def seq(mods, x, name):
        for m in mods:
            y = sep(m, x)
            if y != x:
                L[-1]["o"] = name
                x = name
        return x

    conv(net.stem[0], True, "x", "s2")
    a = seq(net.s4, "s2", "a")
    b = seq(net.s8, a, "b")
    c = seq(net.s16, b, "c")
    conv(net.l8[0], True, c, "l8")
    L.append(dict(op="up", i="l8", o="y8", add=b))
    seq(net.f8, "y8", "y8")
    conv(net.l4[0], True, "y8", "l4")
    conv(net.k4[0], True, a, "k4")
    L.append(dict(op="up", i="l4", o="y4", add="k4"))
    seq(net.f4, "y4", "y4")
    conv(net.out, False, "y4", "out")
    return L, blobs


def main(run, out):
    os.makedirs(out, exist_ok=True)
    meta, data, off = {}, b"", 0
    for mode, size, ch in (("find", FIND, FIND_CH), ("read", READ, READ_CH)):
        net = BoardNet(ch).eval()
        net.load_state_dict(torch.load(os.path.join(run, f"{mode}.pt"), map_location="cpu"))
        fold(net)
        x = torch.zeros(1, 3, *size)
        torch.onnx.export(net, x, os.path.join(out, f"{mode}.onnx"), opset_version=13, input_names=["x"], output_names=["y"], dynamo=False)
        L, blobs = ops(net)
        for op in L:
            if "n" in op:
                op["at"] = off
                off += op["n"][0] * 2 + op["n"][1] * 4
                pad = -off % 4
                off += pad
                blobs[0] = blobs[0]
        buf = b""
        k = 0
        for op in L:
            if "n" in op:
                buf += blobs[k] + blobs[k + 1]
                buf += b"\0" * (-len(buf) % 4)
                k += 2
        data += buf
        meta[mode] = dict(h=size[0], w=size[1], out=ch, ops=L)
        torch.manual_seed(0)
        t = torch.randn(1, 3, *size)
        np.savez(os.path.join(run, f"{mode}_check.npz"), x=t.numpy(), y=net(t).detach().numpy())
    json.dump(meta, open(os.path.join(out, "boardnet.json"), "w"), separators=(",", ":"))
    open(os.path.join(out, "boardnet.bin"), "wb").write(data)
    print({f: os.path.getsize(os.path.join(out, f)) for f in sorted(os.listdir(out))})


if __name__ == "__main__":
    main(*sys.argv[1:3])
