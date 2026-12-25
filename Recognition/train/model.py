"""BoardNet: a small convolutional net, used twice.

  find  whole window, 384x384 letterboxed   -> cloth mask, nose corners
  read  table straightened to 576x320       -> balls, kinds, cushion lines,
                                               pockets, ghost ball, aim

Only plain convolutions, ReLU and nearest upsampling, so it runs the same in
OpenCV (Windows app) and in the browser script's own runtime.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

FIND = (384, 384)            # h, w
READ = (320, 576)
READ_BOX = (48, 40, 480, 240)  # x, y, w, h of the nose rectangle in the straightened view
STRIDE = 4
KINDS = ("cue", "eight", "solid", "stripe")
FIND_CH = 2
#  0 ball  1-4 kind  5-6 offset  7 log radius  8 ghost  9 pocket  10-13 nose lines t b l r  14-15 aim xy  16 aim seen
READ_CH = 17


def cbr(i, o, k=3, s=1, g=1, d=1):
    return nn.Sequential(nn.Conv2d(i, o, k, s, d * (k // 2), dilation=d, groups=g, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class Sep(nn.Module):
    def __init__(self, i, o, s=1, d=1):
        super().__init__()
        self.dw, self.pw = cbr(i, i, 3, s, i, d), nn.Sequential(nn.Conv2d(i, o, 1, bias=False), nn.BatchNorm2d(o))
        self.res = i == o and s == 1

    def forward(self, x):
        y = self.pw(self.dw(x))
        return F.relu(y + x if self.res else y)


class BoardNet(nn.Module):
    def __init__(self, out, c=(16, 32, 64, 112), head=48):
        super().__init__()
        self.stem = cbr(3, c[0], 3, 2)
        self.s4 = nn.Sequential(Sep(c[0], c[1], 2), Sep(c[1], c[1]), Sep(c[1], c[1]))
        self.s8 = nn.Sequential(Sep(c[1], c[2], 2), Sep(c[2], c[2]), Sep(c[2], c[2]))
        self.s16 = nn.Sequential(Sep(c[2], c[3], 2), Sep(c[3], c[3]), Sep(c[3], c[3], d=2), Sep(c[3], c[3], d=4), Sep(c[3], c[3], d=8), Sep(c[3], c[3]))
        self.l8, self.f8 = cbr(c[3], c[2], 1), nn.Sequential(Sep(c[2], c[2]), Sep(c[2], c[2], d=2))
        self.l4, self.k4 = cbr(c[2], head, 1), cbr(c[1], head, 1)
        self.f4 = nn.Sequential(Sep(head, head), Sep(head, head), Sep(head, head))
        self.out = nn.Conv2d(head, out, 1)

    def forward(self, x):
        a = self.s4(self.stem(x))
        b = self.s8(a)
        y = self.l8(self.s16(b))
        y = self.f8(F.interpolate(y, scale_factor=2, mode="nearest") + b)
        y = F.interpolate(self.l4(y), scale_factor=2, mode="nearest") + self.k4(a)
        return self.out(self.f4(y))
