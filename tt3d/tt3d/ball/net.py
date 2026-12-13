"""Red de detección de bola: 3 fotogramas consecutivos → mapa de calor del fotograma central.

Inspirada en TrackNet (entrada de varios fotogramas, salida en mapa de calor) pero mucho más ligera para poder
trabajar sobre la zona de juego a 1080p sin reducirla: una U-Net pequeña con salida a 1/2 de resolución
(la bola mide 6–10 px a 1080p → 3–5 celdas) más un desplazamiento subpíxel por celda, como CenterNet.

Entrada: tensor (B, 9, H, W) float en [0, 1] (BGR de t−1, t, t+1), H y W múltiplos de 16.
Salida: (B, 3, H/2, W/2): logit del mapa de calor y desplazamiento (dx, dy) en celdas.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

STRIDE = 2


def _block(cin, cout, stride=1):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, 1, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class BallNet(nn.Module):
    def __init__(self, ch=(16, 32, 64, 96, 128)):
        super().__init__()
        c0, c1, c2, c3, c4 = ch
        self.stem = _block(9, c0)  # 1/1
        self.e1 = _block(c0, c1, 2)  # 1/2
        self.e2 = _block(c1, c2, 2)  # 1/4
        self.e3 = _block(c2, c3, 2)  # 1/8
        self.e4 = _block(c3, c4, 2)  # 1/16
        self.d3 = _block(c4 + c3, c3)
        self.d2 = _block(c3 + c2, c2)
        self.d1 = _block(c2 + c1, c1)
        self.head = nn.Conv2d(c1, 3, 1)
        nn.init.constant_(self.head.bias, 0.0)
        with torch.no_grad():
            self.head.bias[0] = -4.6  # prior: casi ninguna celda tiene bola

    @staticmethod
    def _up(x, skip):
        return torch.cat([F.interpolate(x, size=skip.shape[-2:], mode="nearest"), skip], 1)

    def forward(self, x):
        s0 = self.stem(x)
        s1 = self.e1(s0)
        s2 = self.e2(s1)
        s3 = self.e3(s2)
        s4 = self.e4(s3)
        y = self.d3(self._up(s4, s3))
        y = self.d2(self._up(y, s2))
        y = self.d1(self._up(y, s1))
        return self.head(y)


def peaks(out: torch.Tensor, thr: float = 0.3, k: int = 3):
    """Máximos locales del mapa de calor → lista por imagen de [(x, y, score)] en píxeles de la entrada."""
    hm = torch.sigmoid(out[:, 0].float())
    keep = hm == F.max_pool2d(hm[:, None], 5, 1, 2)[:, 0]
    hm = hm * keep
    B, h, w = hm.shape
    sc, idx = hm.reshape(B, -1).topk(k)
    ys, xs = idx // w, idx % w
    off = out[:, 1:3].float()
    res = []
    for b in range(B):
        m = sc[b] >= thr
        if not m.any():
            res.append([])
            continue
        yb, xb = ys[b][m], xs[b][m]
        dx, dy = off[b, 0, yb, xb], off[b, 1, yb, xb]
        X = ((xb.float() + 0.5 + dx) * STRIDE).tolist()
        Y = ((yb.float() + 0.5 + dy) * STRIDE).tolist()
        res.append([(x, y, s) for x, y, s in zip(X, Y, sc[b][m].tolist())])
    return res


def load(path, device="cuda") -> BallNet:
    ck = torch.load(path, map_location=device, weights_only=False)
    net = BallNet(tuple(ck.get("ch", (16, 32, 64, 96, 128))))
    net.load_state_dict(ck["model"])
    return net.to(device).eval()
