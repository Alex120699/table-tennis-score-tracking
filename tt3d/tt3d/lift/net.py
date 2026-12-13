"""Red «primero 3D»: la bola 2D seguida de todo el punto → posición 3D y probabilidad de golpe / bote / red por
fotograma. Tallo convolucional (contexto local) + transformer (todo el punto) con posiciones sinusoidales."""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

# normalización: zona del detector (1080p) y sistema de la mesa
UV_C, UV_S = np.array([1120.0, 530.0]), np.array([520.0, 230.0])
POS_C, POS_S = np.array([0.0, 0.76, 0.0]), np.array([0.8, 0.5, 1.5])
N_FEAT, N_EV = 5, 3  # eventos: golpe, bote, red


def features(uv: np.ndarray, vis: np.ndarray) -> np.ndarray:
    """uv (T, 2) en píxeles de trabajo (NaN donde no se ve) y vis (T,) → (T, 5): u, v, visible, du, dv."""
    x = np.zeros((len(uv), N_FEAT), np.float32)
    n = (uv - UV_C) / UV_S
    x[vis, :2] = n[vis]
    x[:, 2] = vis
    both = vis[1:] & vis[:-1]
    d = np.zeros((len(uv), 2), np.float32)
    d[1:][both] = (n[1:] - n[:-1])[both] * 10
    x[:, 3:] = d
    return x


class LiftNet(nn.Module):
    def __init__(self, d: int = 192, layers: int = 6, heads: int = 6, dropout: float = 0.1):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(N_FEAT, d, 5, padding=2), nn.GELU(), nn.Conv1d(d, d, 5, padding=2),
                                  nn.GELU())
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout, batch_first=True, norm_first=True,
                                           activation="gelu")
        self.enc = nn.TransformerEncoder(layer, layers)
        self.norm = nn.LayerNorm(d)
        self.pos = nn.Linear(d, 3)
        self.ev = nn.Linear(d, N_EV)
        self.d = d

    def _sin(self, T, device):
        t = torch.arange(T, device=device, dtype=torch.float32)[:, None]
        k = torch.exp(torch.arange(0, self.d, 2, device=device, dtype=torch.float32) * (-math.log(1e4) / self.d))
        pe = torch.zeros(T, self.d, device=device)
        pe[:, 0::2], pe[:, 1::2] = torch.sin(t * k), torch.cos(t * k)
        return pe

    def forward(self, x, pad=None):
        """x (B, T, 5); pad (B, T) True donde es relleno. Devuelve (pos normalizada (B, T, 3), logits (B, T, 3))."""
        h = self.stem(x.transpose(1, 2)).transpose(1, 2)
        h = h + self._sin(x.shape[1], x.device)
        h = self.norm(self.enc(h, src_key_padding_mask=pad))
        return self.pos(h), self.ev(h)


def save(net, path, meta=None):
    torch.save(dict(state=net.state_dict(), d=net.d, layers=len(net.enc.layers), meta=meta or {}), path)


def load(path, device="cuda"):
    ck = torch.load(path, map_location=device, weights_only=False)
    net = LiftNet(ck["d"], ck["layers"]).to(device).eval()
    net.load_state_dict(ck["state"])
    return net
