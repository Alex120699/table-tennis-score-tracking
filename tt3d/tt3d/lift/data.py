"""Peloteos sintéticos con el ruido de nuestro detector + seguimiento, aplicado al vuelo.

Ruido (parámetros al azar por peloteo, para cubrir el de los partidos reales):
- huecos en ráfagas (cadena de Markov), más probables junto a los golpes (pala, jugador) y con la bola rápida;
- temblor gaussiano y desplazamiento a lo largo de la estela (la bola movida es una estela y el pico cae en
  cualquier punto de ella);
- valores atípicos (otro objeto: logotipo, mano), cerca o en cualquier punto de la zona;
- recorte del principio (la cadena empieza antes del lanzamiento, durante él o ya en el saque) y del final.
"""
from __future__ import annotations

import numpy as np
import torch

from .net import POS_C, POS_S, features


class SynthRallies(torch.utils.data.Dataset):
    def __init__(self, npz, zone, max_len: int = 512, seed: int | None = None, noise: bool = True):
        # carga perezosa: a los procesos del DataLoader solo se les pasa la ruta (en Windows se copia el objeto)
        self.npz, self._d = str(npz), None
        self.n = len(np.load(npz)["off"]) - 1
        self.zone, self.max_len, self.seed, self.noise = zone, max_len, seed, noise

    def __getstate__(self):
        return {**self.__dict__, "_d": None}

    def _load(self):
        if self._d is None:
            d = np.load(self.npz)
            self._d = True
            self.pos, self.uv, self.vis, self.ev, self.off = d["pos"], d["uv"], d["vis"], d["ev"], d["off"]

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        self._load()
        rng = np.random.default_rng(None if self.seed is None else self.seed + i)
        a, b = self.off[i], self.off[i + 1]
        pos, uv, vis, ev = self.pos[a:b].copy(), self.uv[a:b].copy(), self.vis[a:b].copy(), self.ev[a:b].copy()
        if self.noise:
            uv, vis = self._noise(rng, uv, vis, ev)
        # recorte: principio (antes del lanzamiento, durante él o justo tras el saque) y final
        evf = np.nonzero(ev)[0]
        u = rng.random()
        s = (rng.integers(0, max(1, evf[0])) if u < 0.6 else
             min(len(ev) - 1, evf[0] + rng.integers(0, 8)) if u < 0.85 else 0)
        last_vis = np.nonzero(vis)[0]
        e = len(ev) if not len(last_vis) else min(len(ev), last_vis[-1] + 1 + rng.integers(0, 20))
        sl = slice(s, max(s + 8, e))
        pos, uv, vis, ev = pos[sl], uv[sl], vis[sl], ev[sl]
        if len(ev) > self.max_len:
            o = rng.integers(0, len(ev) - self.max_len + 1)
            pos, uv, vis, ev = pos[o:o + self.max_len], uv[o:o + self.max_len], vis[o:o + self.max_len], ev[o:o + self.max_len]
        x = features(uv, vis)
        ok = np.isfinite(pos).all(1)
        y = np.zeros_like(pos)
        y[ok] = (pos[ok] - POS_C) / POS_S
        return torch.from_numpy(x), torch.from_numpy(y.astype(np.float32)), torch.from_numpy(ok), \
            torch.from_numpy(ev.astype(np.int64))

    def _noise(self, rng, uv, vis, ev):
        T = len(uv)
        vel = np.zeros_like(uv)
        vel[1:] = uv[1:] - uv[:-1]
        speed = np.nan_to_num(np.linalg.norm(vel, axis=1))
        # huecos en ráfagas
        p0, stay = rng.uniform(0.01, 0.15), rng.uniform(0.3, 0.85)
        near_hit = np.zeros(T, bool)
        for f in np.nonzero(ev == 1)[0]:
            near_hit[max(0, f - 3):f + 4] = True
        p_hit, p_fast = rng.uniform(0, 0.5), rng.uniform(0, 0.03)
        miss = np.zeros(T, bool)
        m = False
        r = rng.random(T)
        for t in range(T):
            p = stay if m else p0 + p_hit * near_hit[t] + p_fast * max(0.0, speed[t] - 12)
            m = r[t] < p
            miss[t] = m
        vis = vis & ~miss
        # temblor y estela
        sig, streak = rng.uniform(0.4, 2.5), rng.uniform(0, 0.6)
        uv = uv + rng.normal(0, sig, uv.shape) + vel * rng.uniform(-streak, streak, (T, 1))
        # valores atípicos
        rate = rng.uniform(0, 0.06)
        out = rng.random(T) < rate
        if out.any():
            x, y, w, h = self.zone
            far = rng.random(T) < 0.5
            rnd = np.c_[rng.uniform(x, x + w, T), rng.uniform(y, y + h, T)]
            near = uv + rng.normal(0, 40, uv.shape)
            uv[out] = np.where(far[out, None], rnd[out], near[out])
            vis = vis | (out & np.isfinite(uv).all(1))
        uv[~vis] = np.nan
        return uv, vis


def collate(batch):
    T = max(b[0].shape[0] for b in batch)
    B = len(batch)
    x = torch.zeros(B, T, batch[0][0].shape[1])
    y = torch.zeros(B, T, 3)
    ok = torch.zeros(B, T, dtype=torch.bool)
    ev = torch.zeros(B, T, dtype=torch.long)
    pad = torch.ones(B, T, dtype=torch.bool)
    for i, (a, b_, c, d) in enumerate(batch):
        n = a.shape[0]
        x[i, :n], y[i, :n], ok[i, :n], ev[i, :n], pad[i, :n] = a, b_, c, d, False
    return x, y, ok, ev, pad
