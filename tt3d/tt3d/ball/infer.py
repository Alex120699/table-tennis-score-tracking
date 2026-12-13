"""Detección de bola con la red entrenada sobre un vídeo, en streaming y sin sacar los fotogramas de la GPU."""
from __future__ import annotations

import time
from collections import deque

import torch
import torch.nn.functional as F

from ..io.stream import FrameStream
from .net import load, peaks


@torch.inference_mode()
def detect_video(video, model_path, zone, scale: int = 2, start: int = 0, stop: int | None = None,
                 thr: float = 0.3, k: int = 3, batch: int = 16, progress=None):
    """Devuelve ``{fotograma: [[x, y, score], ...]}`` en píxeles de la imagen de trabajo completa (no del recorte)
    y las estadísticas de tiempo. Los fotogramas primero y último del intervalo no tienen vecinos: sin detección."""
    net = load(model_path).to(memory_format=torch.channels_last)
    x0, y0, w, h = zone
    ph, pw = (-h) % 16, (-w) % 16
    stream = FrameStream(video, start, stop, scale=scale, crop=tuple(zone), as_tensor=True)
    buf: deque = deque(maxlen=3)
    pend_i, pend_x = [], []
    res: dict[int, list] = {}
    t0 = time.time()

    def flush():
        x = torch.stack(pend_x).to(memory_format=torch.channels_last)
        with torch.autocast("cuda", torch.float16):
            out = net(F.pad(x, (0, pw, 0, ph)))
        for i, pk in zip(pend_i, peaks(out, thr, k)):
            res[i] = [[round(px + x0, 1), round(py + y0, 1), round(s, 3)] for px, py, s in pk]
        pend_i.clear()
        pend_x.clear()

    n = 0
    for i, im in stream:  # im: (h, w, 3) uint8 BGR en la GPU
        buf.append((i, im))
        n += 1
        if progress and n % 3000 == 0:
            progress(n, len(stream))
        if len(buf) < 3 or buf[2][0] - buf[0][0] != 2:
            continue
        x = torch.cat([b[1] for b in buf], 2).permute(2, 0, 1).float() / 255
        pend_i.append(buf[1][0])
        pend_x.append(x)
        if len(pend_x) == batch:
            flush()
    if pend_x:
        flush()
    dt = time.time() - t0
    return res, dict(frames=n, seconds=round(dt, 1), fps=round(n / max(dt, 1e-6), 1))
