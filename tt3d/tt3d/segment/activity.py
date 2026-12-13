"""Actividad de bola sobre la mesa, en streaming, para segmentar el partido en puntos.

Por cada fotograma se buscan candidatos a bola (manchas pequeñas, claras y en movimiento: la misma heurística
que ``ball/detect.py``) dentro de la zona de juego y se guarda un resumen pequeño (número de candidatos y sus
posiciones), nunca las imágenes. Memoria constante: búfer circular de ``2·gap + 1`` fotogramas.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from ..io.stream import FrameStream


@dataclass
class ActivityCfg:
    zone: tuple[int, int, int, int]  # (x, y, w, h) en píxeles de la imagen de trabajo
    scale: int = 2  # 4K → 1080p
    gap: int = 2
    diff_threshold: int = 25
    v_min: int = 150
    s_max_white: int = 70
    area: tuple[int, int] = (4, 120)
    max_aspect: float = 3.0
    max_size: int = 20
    body_area: int = 350  # regiones en movimiento mayores que esto son cuerpos (o palas, tarjetas…)
    body_margin: int = 12  # y se descartan los candidatos a menos de esta distancia de ellas
    polygon: list[tuple[float, float]] | None = None  # zona de juego (coordenadas de la imagen de trabajo)
    exclude: list[tuple[int, int, int, int]] = ()  # rectángulos a ignorar (p. ej. el marcador y el árbitro)


def _candidates(g, gp, gn, hsv, cfg: ActivityCfg, kernel, keep_mask):
    d = np.minimum(cv2.absdiff(g, gp), cv2.absdiff(g, gn))
    moving = (d > cfg.diff_threshold).astype(np.uint8)
    # cuerpos: regiones grandes en movimiento (cualquier color), algo dilatadas
    nb, lab, stb, _ = cv2.connectedComponentsWithStats(cv2.dilate(moving, kernel, iterations=2))
    big = np.flatnonzero(stb[:, cv2.CC_STAT_AREA] > cfg.body_area)
    big = big[big > 0]
    body = np.isin(lab, big).astype(np.uint8) if len(big) else np.zeros_like(moving)
    if len(big):
        r = cfg.body_margin
        body = cv2.dilate(body, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    bright = (hsv[..., 2] > cfg.v_min) & (hsv[..., 1] < cfg.s_max_white)
    m = (moving.astype(bool) & bright).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, kernel)
    n, _, st, cen = cv2.connectedComponentsWithStats(m)
    out = []
    a0, a1 = cfg.area
    for j in range(1, n):
        x, y, w, h, a = st[j]
        cx, cy = int(cen[j][0]), int(cen[j][1])
        if not (a0 <= a <= a1 and max(w, h) <= cfg.max_aspect * max(1, min(w, h)) and max(w, h) <= cfg.max_size):
            continue
        if body[cy, cx] or not keep_mask[cy, cx]:
            continue
        out.append((float(cen[j][0]), float(cen[j][1])))
    return out


def _keep_mask(cfg: ActivityCfg) -> np.ndarray:
    x0, y0, w, h = cfg.zone
    m = np.zeros((h, w), np.uint8)
    if cfg.polygon:
        cv2.fillPoly(m, [np.round(np.array(cfg.polygon) - [x0, y0]).astype(np.int32)], 1)
    else:
        m[:] = 1
    for ex, ey, ew, eh in cfg.exclude:
        m[max(0, ey - y0):max(0, ey - y0 + eh), max(0, ex - x0):max(0, ex - x0 + ew)] = 0
    return m.astype(bool)


def ball_activity(video, cfg: ActivityCfg, start: int = 0, stop: int | None = None, backend: str = "auto",
                  progress=None):
    """Devuelve (frames, counts, points): índice de fotograma, nº de candidatos y lista de posiciones
    (coordenadas de la imagen de trabajo completa, no del recorte)."""
    stream = FrameStream(video, start, stop, scale=cfg.scale, crop=cfg.zone, backend=backend)
    x0, y0 = cfg.zone[:2]
    kernel = np.ones((2, 2), np.uint8)
    keep = _keep_mask(cfg)
    buf: deque = deque(maxlen=2 * cfg.gap + 1)
    frames, counts, pts = [], [], []
    for n, (i, im) in enumerate(stream):
        buf.append((i, cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), im))
        if len(buf) < buf.maxlen:
            continue
        ic, g, imc = buf[cfg.gap]
        c = _candidates(g, buf[0][1], buf[-1][1], cv2.cvtColor(imc, cv2.COLOR_BGR2HSV), cfg, kernel, keep)
        frames.append(ic)
        counts.append(len(c))
        pts.append([(x + x0, y + y0) for x, y in c])
        if progress and n % 3000 == 0:
            progress(n, len(stream))
    return np.array(frames), np.array(counts), pts
