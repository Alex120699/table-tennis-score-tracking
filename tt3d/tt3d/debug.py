"""Imágenes de depuración por etapa."""
from __future__ import annotations

import cv2
import numpy as np

from .geometry import Camera


def draw_candidates(image: np.ndarray, cands: dict, tracks: list) -> np.ndarray:
    """Candidatos (gris) y trayectorias 2D del tracker (colores) sobre el fotograma de referencia."""
    im = image.copy()
    for c in cands.values():
        for x, y, *_ in c:
            cv2.circle(im, (int(x), int(y)), 4, (120, 120, 120), -1)
    rng = np.random.default_rng(0)
    for t in tracks:
        col = tuple(int(v) for v in rng.integers(80, 256, 3))
        pts = np.array([t[k] for k in sorted(t, key=int)], np.int32)
        cv2.polylines(im, [pts], False, col, 3)
        f0 = min(int(k) for k in t)
        cv2.putText(im, str(f0), tuple(pts[0] + [8, -8]), 0, 1.2, col, 3)
    return im


def draw_ball_fit(image: np.ndarray, cam: Camera, ball: list, obs_sets: list) -> np.ndarray:
    """Trayectoria 3D ajustada proyectada (amarillo) frente a las observaciones 2D usadas (magenta)."""
    im = image.copy()
    pts = [p for p in ball if p is not None]
    if pts:
        for q in cam.project(np.array(pts)).astype(int):
            cv2.circle(im, tuple(int(v) for v in q), 5, (0, 255, 255), -1)
    for o in obs_sets:
        for v in o.values():
            cv2.circle(im, tuple(np.array(v).astype(int)), 11, (255, 0, 255), 2)
    return im


def crop_like_prototype(im: np.ndarray) -> np.ndarray:
    h, w = im.shape[:2]
    y0, y1, x1 = int(h * 300 / 2160), int(h * 1900 / 2160), int(w * 3400 / 3840)
    return cv2.resize(im[y0:y1, 0:x1], (2125, 1000))
