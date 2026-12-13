"""Candidatos a bola: manchas pequeñas, claras (blancas/naranjas) y en movimiento (SPEC §5.4)."""
from __future__ import annotations

import cv2
import numpy as np

from ..config import BallDetectCfg
from ..io.video import iter_frames


def detect_candidates(video, cfg: BallDetectCfg, log=print) -> dict[int, list]:
    """{fotograma: [[x, y, área], ...]} con coordenadas en píxeles de resolución original."""
    f0, f1 = cfg.frames
    S, gap = cfg.scale, cfg.frame_gap
    pad = gap + 1
    idx, frames = [], []
    for i, fr in iter_frames(video, f0 - pad, f1 + pad + 1):
        idx.append(i)
        frames.append(cv2.resize(fr, None, fx=1 / S, fy=1 / S, interpolation=cv2.INTER_AREA))
    G = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.int16) for f in frames]
    kernel = np.ones((2, 2), np.uint8)
    a_min, a_max = cfg.area
    res: dict[int, list] = {}
    for k in range(pad, len(frames) - pad):
        g = G[k]
        d = np.minimum(np.abs(g - G[k - gap]), np.abs(g - G[k + gap]))
        hsv = cv2.cvtColor(frames[k], cv2.COLOR_BGR2HSV)
        white = hsv[..., 1] < cfg.s_max_white
        orange = (hsv[..., 0] < cfg.h_max_orange) & (hsv[..., 1] > cfg.s_min_orange)
        bright = (hsv[..., 2] > cfg.v_min) & (white | orange)
        m = ((d > cfg.diff_threshold) & bright).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, kernel)
        n, _, st, cen = cv2.connectedComponentsWithStats(m)
        c = []
        for j in range(1, n):
            x, y, w, h, a = st[j]
            if a_min <= a <= a_max and max(w, h) <= cfg.max_aspect * max(1, min(w, h)) and max(w, h) <= cfg.max_size:
                c.append([round(float(cen[j][0]) * S, 1), round(float(cen[j][1]) * S, 1), int(a)])
        res[idx[k]] = c
    log(f"  candidatos: {len(res)} fotogramas, media {np.mean([len(v) for v in res.values()]):.1f} por fotograma")
    return res
