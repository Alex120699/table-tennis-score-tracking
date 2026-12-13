"""¿Se mueve la cámara? Homografía de cada fotograma al de referencia (ORB + RANSAC), con los jugadores
y zonas estáticas (árbitro) enmascarados.
"""
from __future__ import annotations

import cv2
import numpy as np

from ..config import RegisterCfg
from ..io.video import iter_frames


def _mask(poses: dict, k: int, w: int, h: int, cfg: RegisterCfg) -> np.ndarray:
    S = cfg.scale
    m = np.full((int(h * S), int(w * S)), 255, np.uint8)
    margin = cfg.body_margin_px * S
    for frames in poses.values():
        f = frames[k] if k < len(frames) else None
        if not f:
            continue
        im = np.array(f["img"]) * [w * S, h * S]
        x0, y0 = im.min(0) - margin
        x1, y1 = im.max(0) + margin
        cv2.rectangle(m, (int(x0), int(y0)), (int(x1), int(y1)), 0, -1)
    for fx0, fy0, fx1, fy1 in cfg.static_masks:
        m[int(fy0 * h * S):int(fy1 * h * S), int(fx0 * w * S):int(fx1 * w * S)] = 0
    return m


def register(video, poses: dict, ref: int, w: int, h: int, cfg: RegisterCfg, log=print,
             start: int = 0, stop: int | None = None) -> dict[int, list]:
    """Nota: carga todos los fotogramas del rango en memoria (como el prototipo); el paso 2 lo pasa a streaming."""
    S = cfg.scale
    lo = min(start, ref)
    hi = None if stop is None else max(stop, ref + 1)
    frames = {i: cv2.cvtColor(cv2.resize(fr, None, fx=S, fy=S), cv2.COLOR_BGR2GRAY)
              for i, fr in iter_frames(video, lo, hi)}
    orb = cv2.ORB_create(cfg.orb_features)
    kr, dr = orb.detectAndCompute(frames[ref], _mask(poses, ref, w, h, cfg))
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    Hs: dict[int, list] = {}
    prev = np.eye(3)
    for k, g in frames.items():
        if k < start or (stop is not None and k >= stop):
            continue
        kp, d = orb.detectAndCompute(g, _mask(poses, k, w, h, cfg))
        good = []
        if d is not None:
            m = bf.knnMatch(d, dr, k=2)
            good = [a for a, b in (x for x in m if len(x) == 2) if a.distance < cfg.ratio * b.distance]
        if len(good) < cfg.min_matches:
            Hs[k] = prev.tolist()
            continue
        src = np.float32([kp[a.queryIdx].pt for a in good]) / S
        dst = np.float32([kr[a.trainIdx].pt for a in good]) / S
        Hm, inl = cv2.findHomography(src, dst, cv2.RANSAC, cfg.ransac_px)
        if Hm is None:
            Hs[k] = prev.tolist()
            continue
        Hs[k] = Hm.tolist()
        prev = Hm
        if k % 40 == 0:
            c = cv2.perspectiveTransform(np.float32([[[w / 2, h / 2]]]), Hm)[0, 0]
            log(f"  registro {k}: {len(good)} emparejamientos, {int(inl.sum())} inliers, centro -> {c.round(1)}")
    return Hs


def stability(Hs: dict, w: int, h: int) -> dict:
    """Desplazamiento (px) de las esquinas y el centro de la imagen al aplicar cada homografía."""
    pts = np.float32([[[0, 0]], [[w, 0]], [[w, h]], [[0, h]], [[w / 2, h / 2]]])
    disp = []
    for H in Hs.values():
        q = cv2.perspectiveTransform(pts, np.asarray(H, np.float64))
        disp.append(np.linalg.norm((q - pts).reshape(-1, 2), axis=1).max())
    disp = np.array(disp)
    return dict(frames=len(disp), median_disp_px=float(np.median(disp)), p95_disp_px=float(np.percentile(disp, 95)),
                max_disp_px=float(disp.max()))
