"""Calibración de la cámara con puntos de la mesa y la red (SPEC §5.2).

Intrínsecos: centro óptico en el centro de la imagen, sin distorsión y focal desconocida, que se busca
barriendo f y resolviendo ``solvePnP`` (SQPNP + refinado ITERATIVE) para cada valor.
"""
from __future__ import annotations

import cv2
import numpy as np

from ..config import NET_POST_X, NET_TOP_Y, TABLE_HALF_L, TABLE_HALF_W, TABLE_Y, CalibCfg
from ..geometry import Camera


def _intrinsics(f: float, w: int, h: int) -> np.ndarray:
    return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], float)


def _solve(obj: np.ndarray, img: np.ndarray, K: np.ndarray):
    ok, rvec, tvec = cv2.solvePnP(obj, img, K, None, flags=cv2.SOLVEPNP_SQPNP)
    if not ok:
        return None
    ok, rvec, tvec = cv2.solvePnP(obj, img, K, None, rvec, tvec, useExtrinsicGuess=True,
                                  flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return None
    proj = cv2.projectPoints(obj, rvec, tvec, K, None)[0].reshape(-1, 2)
    errs = np.linalg.norm(proj - img, axis=1)
    return rvec.ravel(), tvec.ravel(), errs


def calibrate(cfg: CalibCfg, width: int, height: int) -> tuple[Camera, dict]:
    obj = np.asarray(cfg.world_points, float)
    img = np.asarray(cfg.image_points, float)
    if len(obj) != len(img) or len(obj) < 4:
        raise ValueError("hacen falta ≥ 4 pares imagen↔mundo con la misma longitud")
    best = None
    for f in np.arange(cfg.focal_min, cfg.focal_max + 1e-9, cfg.focal_step):
        K = _intrinsics(f, width, height)
        r = _solve(obj, img, K)
        if r is None:
            continue
        rvec, tvec, errs = r
        # la cámara debe estar por encima de la mesa y mirándola (puntos delante)
        cam = Camera(K, rvec, tvec)
        if cam.center[1] <= TABLE_Y or np.any((cam.R @ obj.T + cam.tvec[:, None])[2] <= 0):
            continue
        if best is None or errs.mean() < best[0]:
            best = (errs.mean(), cam, errs)
    if best is None:
        raise RuntimeError("la calibración no encontró ninguna solución válida")
    _, cam, errs = best
    info = dict(focal=cam.focal, mean_error_px=float(errs.mean()), max_error_px=float(errs.max()),
                per_point_error_px=errs.round(2).tolist(), camera_position=cam.center.round(3).tolist())
    return cam, info


def reprojection_info(cam: Camera, cfg: CalibCfg) -> dict:
    """Mismas métricas que ``calibrate`` para una cámara dada (p. ej. cargada de fichero)."""
    errs = np.linalg.norm(cam.project(cfg.world_points) - np.asarray(cfg.image_points, float), axis=1)
    return dict(focal=cam.focal, mean_error_px=float(errs.mean()), max_error_px=float(errs.max()),
                per_point_error_px=errs.round(2).tolist(), camera_position=cam.center.round(3).tolist())


def draw_overlay(image: np.ndarray, cam: Camera, cfg: CalibCfg) -> np.ndarray:
    """Contorno de la mesa, línea central, red y un rectángulo en el suelo proyectados sobre la imagen."""
    im = image.copy()
    w, l, y = TABLE_HALF_W, TABLE_HALF_L, TABLE_Y

    def poly(pts, col, closed=True, th=3):
        p = cam.project(pts).round().astype(np.int32)
        cv2.polylines(im, [p], closed, col, th, cv2.LINE_AA)

    poly([(-w, y, -l), (w, y, -l), (w, y, l), (-w, y, l)], (0, 255, 255))
    poly([(0, y, -l), (0, y, l)], (0, 255, 255), closed=False, th=2)
    poly([(-NET_POST_X, y, 0), (-NET_POST_X, NET_TOP_Y, 0), (NET_POST_X, NET_TOP_Y, 0), (NET_POST_X, y, 0)],
         (255, 0, 255), closed=False)
    poly([(-w, 0, -l), (w, 0, -l), (w, 0, l), (-w, 0, l)], (255, 255, 0), th=2)
    proj = cam.project(cfg.world_points)
    for (u, v), (pu, pv) in zip(cfg.image_points, proj):
        cv2.circle(im, (int(u), int(v)), 12, (0, 0, 255), 3)
        cv2.drawMarker(im, (int(pu), int(pv)), (0, 255, 0), cv2.MARKER_CROSS, 24, 3)
    return im


def auto_zone(cam: Camera, width: int, height: int, scale: int = 2, behind: float = 1.0, side: float = 0.1,
              y_min: float = 0.65, y_max: float = 1.8) -> tuple[int, int, int, int]:
    """Zona del detector de bola (x, y, w, h) en la imagen de trabajo, a partir de la cámara: la caja que cubre la
    mesa, ``behind`` m por detrás de cada fondo (donde se saca y se golpea), ``side`` m a los lados y de ``y_min`` a
    ``y_max`` m de altura. Marcada a ojo quedó estrecha en el segundo partido (cámara más cerca: los saques caían
    fuera) y se perdía un tercio de los saques. Ancho y alto múltiplos de 16."""
    xs = (-TABLE_HALF_W - side, TABLE_HALF_W + side)
    zs = (-TABLE_HALF_L - behind, TABLE_HALF_L + behind)
    P = cam.project([(x, y, z) for x in xs for y in (y_min, y_max) for z in zs]) / scale
    W, H = width // scale, height // scale
    x0, y0 = np.floor(np.clip(P.min(0), 0, [W, H])).astype(int)
    x1, y1 = np.ceil(np.clip(P.max(0), 0, [W, H])).astype(int)
    w, h = (x1 - x0) // 16 * 16, (y1 - y0) // 16 * 16
    return int(x0 + (x1 - x0 - w) // 2), int(y0 + (y1 - y0 - h) // 2), int(w), int(h)


TABLE_CLICK_WORLD = [(-TABLE_HALF_W, TABLE_Y, TABLE_HALF_L), (TABLE_HALF_W, TABLE_Y, TABLE_HALF_L),
                     (TABLE_HALF_W, TABLE_Y, -TABLE_HALF_L), (-TABLE_HALF_W, TABLE_Y, -TABLE_HALF_L),
                     (-NET_POST_X, NET_TOP_Y, 0.0), (NET_POST_X, NET_TOP_Y, 0.0)]


def check_table_clicks(points, width: int = 3840, height: int = 2160) -> dict:
    """Seis clics sobre la imagen (las 4 esquinas del tablero, en cualquier orden, y después lo alto de los 2 postes
    de la red) → los mismos puntos en el orden de ``TABLE_CLICK_WORLD``, el error de la cámara que sale de ellos y el
    dibujo de la mesa proyectada, para que quien marca vea si encaja.

    Las esquinas se recorren en el sentido en que se ven (la cámara está siempre por encima de la mesa) y se prueba
    por cuál empezar: solo hay dos opciones distintas (lado corto o lado largo primero; las otras dos son la misma
    mesa girada 180°). Con los postes, las dos asignaciones. Se queda la combinación con menos error."""
    P = np.asarray(points, float)
    if P.shape != (6, 2):
        raise ValueError("hacen falta 6 puntos: las 4 esquinas de la mesa y lo alto de los 2 postes de la red")
    c, net = P[:4], P[4:]
    ang = np.arctan2(c[:, 1] - c[:, 1].mean(), c[:, 0] - c[:, 0].mean())
    c = c[np.argsort(-ang)]  # izquierda → abajo → derecha → arriba (con la y de la imagen hacia abajo)
    c = np.roll(c, -int(np.argmin(c[:, 0])), axis=0)  # empezando por la de más a la izquierda
    best = None
    for shift in (0, 1):
        for swap in (False, True):
            img = np.vstack([np.roll(c, -shift, axis=0), net[::-1] if swap else net])
            try:
                cam, info = calibrate(CalibCfg(image_points=img.tolist(), world_points=TABLE_CLICK_WORLD,
                                               focal_min=1500 * width / 3840, focal_max=6000 * width / 3840,
                                               focal_step=50 * width / 3840), width, height)
            except (RuntimeError, cv2.error):
                continue
            if best is None or info["mean_error_px"] < best[2]["mean_error_px"] - 1e-6:
                best = (img, cam, info)
    if best is None:
        raise ValueError("con esos puntos no sale ninguna cámara posible: revisa las esquinas y los postes")
    img, cam, info = best
    w, l, y = TABLE_HALF_W, TABLE_HALF_L, TABLE_Y
    lines = [[(-w, y, -l), (w, y, -l), (w, y, l), (-w, y, l), (-w, y, -l)],  # tablero
             [(0, y, -l), (0, y, l)],  # línea central
             [(-NET_POST_X, y, 0), (-NET_POST_X, NET_TOP_Y, 0), (NET_POST_X, NET_TOP_Y, 0), (NET_POST_X, y, 0)]]  # red
    return dict(points=img.round(2).tolist(), mean_error_px=round(info["mean_error_px"], 2),
                max_error_px=round(info["max_error_px"], 2), per_point_error_px=info["per_point_error_px"],
                focal=info["focal"], camera_position=info["camera_position"],
                outline=[cam.project(ln).round(1).tolist() for ln in lines])
