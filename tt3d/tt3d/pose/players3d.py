"""Jugadores en 3D con identidad para todos los puntos de un partido (sustituye a ``match_pose``).

    tt3d match-players configs/PARTIDO.match.yaml --run runs/PARTIDO [--points 0,1,2]

Nada depende de este partido concreto (ni regiones de la imagen ni colores de camiseta):

1. **Personas** (YOLOX-m) y **pose de cuerpo entero** (RTMW3D-x, 133 puntos con manos y pies; 2D + profundidad
   relativa) en la GPU, sobre el vídeo ligero. Solo se estiman las personas que pisan dentro de la pista.
2. **Quién es jugador**: por cada lado de la mesa, una cadena de Viterbi elige en cada fotograma la persona que
   está en la zona de juego de ese lado y se mueve de forma continua (el público, el árbitro o la gente de otras
   mesas quedan fuera por geometría).
3. **3D métrico**: cada articulación en su rayo de la cámara calibrada, con la profundidad relativa de la red;
   la profundidad absoluta sale del pie apoyado en el suelo (o, si los pies no se ven, de la altura de la
   cadera del propio jugador). La reproyección es exacta por construcción.
4. **Identidad** (``assign_identities``): apariencia (histograma de color del torso y del pantalón) de cada
   jugador en cada punto, agrupada en dos personas con la restricción de que en cada punto hay una por lado;
   los puntos del mismo juego se refuerzan entre sí (no se cambia de lado dentro de un juego, salvo en el
   decisivo). Nombres opcionales en ``players`` del ``match.yaml`` (el primero es el que está a la izquierda
   de la imagen en el primer punto). Color de cada uno en el visor = su camiseta; mano de la pala = la muñeca
   que más se mueve.

En ``points/<id>/players.npz`` se guarda lo caro (pose por candidato) para poder repetir 2–4 sin la GPU.
"""
from __future__ import annotations

import json
import time
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

SIDES = ("izq", "der")  # lado de la imagen: izquierdo / derecho

# COCO-WholeBody (133) → los 33 puntos de MediaPipe que usa el visor
_LH, _RH = 91, 112  # manos: +0 muñeca, +4 punta del pulgar, +5 base del índice, +17 base del meñique
WB_TO_MP = [0, 1, 1, 1, 2, 2, 2, 3, 4, 23 + 48, 23 + 54,
            5, 6, 7, 8, 9, 10, _LH + 17, _RH + 17, _LH + 5, _RH + 5, _LH + 4, _RH + 4,
            11, 12, 13, 14, 15, 16, 19, 22, 17, 20]
FEET = [15, 16, 17, 18, 19, 20, 21, 22]  # tobillos, dedos, talones
FOOT_H = {15: 0.08, 16: 0.08, 17: 0.03, 18: 0.03, 19: 0.04, 20: 0.03, 21: 0.03, 22: 0.04}


# ----------------------------------------------------------------------------------------------- modelos
def load_models(device: str = "cuda"):
    import torch  # noqa: F401  (carga las DLL de CUDA/cuDNN que usa onnxruntime)
    from rtmlib import YOLOX, RTMPose3d, Wholebody3d
    M = Wholebody3d.MODE["balanced"]
    det = YOLOX(M["det"], model_input_size=M["det_input_size"], backend="onnxruntime", device=device)
    pose = RTMPose3d(M["pose"], model_input_size=M["pose_input_size"], backend="onnxruntime", device=device)
    return det, pose


# ----------------------------------------------------------------------------------------------- geometría
def table_sides(cam) -> dict:
    """Signo de z del extremo de la mesa que queda a cada lado de la imagen."""
    from ..config import TABLE_HALF_L, TABLE_Y
    u = cam.project(np.array([[0, TABLE_Y, -TABLE_HALF_L], [0, TABLE_Y, TABLE_HALF_L]], float))[:, 0]
    left = -1.0 if u[0] < u[1] else 1.0
    return {"izq": left, "der": -left}


def in_court(x, z, side: float, margin: float = 0.0):
    """Zona de juego de un lado: su mitad, fuera de la planta de la mesa (detrás o al lado de su extremo) y
    dentro de la pista."""
    zz = z * side
    return (zz > 0.2) & ((zz > 1.2 - margin) | (np.abs(x) > 0.6 - margin)) & (np.abs(z) < 6.5) & (np.abs(x) < 4.5)


def _floor_of(cam, k2, sc, box, s: float, H: int):
    """Posición (x, z) en el suelo de una persona: el pie visible más bajo; si no hay pies (sale de cuadro),
    el centro de la cadera bajado a 0,9 m (aproximado, solo para elegir)."""
    best = None
    for j in FEET:
        if sc[j] > 0.4 and k2[j, 1] < H - 4 and (best is None or k2[j, 1] > k2[best, 1]):
            best = j
    if best is not None:
        p = cam.on_plane(k2[best, 0] * s, k2[best, 1] * s, FOOT_H[best])
    else:
        h = (k2[11] + k2[12]) / 2
        p = cam.on_plane(h[0] * s, h[1] * s, 0.9)
    return float(p[0]), float(p[2])


# ----------------------------------------------------------------------------------------------- apariencia
_HB, _SB, _VB = 12, 4, 4


def appearance(img, k2, sc) -> np.ndarray | None:
    """Histograma HSV (normalizado) del torso y del pantalón, a partir de los puntos del cuerpo."""
    out = []
    for quad in ((5, 6, 12, 11), (11, 12, 14, 13)):  # torso: hombros-caderas; pantalón: caderas-rodillas
        if min(sc[list(quad)]) < 0.3:
            return None
        P = k2[list(quad)].astype(np.float32)
        c = P.mean(0)
        P = c + (P - c) * 0.7  # se encoge para no coger fondo
        x0, y0 = np.maximum(P.min(0).astype(int), 0)
        x1, y1 = np.minimum(P.max(0).astype(int) + 1, [img.shape[1], img.shape[0]])
        if x1 - x0 < 4 or y1 - y0 < 4:
            return None
        crop = img[y0:y1, x0:x1]
        mask = np.zeros(crop.shape[:2], np.uint8)
        cv2.fillConvexPoly(mask, (P - [x0, y0]).astype(np.int32), 1)
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        h = cv2.calcHist([hsv], [0, 1, 2], mask, [_HB, _SB, _VB], [0, 180, 0, 256, 0, 256]).ravel()
        if h.sum() < 10:
            return None
        out.append(h / h.sum())
    return np.concatenate(out).astype(np.float32)


def dominant_color(img, k2, sc) -> np.ndarray | None:
    """Color medio (RGB) del torso: el que se usará para pintar al jugador."""
    q = [5, 6, 12, 11]
    if min(sc[q]) < 0.3:
        return None
    P = k2[q].astype(np.float32)
    c = P.mean(0)
    P = (c + (P - c) * 0.6).astype(np.int32)
    mask = np.zeros(img.shape[:2], np.uint8)
    cv2.fillConvexPoly(mask, P, 1)
    if mask.sum() < 10:
        return None
    return np.array(cv2.mean(img, mask)[:3][::-1])


# ----------------------------------------------------------------------------------------------- paso 1
NEAR, FAR_STEP, BOX_STEP = (26, 16), 6, 3  # fotogramas antes y después de un golpe; paso lejos de ellos; paso de las cajas


def frames_to_look(S: dict) -> np.ndarray:
    """Fotogramas del punto en los que se mira a los jugadores: todos cerca de cada golpe (lo que necesitan derecha/revés y
    la pala) y uno de cada ``FAR_STEP`` en el resto, que ``lift_track`` interpola."""
    look = np.zeros(S["n"], bool)
    look[::FAR_STEP] = True
    look[-1:] = True
    for e in S.get("event_list") or []:
        if e.get("label", "").startswith("Golpe"):
            look[max(0, e["f"] - NEAR[0]):e["f"] + NEAR[1] + 1] = True
    return look


def between(a: np.ndarray, b: np.ndarray, w: float) -> np.ndarray:
    """Cajas a una fracción ``w`` del camino entre dos detecciones: las de la misma persona se interpolan; las que solo están en
    una, valen en su mitad."""
    a, b = (np.asarray(q, float)[:, :4] if len(q) else np.zeros((0, 4)) for q in (a, b))
    if len(a) and len(b):
        lt, rb = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:], b[None, :, 2:])
        inter = np.prod(np.maximum(rb - lt, 0), 2)
        iou = inter / (np.prod(a[:, 2:] - a[:, :2], 1)[:, None] + np.prod(b[:, 2:] - b[:, :2], 1)[None] - inter)
    else:
        iou = np.zeros((len(a), len(b)))
    out, ua, ub = [], set(), set()
    for i, j in sorted(np.argwhere(iou > 0.3).tolist(), key=lambda q: -iou[q[0], q[1]]):
        if i not in ua and j not in ub:
            ua.add(i), ub.add(j)
            out.append((1 - w) * a[i] + w * b[j])
    out += [a[i] for i in range(len(a)) if i not in ua and w <= 0.5] + [b[j] for j in range(len(b)) if j not in ub and w > 0.5]
    return np.array(out).reshape(-1, 4)


def _watch(cap, look: np.ndarray, det):
    """(t, imagen, cajas) de los fotogramas de ``look``. En los tramos seguidos las personas se buscan cada ``BOX_STEP``."""
    wait, last = [], None  # fotogramas a la espera de la siguiente detección; última detección (t, cajas)
    for t in range(len(look)):
        if not look[t]:
            for q, im in wait:
                yield q, im, det(im)
            wait, last = [], None
            if not cap.grab():
                return
            continue
        ok, img = cap.read()
        if not ok:
            break
        if last is not None and t - last[0] < BOX_STEP:
            wait.append((t, img))
            continue
        boxes = det(img)
        for q, im in wait:
            yield q, im, between(last[1], boxes, (q - last[0]) / (t - last[0]))
        wait, last = [], (t, boxes)
        yield t, img, boxes
    for q, im in wait:
        yield q, im, det(im)


def detect_point(video, F0: int, n: int, models, cam, sides: dict, s: float, min_h: int = 60, look=None) -> dict:
    """Personas y pose de cuerpo entero de los candidatos que pisan la pista en F0 … F0+n−1. ``look``: en qué fotogramas se
    mira (``frames_to_look``); sin él, en todos."""
    look = np.ones(n, bool) if look is None else np.asarray(look, bool)
    det, pose = models
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, F0)
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    rows = []  # (t, box(5), k2(133,2), kz(133), sc(133), floor x, z, apariencia, color)
    for t, img, boxes in _watch(cap, look, det):
        cand = []
        for b in boxes:
            if b[3] - b[1] < min_h:
                continue
            # filtro previo con el pie de la caja: fuera de la pista, ni se estima la pose
            x, _, z = cam.on_plane((b[0] + b[2]) / 2 * s, min(b[3], H - 1) * s, 0.0)
            if b[3] < H - 4 and not any(in_court(x, z, sd, margin=0.6) for sd in sides.values()):
                continue
            cand.append(b)
        if not cand:
            continue
        kp, sc, _, k2 = pose(img, bboxes=[list(b[:4]) for b in cand])
        for b, kz, scr, kk in zip(cand, kp[..., 2], sc, k2):
            fx, fz = _floor_of(cam, kk, scr, b, s, H)
            rows.append((t, np.asarray(b[:4], np.float32), kk.astype(np.float32), kz.astype(np.float32),
                         scr.astype(np.float32), fx, fz, appearance(img, kk, scr), dominant_color(img, kk, scr)))
    cap.release()
    A = 2 * _HB * _SB * _VB
    return dict(
        n=n, H=H, look=look,
        t=np.array([r[0] for r in rows], np.int32),
        box=np.array([r[1] for r in rows], np.float32).reshape(-1, 4),
        k2=np.array([r[2] for r in rows], np.float32).reshape(-1, 133, 2),
        kz=np.array([r[3] for r in rows], np.float32).reshape(-1, 133),
        sc=np.array([r[4] for r in rows], np.float32).reshape(-1, 133),
        floor=np.array([(r[5], r[6]) for r in rows], np.float32).reshape(-1, 2),
        app=np.array([r[7] if r[7] is not None else np.full(A, np.nan, np.float32) for r in rows],
                     np.float32).reshape(-1, A),
        color=np.array([r[8] if r[8] is not None else np.full(3, np.nan) for r in rows], np.float32).reshape(-1, 3),
    )


# ----------------------------------------------------------------------------------------------- paso 2
def _hips(D: dict) -> np.ndarray:
    return (D["k2"][:, 11] + D["k2"][:, 12]) / 2


def seated_spots(points: list, radius: float = 0.03, stay: float = 0.6, share: float = 0.5) -> np.ndarray:
    """Sitios de la imagen (cadera, en alturas de imagen) donde hay alguien quieto casi todo el partido: el árbitro
    o el público, nunca un jugador. ``points``: [(n, t, caderas)], con n = fotogramas mirados. Un sitio cuenta si está ocupado al menos ``stay``
    del tiempo en al menos ``share`` de los puntos."""
    points = [p for p in points if len(p[1])]
    if len(points) < 6:
        return np.zeros((0, 2))
    # propuestas: en cada punto, la cadera más repetida de cada zona de la imagen
    cand = np.concatenate([h[np.unique(np.round(h / (2 * radius)), axis=0, return_index=True)[1]] for _, _, h in points])
    cand = cand[np.unique(np.round(cand / radius), axis=0, return_index=True)[1]]
    busy = np.zeros((len(points), len(cand)))
    for i, (n, t, h) in enumerate(points):
        near = np.linalg.norm(h[:, None] - cand[None], axis=2) < radius
        for j in np.flatnonzero(near.sum(0) >= stay * n):
            busy[i, j] = len(np.unique(t[near[:, j]])) / n
    return cand[(busy >= stay).mean(0) >= share]


@lru_cache(4)
def _match_spots(run_dir: str) -> np.ndarray:
    pts = []
    for f in sorted(Path(run_dir).glob("points/*/players.npz")):
        with np.load(f) as z:
            pts.append((int(z["look"].sum()) if "look" in z else int(z["n"]), z["t"], _hips({"k2": z["k2"]}) / int(z["H"])))
    return seated_spots(pts)


def select_side(D: dict, side: float, miss: float = 2.5, out: float = 6.0, step: float = 0.25, spots=None) -> np.ndarray:
    """Viterbi: índice del candidato elegido para un lado en cada fotograma (−1 = nadie). ``spots``: sitios de quien
    está sentado todo el partido (``seated_spots``)."""
    t = D["t"]
    seen = np.flatnonzero(D["look"]) if "look" in D else np.arange(D["n"])  # en los demás no se ha mirado: se quedan en −1
    n, gaps = len(seen), np.diff(seen)
    by_t = [np.nonzero(t == i)[0] for i in seen]
    states = [np.concatenate([[-1], c]) for c in by_t]
    fl, box, hip = D["floor"], D["box"], _hips(D)
    tall = np.maximum(box[:, 3] - box[:, 1], 20.0)
    seated = np.zeros(len(t), bool)
    if spots is not None and len(spots) and len(t):
        seated = (np.linalg.norm(hip[:, None] / D["H"] - spots[None], axis=2) < 0.03).any(1)

    def unary(i):
        if i < 0:
            return miss
        x, z = fl[i]
        h = box[i, 3] - box[i, 1]
        u = 0.0 if in_court(x, z, side) else (1.5 if in_court(x, z, side, margin=0.4) else out)
        return u + (out if seated[i] else 0.0) + 40.0 / max(h, 20.0) - float(np.mean(D["sc"][i, :17]))

    def pair(a, b, gap):
        if a < 0 or b < 0:
            return 0.0 if a == b else 0.8
        # si no se le ven los pies, su sitio en el suelo salta aunque no se mueva: entonces vale lo que se mueve en la imagen
        d = min(float(np.hypot(*(fl[a] - fl[b]))), 2.0 * float(np.hypot(*(hip[a] - hip[b]))) / min(tall[a], tall[b]))
        return min((d / (step * gap)) ** 2, 12.0)

    cost = np.array([unary(i) for i in states[0]])
    back = []
    for f in range(1, n):
        S0, S1 = states[f - 1], states[f]
        C = np.array([[cost[a] + pair(sa, sb, gaps[f - 1]) for a, sa in enumerate(S0)] for sb in S1])
        arg = C.argmin(1)
        back.append(arg)
        cost = C[np.arange(len(S1)), arg] + np.array([unary(i) for i in S1])
    k = int(cost.argmin())
    path = [int(states[n - 1][k])]
    for f in range(n - 1, 0, -1):
        k = int(back[f - 1][k])
        path.append(int(states[f - 1][k]))
    out = np.full(D["n"], -1, np.int64)
    out[seen] = path[::-1]
    return out


# ----------------------------------------------------------------------------------------------- paso 3
def _median_fill(a: np.ndarray, k: int = 7) -> np.ndarray:
    """Mediana móvil ignorando NaN e interpolación lineal de los huecos."""
    n = len(a)
    out = np.full(n, np.nan)
    for i in range(n):
        w = a[max(0, i - k // 2):i + k // 2 + 1]
        w = w[np.isfinite(w)]
        if len(w):
            out[i] = np.median(w)
    ok = np.isfinite(out)
    if ok.sum() >= 2:
        out[~ok] = np.interp(np.nonzero(~ok)[0], np.nonzero(ok)[0], out[ok])
    elif ok.sum() == 1:
        out[:] = out[ok][0]
    return out


def _nsmooth(a: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussiana a lo largo del tiempo (eje 0) que ignora los NaN (convolución normalizada); los huecos
    siguen siendo huecos."""
    if sigma <= 0:
        return a
    r = int(3 * sigma)
    w = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    ok = np.isfinite(a)
    n = len(a)  # "full" y recorte: con "same", una serie más corta que el núcleo saldría con su longitud
    num = np.apply_along_axis(lambda x: np.convolve(x, w, "full")[r:r + n], 0, np.where(ok, a, 0.0))
    den = np.apply_along_axis(lambda x: np.convolve(x, w, "full")[r:r + n], 0, ok.astype(float))
    out = num / np.maximum(den, 1e-9)
    out[~ok] = np.nan
    return out


LEG_WB = [13, 14, 15, 16, 17, 18, 19, 20, 21, 22]  # rodillas, tobillos, pies (COCO-WholeBody)
ARM_WB = [7, 8, 9, 10]  # codos, muñecas


def table_hull(cam) -> np.ndarray:
    """Silueta de la mesa en la imagen (px del vídeo original): envolvente de la caja tablero-suelo."""
    C = np.array([[x, y, z] for x in (-.7625, .7625) for y in (0, .76) for z in (-1.37, 1.37)])
    return cv2.convexHull(cam.project(C).astype(np.float32))


def behind_table(D: dict, idx: np.ndarray, cam, s: float, side: float, min_score: float = 0.3) -> np.ndarray:
    """(n, 133) bool: puntos de las piernas que la cámara no ve y que la red de pose se inventa (a menudo con
    confianza alta): fuera de la imagen (jugador cortado por abajo), con poca confianza, o, para el jugador del otro
    lado de la mesa, dentro de la silueta de la mesa."""
    n, H = D["n"], D["H"]
    W = round(H * 16 / 9)
    out = np.zeros((n, 133), bool)
    far = np.sign(side) != np.sign(cam.center[2])  # al otro lado de la mesa, visto desde la cámara
    hull = table_hull(cam) if far else None
    for f in range(n):
        i = idx[f]
        if i < 0:
            continue
        for j in LEG_WB + ARM_WB:
            x, y = D["k2"][i, j]
            if not (4 <= x <= W - 4 and 4 <= y <= H - 4) or D["sc"][i, j] < min_score:
                out[f, j] = True
            elif far and j in LEG_WB:
                out[f, j] = cv2.pointPolygonTest(hull, (float(x * s), float(y * s)), False) >= 0
    return out


def lift_track(D: dict, idx: np.ndarray, cam, s: float, max_gap: int = 12, sigma_2d: float = 1.0,
               sigma_z: float = 2.0, sigma_d: float = 3.0, floor_y: float = 0.0, hidden=None) -> list:
    """3D métrico (n × [None | (133, 3)]) del candidato elegido en cada fotograma. ``floor_y``: altura del suelo
    efectivo de la cámara (``estimate_floor``). ``hidden`` (n, 133): puntos tapados (``behind_table``), que no
    sirven para apoyar el cuerpo en el suelo."""
    n, H = D["n"], D["H"]
    R, tv = cam.R, np.asarray(cam.tvec, float).reshape(3)
    Kinv = np.linalg.inv(cam.K)
    rays = [None] * n
    depth0 = np.full(n, np.nan)
    hip_h = []
    # suavizado temporal (ignorando huecos): 2D ligero, para no perder la velocidad del brazo; profundidades
    # relativas de la red algo más, que es lo que más tiembla
    sel = idx >= 0
    K2 = np.full((n, 133, 2), np.nan)
    KZ = np.full((n, 133), np.nan)
    K2[sel], KZ[sel] = D["k2"][idx[sel]], D["kz"][idx[sel]]
    K2, KZ = _nsmooth(K2, sigma_2d), _nsmooth(KZ, sigma_z)
    for f in range(n):
        i = idx[f]
        if i < 0:
            continue
        k2, kz, sc = K2[f], KZ[f], D["sc"][i]
        # jugador casi fuera de la imagen (menos de 2 de hombros y caderas dentro): el cuerpo sería inventado
        W = round(H * 16 / 9)
        inside = [(4 <= k2[j, 0] <= W - 4) and (4 <= k2[j, 1] <= H - 4) and sc[j] > 0.3 for j in (5, 6, 11, 12)]
        if sum(inside) < 2:
            continue
        r = (Kinv @ np.c_[k2 * s, np.ones(133)].T).T  # rayos en la cámara, z = 1
        rays[f] = (r, kz)
        # profundidad del cuerpo: el pie visible más bajo, apoyado a su altura
        feet = [j for j in FEET if sc[j] > 0.4 and k2[j, 1] < H - 4 and (hidden is None or not hidden[f, j])]
        if feet:
            j = max(feet, key=lambda q: k2[q, 1])
            X = cam.on_plane(k2[j, 0] * s, k2[j, 1] * s, FOOT_H[j] + floor_y)
            Zj = (R @ X + tv)[2]
            depth0[f] = Zj - kz[j]
    # sin pies: la altura de la cadera del propio jugador en los fotogramas con pies
    for f in range(n):
        if rays[f] is not None and np.isfinite(depth0[f]):
            r, kz = rays[f]
            hip = (_world(r[11] * (depth0[f] + kz[11]), R, tv) + _world(r[12] * (depth0[f] + kz[12]), R, tv)) / 2
            hip_h.append(hip[1])
    hh = float(np.median(hip_h)) if hip_h else 0.9
    by_feet = np.isfinite(depth0)
    for f in range(n):
        if rays[f] is not None and not np.isfinite(depth0[f]):
            r, kz = rays[f]
            # altura (y mundo) de la cadera en función de la profundidad base d: lineal en d
            c = r[11] / 2 + r[12] / 2
            off = (r[11] * kz[11] + r[12] * kz[12]) / 2
            a = (R.T @ c)[1]
            b = (R.T @ (off - tv))[1]
            if abs(a) > 1e-6:
                depth0[f] = (hh - b) / a
    # la profundidad por la altura de la cadera está peor condicionada que por los pies (rayo casi horizontal, ~3 cm
    # por píxel a 6 m), y al alternar entre las dos fuentes hay saltos: mediana más ancha y el doble de suavizado
    # donde no hay pies visibles
    dm = _median_fill(depth0, 9)
    wb = np.clip(np.nan_to_num(_nsmooth((~by_feet).astype(float), 3.0), nan=0.0), 0, 1)
    d = (1 - wb) * _nsmooth(dm, sigma_d) + wb * _nsmooth(dm, 2 * sigma_d)
    out = [None] * n
    last = -1
    for f in range(n):
        if rays[f] is None or not np.isfinite(d[f]):
            continue
        r, kz = rays[f]
        out[f] = np.array([_world(r[j] * (d[f] + kz[j]), R, tv) for j in range(133)], np.float32)
        if 0 <= last and 1 < f - last <= max_gap + 1:  # huecos cortos: interpolación
            for g in range(last + 1, f):
                w = (g - last) / (f - last)
                out[g] = (1 - w) * out[last] + w * out[f]
        last = f
    return out


def _world(Xc, R, tv):
    return R.T @ (Xc - tv)


# ----------------------------------------------------------------------------------------------- por punto
def _point_job(args):
    run_dir, pid, video, cal, W4, H4, device = args
    from ..calib.table import calibrate
    d = Path(run_dir) / "points" / str(pid)
    S = json.loads((d / "scene.json").read_text())
    cam, _ = calibrate(cal, W4, H4)
    cap = cv2.VideoCapture(str(video))
    s = W4 / cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    cap.release()
    sides = table_sides(cam)
    t0 = time.time()
    global _MODELS
    if _MODELS is None:
        _MODELS = load_models(device)
    D = detect_point(video, S["frame0"], S["n"], _MODELS, cam, sides, s, look=frames_to_look(S))
    np.savez_compressed(d / "players.npz", **D)
    return pid, round(time.time() - t0, 1), int(len(D["t"]))


_MODELS = None


def tracks_for_point(run_dir, pid, cam, s) -> dict:
    """Selección por lado (paso 2) a partir de ``players.npz``: {lado: idx}."""
    D = dict(np.load(Path(run_dir) / "points" / str(pid) / "players.npz"))
    D["n"], D["H"] = int(D["n"]), int(D["H"])
    sides = table_sides(cam)
    spots = _match_spots(str(run_dir))
    return D, {k: select_side(D, v, spots=spots) for k, v in sides.items()}


# ----------------------------------------------------------------------------------------------- paso 4
def _track_app(D, idx):
    sel = idx[idx >= 0]
    A = D["app"][sel]
    A = A[np.isfinite(A).all(1)]
    C = D["color"][sel]
    C = C[np.isfinite(C).all(1)]
    return (A.mean(0) if len(A) else None), (np.median(C, 0) if len(C) else None), len(A)


def _bhat_all(H: np.ndarray) -> np.ndarray:
    """Distancia de Bhattacharyya entre todos los puntos (torso y pantalón, a medias)."""
    r, h = np.sqrt(H), H.shape[1] // 2
    return 1 - (r[:, :h] @ r[:, :h].T + r[:, h:] @ r[:, h:].T) / 2


def assign_identities(apps: dict, games: dict | None = None, min_ratio: float = 2.0) -> tuple[dict, dict]:
    """apps: {pid: {"izq": hist, "der": hist}} → ({pid: swap 0/1}, {pid: margen}).
    swap 0: el jugador A está a la izquierda en ese punto. A es el de la izquierda en el primer punto.

    Cada lado se compara solo consigo mismo a lo largo del partido: con la cámara en un extremo, el de cerca y el de
    lejos se ven tan distintos (luz, tamaño, piernas tapadas) que comparar un lado con el otro no dice quién es quién.
    Los puntos se parten en dos grupos (antes y después de cambiar de lado); si no están bien separados, no hubo cambio."""
    pids = sorted(p for p, v in apps.items() if v.get("izq") is not None and v.get("der") is not None)
    if not pids:
        return {}, {}
    S = sum(_bhat_all(np.array([apps[p][s] for p in pids])) for s in SIDES) / 2
    n = len(pids)
    group = np.zeros(n, int)
    margin = np.zeros(n)
    if n > 2:
        J = np.eye(n) - 1 / n
        v = np.linalg.eigh(J @ -S @ J)[1][:, -1]
        g = (v * (1 if v[0] >= 0 else -1) < 0).astype(int)
        same = g[:, None] == g[None]
        off = ~np.eye(n, dtype=bool)
        if g.any() and (same & off).any() and S[~same].mean() > min_ratio * S[same & off].mean():
            group = g
            margin = np.array([S[i, g != g[i]].mean() - S[i, (g == g[i])].mean() for i in range(n)])
    swap = {p: int(k) for p, k in zip(pids, group)}
    # refuerzo por juego: dentro de un juego los lados no cambian (salvo el decisivo, a mitad); un punto poco claro
    # sigue a sus vecinos del mismo juego
    clear = {p: m >= 0.3 * np.median(margin) for p, m in zip(pids, margin)}
    for p in apps:
        if clear.get(p):
            continue
        near = sorted((q for q in pids if clear[q] and (not games or games.get(q) == games.get(p))), key=lambda q: abs(q - p))[:3]
        if near:
            swap[p] = int(2 * sum(swap[q] for q in near) > len(near))
    return swap, {p: round(float(m), 3) for p, m in zip(pids, margin)}


# ----------------------------------------------------------------------------------------------- todo
def hand_votes(D: dict, idx: np.ndarray, S: dict, cam, s: float) -> tuple[int, int]:
    """Votos (izquierda, derecha) de la mano de la pala: en los golpes, la muñeca más cercana a la bola en la imagen.
    Solo en los golpes y sin la profundidad: el resto del tiempo la bola pasa cerca de cualquiera de las dos."""
    ball, votes = S.get("ball") or [], [0, 0]
    hits = [e["f"] for e in S.get("event_list") or [] if e.get("label", "").startswith("Golpe")]
    for f in sorted({f + d for f in hits for d in range(-2, 3)}):
        if not 0 <= f < min(len(ball), len(idx)) or ball[f] is None or idx[f] < 0:
            continue
        i = idx[f]
        u = cam.project(np.asarray([ball[f]], float) / 1000)[0] / s
        left, right = np.linalg.norm(D["k2"][i][[9, 10]] - u, axis=1) / max(D["box"][i][3] - D["box"][i][1], 20.0)
        if min(left, right) < 0.3:
            votes[int(right < left)] += 1
    return votes[0], votes[1]


def estimate_floor(strokes_: list, cam) -> tuple[float, dict]:
    """Suelo efectivo a partir de los golpes: en el contacto la mano y la bola están a la misma distancia de la
    cámara. Si la bola queda k veces más lejos (mediana), los jugadores están k veces demasiado cerca: llevarlos a
    lo largo de sus rayos (la imagen no cambia) equivale a apoyar los pies en un suelo a (1 − k)·altura de la
    cámara. Devuelve (altura del suelo, estadísticas)."""
    k = np.array([x["depth_ratio"] for x in strokes_ if x.get("depth_ratio")])
    if len(k) < 10:
        return 0.0, dict(n=int(len(k)))
    km = float(np.median(k))
    h = (1 - km) * float(cam.center[1])
    return round(h, 3), dict(n=int(len(k)), k_median=round(km, 3),
                             k_p10_p90=[round(float(v), 3) for v in np.percentile(k, [10, 90])])


def standing_heights(run_dir, ids) -> dict:
    """Estatura aproximada de cada jugador: altura de los ojos cuando está de pie (rodillas rectas y tronco
    vertical) + 0,115 m, mediana."""
    H = {}
    for pid in ids:
        S = json.loads((Path(run_dir) / "points" / str(pid) / "scene.json").read_text())
        fy = S.get("floor_y", 0.0)
        for k, v in S["players"].items():
            for f in v:
                if not f:
                    continue
                q = np.asarray(f, float).reshape(33, 3) / 1000

                def ang(a, b, c):
                    u, w = q[a] - q[b], q[c] - q[b]
                    return np.degrees(np.arccos(np.clip(u @ w / np.linalg.norm(u) / np.linalg.norm(w), -1, 1)))
                t = (q[11] + q[12]) / 2 - (q[23] + q[24]) / 2
                if min(ang(23, 25, 27), ang(24, 26, 28)) > 165 and t[1] / np.linalg.norm(t) > 0.95:
                    H.setdefault(k, []).append((q[2, 1] + q[5, 1]) / 2 - fy + 0.115)
    return {k: dict(height_m=round(float(np.median(v)), 2), frames=len(v)) for k, v in H.items()}


def run_match_players(cfg, run_dir, points=None, workers: int = 2, device: str = "cuda", redetect: bool = False,
                      floor_y: float | None = None, log=print) -> dict:
    """``floor_y``: altura del suelo efectivo; None = la de ``cfg.floor_y`` o, si no hay, se estima con los golpes
    (una primera pasada con el suelo a 0 y otra con el suelo estimado)."""
    if floor_y is None:
        floor_y = getattr(cfg, "floor_y", None)
    if floor_y is None:
        run_match_players(cfg, run_dir, points, workers, device, redetect, floor_y=0.0, log=lambda *a: None)
        from ..calib.table import calibrate
        from ..io.stream import stream_info
        info = stream_info(cfg.video)
        cam, _ = calibrate(cfg.calibration, info.width, info.height)
        st = json.loads((Path(run_dir) / "players.json").read_text())["strokes"]
        floor_y, est = estimate_floor(st, cam)
        log(f"  suelo efectivo estimado con {est.get('n')} golpes: {floor_y:+.3f} m "
            f"(la bola queda {est.get('k_median', 1):.3f} veces más lejos que la mano; p10–p90 {est.get('k_p10_p90')})")
        return run_match_players(cfg, run_dir, points, workers, device, False, floor_y=floor_y, log=log)
    return _run(cfg, run_dir, points, workers, device, redetect, floor_y, log)


def _run(cfg, run_dir, points, workers, device, redetect, floor_y, log) -> dict:
    from concurrent.futures import ProcessPoolExecutor

    from ..calib.table import calibrate
    from ..io.stream import stream_info
    from ..scene.export import _mm
    run_dir = Path(run_dir)
    info = stream_info(cfg.video)
    W4, H4 = info.width, info.height
    video = cfg.preview_video or cfg.video
    ids = sorted(int(p.name) for p in (run_dir / "points").iterdir()
                 if p.is_dir() and p.name.isdigit() and (p / "scene.json").exists())
    ids = [i for i in ids if points is None or i in points]
    todo = [i for i in ids if redetect or not (run_dir / "points" / str(i) / "players.npz").exists()]
    t0 = time.time()
    if todo:
        log(f"  personas y pose en la GPU: {len(todo)} puntos")
        with ProcessPoolExecutor(workers) as ex:
            for pid, sec, nc in ex.map(_point_job, [(str(run_dir), i, str(video), cfg.calibration, W4, H4, device)
                                                    for i in todo]):
                log(f"    punto {pid}: {nc} candidatos, {sec} s")
    cam, _ = calibrate(cfg.calibration, W4, H4)
    cap = cv2.VideoCapture(str(video))
    s = W4 / cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    cap.release()
    # selección y apariencia de todos los puntos (también los que no se han vuelto a detectar)
    all_ids = sorted(int(p.name) for p in (run_dir / "points").iterdir()
                     if p.is_dir() and p.name.isdigit() and (p / "players.npz").exists())
    tracks, apps, cols = {}, {}, {}
    for pid in all_ids:
        D, idx = tracks_for_point(run_dir, pid, cam, s)
        tracks[pid] = (D, idx)
        apps[pid], cols[pid] = {}, {}
        for side, ix in idx.items():
            a, c, _ = _track_app(D, ix)
            apps[pid][side], cols[pid][side] = a, c
    games = _games(run_dir)
    swap, margin = assign_identities(apps, games)
    names = list(getattr(cfg, "players", None) or ["Jugador A", "Jugador B"])
    # color y mano de cada identidad sobre todo el partido
    colA, colB, hand = [], [], {"A": [0.0, 0.0], "B": [0.0, 0.0]}
    res = {}
    for pid in ids:
        D, idx = tracks[pid]
        sw = swap.get(pid, 0)
        who = {"izq": "A" if sw == 0 else "B", "der": "B" if sw == 0 else "A"}
        S = json.loads((run_dir / "points" / str(pid) / "scene.json").read_text())
        players, side_of, cov, feet_hidden, unseen = {}, {}, {}, {}, {}
        for side, ix in idx.items():
            hid = behind_table(D, ix, cam, s, table_sides(cam)[side])
            P = lift_track(D, ix, cam, s, floor_y=floor_y, hidden=hid)
            k = who[side]
            # piernas no vistas (tobillo izq./der., rodilla izq./der.), para reconstruirlas en ``plant_feet``
            feet_hidden[k] = hid[:, [15, 16, 13, 14]].astype(int).tolist()
            # todas las articulaciones de brazos y piernas no vistas, en el orden de ``feet.UNSEEN_MP``
            unseen[k] = hid[:, [7, 8, 9, 10, 13, 14, 15, 16]].astype(int).tolist()
            players[k] = [None if q is None else _mm(q[WB_TO_MP]) for q in P]
            side_of[k] = side
            cov[k] = round(sum(q is not None for q in P) / max(1, len(P)), 3)
            c = cols[pid][side]
            if c is not None:
                (colA if k == "A" else colB).append(c)
            votes = hand_votes(D, ix, S, cam, s)
            hand[k] = [hand[k][0] + votes[0], hand[k][1] + votes[1]]
        S["players"] = players
        S["player_side"] = side_of
        S["feet_hidden"] = feet_hidden
        S["unseen"] = unseen
        S["side_z"] = {k: float(v) for k, v in table_sides(cam).items()}
        S["floor_y"] = floor_y
        txt = json.dumps(S, separators=(",", ":"))
        (run_dir / "points" / str(pid) / "scene.json").write_text(txt)
        res[pid] = dict(cov=cov, swap=sw, margin=margin.get(pid))
    pinfo = {}
    for k, cl, nm in (("A", colA, names[0]), ("B", colB, names[1] if len(names) > 1 else "Jugador B")):
        c = np.median(cl, 0) if cl else np.array([200, 60, 60])
        pinfo[k] = dict(name=nm, color=_display_color(c), shirt="#%02x%02x%02x" % tuple(int(v) for v in np.clip(c, 0, 255)),
                        hand="R" if hand[k][1] >= hand[k][0] else "L", hand_votes=hand[k])
    from .paddle import paddle_track, reach_ball, strokes
    from .stroke_side import classify
    from .feet import fix_arms, ground_depth, limb_lengths, plant_feet, ray_limbs
    # estatura de cada jugador (de pie, con la pose de la primera pasada) → longitudes de brazos y piernas
    h0 = standing_heights(run_dir, ids)
    seg = {k: limb_lengths(h0.get(k, {}).get("height_m", 1.75)) for k in pinfo}
    hands = {k: v["hand"] for k, v in pinfo.items()}
    all_strokes = []
    sides = classify(run_dir, tracks, {i: json.loads((run_dir / "points" / str(i) / "scene.json").read_text()) for i in ids}, hands, cam)
    for pid in ids:
        p = run_dir / "points" / str(pid)
        S = json.loads((p / "scene.json").read_text())
        S["player_info"] = pinfo
        # pala: normal medida en los golpes válidos (impulso de la bola), interpolada entre golpes
        pl = {k: [None if q is None else np.asarray(q, float).reshape(33, 3) / 1000 for q in v]
              for k, v in S["players"].items()}
        # piernas: pies fijos en el suelo en los apoyos y libres al desplazarse, piernas no vistas reconstruidas,
        # longitudes del jugador y rodillas que se doblan hacia delante; brazos con sus longitudes
        feet_st = {}
        for k in pl:
            hid = (S.get("feet_hidden") or {}).get(k)
            uns = (S.get("unseen") or {}).get(k)
            # profundidad del cuerpo con todos los pies apoyados y vistos (no solo el más bajo)
            pl[k], _ = ground_depth(pl[k], cam.center, cam.R[2], floor_y, S.get("fps", 60.0), seg[k],
                                    None if hid is None else np.asarray(hid, bool))
            pl[k], _ = ray_limbs(pl[k], None if uns is None else np.asarray(uns, bool), cam.center, seg[k],
                                 floor_y=floor_y)
            pl[k], feet_st[k] = plant_feet(pl[k], floor_y, S.get("fps", 60.0),
                                           None if hid is None else np.asarray(hid, bool), seg[k], cam.center)
            pl[k], _ = fix_arms(pl[k], seg[k])
        st = strokes(S, pl, hands, cam, img_scale=s)
        S.pop("stroke_side", None)
        if pid in sides:  # derecha o revés: la red del esqueleto en vez de la regla geométrica (ver ``stroke_side``)
            S["stroke_side"] = {k: {str(f): v[0] for f, v in fs.items()} for k, fs in sides[pid].items()}
            for x in st:
                x["kind"] = sides[pid].get(x["who"], {}).get(x["f"], (None, x["kind"]))[1]
        S["strokes"] = st
        ball = S.get("ball") or []
        pads = {}
        for k, v in pl.items():
            mine = [x for x in st if x["who"] == k]
            con = [(x["f"], np.asarray(ball[x["f"]], float) / 1000, x["n"]) for x in mine]
            v = reach_ball(v, hands[k], con, cam.center)
            pl[k] = v
            pads[k] = [None if q is None else _mm(q) for q in
                       paddle_track(v, hands[k], [(x["f"], x["n"], x["kind"], c[1]) for x, c in zip(mine, con)])]
        S["paddles"] = pads
        S["players"] = {k: [None if q is None else _mm(q) for q in v] for k, v in pl.items()}
        all_strokes += [dict(x, point=pid) for x in st]
        txt = json.dumps(S, separators=(",", ":"))
        (p / "scene.json").write_text(txt)
        if (p / "viewer").exists():
            (p / "viewer" / "poses.json").write_text(txt)
    fl, est = estimate_floor(all_strokes, cam)
    heights = standing_heights(run_dir, ids)
    (run_dir / "players.json").write_text(json.dumps(dict(player_info=pinfo, floor_y=floor_y, contact_check=est,
                                                          heights=heights, points=res, strokes=all_strokes), indent=1))
    log(f"  suelo {floor_y:+.3f} m · contacto bola/mano tras corregir: {est} · estaturas: "
        + ", ".join(f"{pinfo[k]['name']} {v['height_m']} m" for k, v in heights.items() if k in pinfo))
    for k in pinfo:
        mine = [x for x in all_strokes if x["who"] == k]
        log(f"  {pinfo[k]['name']}: {len(mine)} golpes medidos ({sum(x['kind'] == 'derecha' for x in mine)} de derecha, "
            f"{sum(x['kind'] == 'revés' for x in mine)} de revés)")
    log(f"  jugadores: {pinfo} · {time.time() - t0:.0f} s")
    return res


def _display_color(rgb) -> str:
    """Color de la camiseta para el visor: mismo tono, con luminosidad suficiente para verse sobre fondo oscuro
    (y gris claro si la camiseta es negra, blanca o gris)."""
    hsv = cv2.cvtColor(np.uint8([[np.clip(rgb, 0, 255)]]), cv2.COLOR_RGB2HSV)[0, 0].astype(float)
    if hsv[1] < 60:
        hsv[1], hsv[2] = 0, 215
    else:
        hsv[1], hsv[2] = max(hsv[1], 170), max(hsv[2], 220)
    r, g, b = cv2.cvtColor(np.uint8([[hsv]]), cv2.COLOR_HSV2RGB)[0, 0]
    return "#%02x%02x%02x" % (r, g, b)


def _games(run_dir) -> dict:
    """Juego de cada punto (suma de juegos del marcador antes del punto), si se conoce."""
    p = Path(run_dir) / "points.json"
    if not p.exists():
        return {}
    out = {}
    for q in json.loads(p.read_text())["points"]:
        sb = q.get("score_before")
        out[q["id"]] = None if not sb else int(sb[1] + sb[2])
    return out
