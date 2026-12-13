"""Pala de cada jugador: orientación medida en los golpes (con la bola 3D) e interpolada entre golpes.

A 60 fps la pala se mueve ~15 cm entre fotogramas al golpear: en la imagen es una estela, y los puntos de la mano
de la red de pose no bastan para su orientación (la dispersión de la normal vista desde la mano es de 40–55°,
frente a 14° vista desde el mundo). Lo que sí se mide bien es la bola: en cada golpe, el salto de
velocidad (impulso, v_salida − v_entrada) da hacia dónde mira la cara que golpea. Con efecto, la cara real va algo
más cerrada o abierta que el impulso (el roce la desvía); es la mejor medida disponible sin ver la pala.

- Golpes válidos: el jugador del lado de la bola, bola al alcance (detrás o al lado de su extremo, 0,4–2,2 m de
  alto), velocidades de entrada y salida razonables y bola cerca de su mano en la imagen.
- Derecha o revés: lado del cuerpo en que está la bola respecto a la línea de hombros (con la mano de la pala).
- Entre golpes: la normal de la cara de derecha (la opuesta a la medida en los reveses) se interpola (slerp)
  entre los golpes del mismo jugador. La normal manda: el mango es la dirección del antebrazo y la mano llevada
  al plano de la cara. Centro de la pala a 17 cm de la muñeca.

Formato (puntos de MediaPipe, 33 × 3 en metros): 11/12 hombros, 13/14 codos, 15/16 muñecas, 17/18 base del
meñique, 19/20 base del índice, 23/24 caderas.
"""
from __future__ import annotations

import numpy as np

HAND = {"R": dict(w=16, el=14, idx=20, pky=18), "L": dict(w=15, el=13, idx=19, pky=17)}
BLADE = 0.17  # centro de la pala desde la muñeca (m)


def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else v * 0


def ball_velocity(ball: list, f: int, k: int = 2):
    """(v_entrada, v_salida) en m/s alrededor del fotograma f con la bola ajustada (mm), o None."""
    need = (f - 1 - k, f - 1, f + 1, f + 1 + k)
    if min(need) < 0 or max(need) >= len(ball) or any(ball[i] is None for i in need):
        return None
    B = lambda i: np.asarray(ball[i], float) / 1000  # noqa: E731
    return (B(f - 1) - B(f - 1 - k)) * 60 / k, (B(f + 1 + k) - B(f + 1)) * 60 / k


def strokes(S: dict, players: dict, hands: dict, cam=None, img_scale: float = 2.0, max_px: float = 80) -> list:
    """Golpes válidos del punto: [{f, who, kind ("derecha"|"revés"), n (normal de la cara), speed_in, speed_out}].
    players: {quién: [None | (33, 3) en m]}, hands: {quién: "R"|"L"}."""
    side_z = S.get("side_z") or {"izq": 1.0, "der": -1.0}
    side_of = S.get("player_side") or {}
    ball = S.get("ball") or []
    out = []
    for e in S.get("event_list") or []:
        if e.get("label") != "Golpe":
            continue
        f = e["f"]
        v = ball_velocity(ball, f)
        if v is None or ball[f] is None:
            continue
        vin, vout = v
        b = np.asarray(ball[f], float) / 1000
        side = next((s for s, z in side_z.items() if np.sign(b[2]) == np.sign(z)), None)
        who = next((k for k, s in side_of.items() if s == side), None)
        if who is None or who not in players or f >= len(players[who]) or players[who][f] is None:
            continue
        q = players[who][f]
        H = HAND[hands.get(who, "R")]
        reach = (abs(b[2]) > 0.9 or abs(b[0]) > 0.9) and 0.4 < b[1] < 2.2 and abs(b[2]) < 4.5
        speeds = 2 < np.linalg.norm(vin) < 30 and 2 < np.linalg.norm(vout) < 30
        near = True
        if cam is not None:
            u = cam.project(np.array([b, q[H["idx"]]])) / img_scale
            near = np.linalg.norm(u[0] - u[1]) < max_px
        if not (reach and speeds and near):
            continue
        n = _unit(vout - vin)
        lat = q[12] - q[11]  # de hombro izquierdo a derecho
        lat[1] = 0
        rel = b - (q[23] + q[24]) / 2
        right = float(rel @ _unit(lat)) > 0
        fore = right if hands.get(who, "R") == "R" else not right
        st = dict(f=int(f), who=who, kind="derecha" if fore else "revés", n=[round(float(x), 3) for x in n],
                  speed_in=round(float(np.linalg.norm(vin)), 1), speed_out=round(float(np.linalg.norm(vout)), 1))
        if cam is not None:  # distancia a la cámara de la bola frente a la de la mano (a lo largo del rayo de la mano)
            hnd = (q[H["idx"]] + q[H["pky"]] + q[H["w"]]) / 3
            ray = _unit(hnd - cam.center)
            st["depth_ratio"] = round(float((b - cam.center) @ ray / np.linalg.norm(hnd - cam.center)), 4)
        out.append(st)
    return out


def _slerp(a, b, w):
    a, b = _unit(a), _unit(b)
    d = float(np.clip(a @ b, -1, 1))
    th = np.arccos(d)
    if th < 1e-4:
        return a
    if np.pi - th < 1e-3:  # opuestos: girar por un eje perpendicular cualquiera
        p = _unit(np.cross(a, [0, 1, 0]) if abs(a[1]) < 0.9 else np.cross(a, [1, 0, 0]))
        return _unit(np.cos(w * np.pi) * a + np.sin(w * np.pi) * p)
    return (np.sin((1 - w) * th) * a + np.sin(w * th) * b) / np.sin(th)


ARM = {"R": dict(sh=12, el=14, hand=(16, 18, 20, 22)), "L": dict(sh=11, el=13, hand=(15, 17, 19, 21))}
SIGMA = 4.0  # fotogramas: anchura de la corrección alrededor de cada golpe
BALL_R = 0.02


def _gauss(f, fc, sigma=SIGMA):
    return float(np.exp(-0.5 * ((f - fc) / sigma) ** 2))


def _depth_for(C, p, target, dist, cur):
    """Profundidad t a lo largo del rayo de p (desde C) que deja el punto a ``dist`` de ``target``; la más cercana a
    la actual ``cur`` (o la de máxima aproximación si no llega)."""
    u = _unit(p - C)
    t0 = float((target - C) @ u)
    perp2 = float(np.sum((target - C - t0 * u) ** 2))
    if perp2 >= dist ** 2:
        return t0
    h = np.sqrt(dist ** 2 - perp2)
    return min((t0 - h, t0 + h), key=lambda t: abs(t - cur))


def _search(C, p, cost, max_shift):
    """Profundidad a lo largo del rayo de p que minimiza ``cost(punto)`` (búsqueda en rejilla de 1 cm)."""
    u, d0 = _unit(p - C), np.linalg.norm(p - C)
    ts = d0 + np.arange(-max_shift, max_shift + 1e-9, 0.01)
    return float(ts[int(np.argmin([cost(C + t * u) for t in ts]))] - d0)


def reach_ball(frames: list, hand: str, contacts: list, cam_center, max_shift: float = 0.8) -> list:
    """En cada golpe la pala toca la bola: lleva la muñeca y la mano a lo largo de su propio rayo de la cámara (la
    imagen no cambia) hasta que la bola queda a la distancia de la hoja, y el codo a lo largo del suyo para
    conservar el antebrazo; la corrección entra y sale con una gaussiana de ``SIGMA`` fotogramas.
    contacts: [(f, bola (3)[, normal de la cara que golpea])]. Con la normal, la muñeca se coloca para que la bola
    quede sobre el plano de la cara y a la distancia de la hoja. Es la parte menos fiable de la pose (cuánto se estira el brazo hacia la cámara o en
    contra); el cuerpo, anclado por los pies, no se toca."""
    if not contacts:
        return frames
    C = np.asarray(cam_center, float)
    A = ARM[hand]
    w_i = A["hand"][0]
    good = [q for q in frames if q is not None]
    L_f = float(np.median([np.linalg.norm(q[w_i] - q[A["el"]]) for q in good])) if good else 0.27
    L_u = float(np.median([np.linalg.norm(q[A["el"]] - q[A["sh"]]) for q in good])) if good else 0.30
    shifts = []  # (f, desplazamiento de la muñeca, del codo)
    for c in contacts:
        fc, b = c[0], np.asarray(c[1], float)
        n = None if len(c) < 3 or c[2] is None else _unit(np.asarray(c[2], float))
        q = frames[fc] if 0 <= fc < len(frames) else None
        if q is None:
            continue
        w, e, sh = q[w_i], q[A["el"]], q[A["sh"]]

        def cost_w(x):
            d = b - x
            if n is None:
                return (np.linalg.norm(d) - BLADE) ** 2
            off = abs(d @ n) - BALL_R  # la bola sobre la cara
            inplane = np.linalg.norm(d - (d @ n) * n)  # y a la distancia de la hoja dentro de ella
            return off ** 2 + 0.5 * max(0.0, inplane - BLADE - 0.03) ** 2 + 0.1 * (np.linalg.norm(d) - BLADE) ** 2
        dlt = _search(C, w, cost_w, max_shift)
        w_new = C + _unit(w - C) * (np.linalg.norm(w - C) + dlt)

        def cost_e(x):  # el codo conserva el antebrazo y el brazo
            return (np.linalg.norm(x - w_new) - L_f) ** 2 + (np.linalg.norm(x - sh) - L_u) ** 2
        shifts.append((fc, dlt, _search(C, e, cost_e, max_shift)))
    out = []
    for f, q in enumerate(frames):
        if q is None or not shifts:
            out.append(q)
            continue
        fc, dw, de = max(shifts, key=lambda x: _gauss(f, x[0]))
        g = _gauss(f, fc)
        if g < 1e-3:
            out.append(q)
            continue
        q = q.copy()
        for j in A["hand"]:
            q[j] = q[j] + _unit(q[j] - C) * dw * g
        q[A["el"]] = q[A["el"]] + _unit(q[A["el"]] - C) * de * g
        out.append(q)
    return out


def paddle_track(frames: list, hand: str, hits: list) -> list:
    """Pala por fotograma: None o [centro (3), normal de la cara de derecha (3), mango (3)] en metros.
    hits: [(f, normal de la cara que golpea, "derecha"|"revés"[, bola (3)])] del jugador. La derecha y el revés
    golpean con caras opuestas: se interpola la normal de la cara de derecha (la opuesta en los reveses), para que la
    pala no dé media vuelta entre una derecha y un revés. Con la bola, alrededor del golpe el mango apunta de la
    muñeca a la bola (en el plano de la cara), para que la cara la toque."""
    aims = [(h[0], np.asarray(h[3], float)) for h in hits if len(h) > 3 and h[3] is not None]
    hits = [(h[0], np.asarray(h[1], float) * (1 if h[2] == "derecha" else -1)) for h in hits]
    H = HAND[hand]
    n_frames = len(frames)
    normals = [None] * n_frames
    if hits:
        hits = sorted(hits, key=lambda h: h[0])
        for f in range(n_frames):
            prev = [h for h in hits if h[0] <= f]
            nxt = [h for h in hits if h[0] > f]
            if prev and nxt:
                (f0, n0), (f1, n1) = prev[-1], nxt[0]
                normals[f] = _slerp(np.asarray(n0), np.asarray(n1), (f - f0) / (f1 - f0))
            else:
                normals[f] = np.asarray((prev[-1] if prev else nxt[0])[1], float)
    out = [None] * n_frames
    for f, q in enumerate(frames):
        if q is None:
            continue
        w, el = q[H["w"]], q[H["el"]]
        knuck = (q[H["idx"]] + q[H["pky"]]) / 2
        axis = _unit(0.5 * _unit(w - el) + 0.5 * _unit(knuck - w))
        n = normals[f]
        if n is None:  # sin golpes en el punto: la palma (índice − meñique × mango)
            n = np.cross(_unit(q[H["idx"]] - q[H["pky"]]), axis)
        # la normal manda (es la medida); el mango es la dirección del antebrazo y la mano llevada al plano de la cara
        n = _unit(np.asarray(n, float))
        a = axis - (axis @ n) * n
        if np.linalg.norm(a) < 0.2:  # antebrazo casi perpendicular a la cara: mango hacia arriba en su plano
            a = np.array([0.0, 1.0, 0.0]) - n[1] * n
        axis = _unit(a)
        if aims:  # cerca de un golpe: el mango hacia la bola (punto de contacto en la cara)
            fc, b = max(aims, key=lambda x: _gauss(f, x[0]))
            g = _gauss(f, fc)
            if g > 1e-3:
                side = 1.0 if (b - w) @ n >= 0 else -1.0  # la cara que toca es la del lado de la bola
                d = b - side * n * BALL_R - w
                d = d - (d @ n) * n
                if np.linalg.norm(d) > 1e-6:
                    axis = _unit((1 - g) * axis + g * _unit(d))
        if not np.any(n) or not np.any(axis):
            continue
        c = w + axis * BLADE
        out[f] = [*c, *n, *axis]
    return out
