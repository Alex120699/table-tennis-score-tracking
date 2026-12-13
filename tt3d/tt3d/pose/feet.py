"""Piernas y brazos anatómicos: pies apoyados, piernas no vistas reconstruidas y longitudes fijas.

La altura de los pies es lo que más falla de la pose desde una sola cámara: un pie apoyado puede salir 30 cm en el
aire o 15 cm bajo el suelo, y patina. Pero los jugadores levantan los pies al desplazarse, así que no se pegan
siempre al suelo: solo en los **apoyos**, tramos en que el pie apenas se desplaza en horizontal (velocidad
suavizada < ``V_STANCE``) durante al menos ``MIN_RUN`` fotogramas. En un apoyo el pie se queda en su posición
mediana con la planta en el suelo; entra y sale con una rampa de ``RAMP`` fotogramas. Fuera de los apoyos (el pie en
el aire) solo se quitan los picos y se impide que atraviese el suelo.

Con la cámara, un pie **visto** y apoyado va donde su rayo corta el suelo (la imagen manda: la red falla la
profundidad de los pies hasta un metro y dejaba el pie de atrás de una guardia ancha 0,35 m en el aire); el apoyo se
detecta con ese punto quieto. Antes, ``ground_depth`` mueve el cuerpo entero por sus rayos para que cada cadera
alcance su pie apoyado (``lift_track`` solo apoya el pie más bajo).

Piernas no vistas (``hidden``: tapadas por la mesa o fuera de la imagen): la red se inventa su posición, así que se
reconstruyen: trayectoria muy suavizada (``SIGMA_HIDDEN``), apoyadas en el suelo y al alcance de la cadera; si
tampoco se ve la rodilla, el pie va bajo la cadera, a la anchura de una postura de espera. La transición con los
fotogramas visibles es gradual. Un paso dado sin verse no se ve: el pie se desliza en vez de levantarse.

En todos los fotogramas la pierna conserva las longitudes del jugador (muslo y pierna medidos donde se ven), el pie
queda al alcance de la cadera y la rodilla se dobla hacia delante (IK de dos huesos); ``fix_arms`` hace lo mismo
con los brazos.

Formato MediaPipe-33: tobillo 27/28, talón 29/30, punta 31/32, rodilla 25/26, cadera 23/24.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter

LEGS = {"L": dict(hip=23, knee=25, foot=(27, 29, 31)), "R": dict(hip=24, knee=26, foot=(28, 30, 32))}
ARMS = {"L": dict(sh=11, el=13, w=15, hand=(17, 19, 21)), "R": dict(sh=12, el=14, w=16, hand=(18, 20, 22))}
SOLE = 0.03  # altura de los puntos de talón/punta sobre el suelo con el pie apoyado
V_STANCE = 0.7  # m/s
MAX_LOW = 0.45  # un pie más alto que esto nunca se da por apoyado
MIN_RUN = 8
RAMP = 4
SIGMA_HIDDEN = 5.0
STANCE_W = 0.12  # m: pie no visto, a esta distancia de la cadera hacia fuera


def _runs(mask):
    out, a = [], None
    for i, m in enumerate(list(mask) + [False]):
        if m and a is None:
            a = i
        elif not m and a is not None:
            out.append((a, i - 1))
            a = None
    return out


def _ik_knee(hip, ankle, knee0, L1, L2):
    """Articulación intermedia de una cadena de dos huesos (L1, L2) entre ``hip`` y ``ankle``, en el plano que
    marca ``knee0``."""
    d_vec = ankle - hip
    d = float(np.linalg.norm(d_vec))
    if d < 1e-6:
        return knee0
    u = d_vec / d
    dc = float(np.clip(d, abs(L1 - L2) + 1e-3, L1 + L2 - 1e-3))
    a = (L1 ** 2 - L2 ** 2 + dc ** 2) / (2 * dc)
    h = np.sqrt(max(L1 ** 2 - a ** 2, 0.0))
    v = (knee0 - hip) - ((knee0 - hip) @ u) * u
    nv = np.linalg.norm(v)
    if nv < 1e-6:
        return hip + u * a
    return hip + u * a + v / nv * h


def _fwd(q):
    """Dirección horizontal hacia la que mira el jugador, de la línea de caderas."""
    f = np.cross(np.array([0.0, 1.0, 0.0]), q[24] - q[23])
    f[1] = 0
    n = np.linalg.norm(f)
    return f / n if n > 1e-6 else np.array([0.0, 0.0, -1.0])


def _reach(hip, ankle, reach):
    """Desplazamiento horizontal del tobillo hacia la cadera para que la pierna llegue (0 si ya llega)."""
    d = ankle - hip
    if np.linalg.norm(d) <= reach:
        return np.zeros(3)
    dh = d.copy()
    dh[1] = 0
    k = np.sqrt(max(reach ** 2 - d[1] ** 2, 0.0)) / max(np.linalg.norm(dh), 1e-6)
    tgt = hip + dh * k
    return np.array([tgt[0] - ankle[0], 0.0, tgt[2] - ankle[2]])


def _median_len(P, a, b, mask):
    m = mask if mask.sum() >= 5 else (np.isfinite(P[:, a, 0]) & np.isfinite(P[:, b, 0]))
    return float(np.nanmedian(np.linalg.norm(P[m, a] - P[m, b], axis=1)))


# proporciones de los segmentos respecto a la estatura (Drillis y Contini, 1966)
SEG_RATIO = dict(thigh=0.245, shin=0.246, upper=0.186, fore=0.146)
# cadenas (raíz → articulación → extremo) y los puntos que se mueven con el extremo
CHAINS = [("thigh", "shin", 23, 25, 27, (29, 31)), ("thigh", "shin", 24, 26, 28, (30, 32)),
          ("upper", "fore", 11, 13, 15, (17, 19, 21)), ("upper", "fore", 12, 14, 16, (18, 20, 22))]
UNSEEN_MP = [13, 14, 15, 16, 25, 26, 27, 28]  # orden de las columnas de ``unseen``


def limb_lengths(height: float) -> dict:
    return {k: v * height for k, v in SEG_RATIO.items()}


KNEE_MIN = 0.25  # m sobre el suelo: en tenis de mesa nadie se arrodilla


def _on_ray(C, p, parent, L, ok_fn=None):
    """Desplazamiento a lo largo del rayo de p (desde C) que deja el punto a L de ``parent``. Hay dos soluciones
    (más cerca o más lejos de la cámara que el padre): la anatómicamente posible (``ok_fn``) más cercana a la de la
    red; si no llega, la de máxima aproximación."""
    d0 = np.linalg.norm(p - C)
    u = (p - C) / max(d0, 1e-9)
    t0 = float((parent - C) @ u)
    perp2 = float(np.sum((parent - C - t0 * u) ** 2))
    if perp2 >= L * L:
        return t0 - d0
    h = np.sqrt(L * L - perp2)
    cands = sorted((t0 - h, t0 + h), key=lambda t: abs(t - d0))
    if ok_fn is not None:
        good = [t for t in cands if ok_fn(C + u * t)]
        if good:
            cands = good
    return cands[0] - d0


ANK_GROUND = 0.09  # m: altura típica del tobillo con el pie apoyado (para cortar su rayo con el suelo)
DEPTH_MAX = 0.8  # m: corrección máxima de la profundidad del cuerpo


def ground_depth(frames: list, cam_center, cam_axis, floor_y: float, fps: float, lengths: dict, hidden=None,
                 sigma: float = 4.0) -> tuple[list, dict]:
    """Profundidad del cuerpo con **todos** los pies apoyados. ``lift_track`` apoya el cuerpo en el pie visible más
    bajo y el resto lo pone la red, que en los pies falla hasta 30 cm: con una guardia ancha el otro pie, apoyado en
    la imagen, quedaba a 1,1 m de su cadera (la pierna mide 0,86) y salía flotando. Cada pie visto y quieto en el
    suelo (su rayo corta el suelo en un punto que no se mueve durante ``MIN_RUN`` fotogramas) está donde lo dice la
    imagen; el cuerpo entero se mueve a lo largo de sus rayos (la imagen no cambia, como la profundidad base de
    ``lift_track``) lo mínimo para que cada cadera alcance su pie. La corrección se interpola entre apoyos y se
    suaviza. ``cam_axis``: eje óptico de la cámara en el mundo (fila 3 de R)."""
    n = len(frames)
    ok = np.array([q is not None for q in frames])
    if ok.sum() < MIN_RUN:
        return frames, {}
    C = np.asarray(cam_center, float)
    ax = np.asarray(cam_axis, float)
    P = np.full((n, 33, 3), np.nan)
    P[ok] = np.array([q for q in frames if q is not None])
    Hd = np.zeros((n, 2), bool)
    if hidden is not None:
        h = np.asarray(hidden, bool)
        Hd[:, :min(2, h.shape[1])] = h[:, :2]
    reach = 0.97 * (lengths["thigh"] + lengths["shin"])
    Gs, st = {}, {}
    for si, (sd, g) in enumerate(LEGS.items()):
        a_ = g["foot"][0]
        G = np.full((n, 3), np.nan)
        for f in np.flatnonzero(ok & ~Hd[:, si]):
            G[f] = _to_floor(C, P[f, a_], floor_y + ANK_GROUND)
        gok = np.isfinite(G).all(1)
        sp = np.full(n, np.inf)
        for a, b in _runs(gok):
            if b - a >= 2:
                cs = gaussian_filter1d(G[a:b + 1][:, [0, 2]], 2.0, axis=0, mode="nearest")
                sp[a:b + 1] = np.linalg.norm(np.gradient(cs, axis=0), axis=1) * fps
        low = P[:, a_, 1] - floor_y
        stance = gok & (sp < V_STANCE) & (low < MAX_LOW + 0.1)
        m = np.zeros(n, bool)
        for a, b in _runs(stance):
            if b - a + 1 >= MIN_RUN:
                m[a:b + 1] = True
        Gs[sd] = (G, m)
        st[sd] = round(float(m[ok].mean()), 3)
    ts = np.linspace(-DEPTH_MAX, DEPTH_MAX, 81)
    dt = np.full(n, np.nan)
    for f in np.flatnonzero(ok):
        cost = np.zeros_like(ts)
        used = False
        for sd, g in LEGS.items():
            G, m = Gs[sd]
            if not m[f]:
                continue
            used = True
            hp = P[f, g["hip"]]
            z = float((hp - C) @ ax)
            H = C + np.outer(1 + ts / z, hp - C)  # la cadera a lo largo de su rayo
            d = np.linalg.norm(H - G[f], axis=1)
            cost += np.maximum(d - reach, 0) + np.maximum(0.45 * reach - d, 0)
        if used:
            best = cost.min()
            cand = np.flatnonzero(cost <= best + 1e-3)
            dt[f] = ts[cand[np.argmin(np.abs(ts[cand]))]]
    have = np.isfinite(dt)
    if not have.any():
        return frames, dict(stance=st, moved=0.0)
    # entre apoyos se interpola (el error de profundidad de la red dura) y se suaviza, por tramos con pose
    D = np.zeros(n)
    for a, b in _runs(ok):
        idx = np.arange(a, b + 1)
        hv = have[a:b + 1]
        if hv.any():
            D[a:b + 1] = gaussian_filter1d(np.interp(idx, idx[hv], dt[a:b + 1][hv]), sigma, mode="nearest")
    out = []
    for f in range(n):
        if not ok[f]:
            out.append(None)
            continue
        q = P[f]
        z = (q - C) @ ax
        out.append((C + (q - C) * (1 + D[f] / np.maximum(z, 0.5))[:, None]).astype(np.float32))
    return out, dict(stance=st, moved=round(float(np.median(np.abs(D[ok]))), 3),
                     moved_p90=round(float(np.percentile(np.abs(D[ok]), 90)), 3))


def ray_limbs(frames: list, unseen, cam_center, lengths: dict, sigma: float = 1.5,
              floor_y: float = 0.0) -> tuple[list, dict]:
    """Codos, muñecas, rodillas y tobillos **vistos** se mueven a lo largo de su rayo de la cámara (la imagen no
    cambia) hasta que el hueso mide lo que mide el jugador (``lengths``, de su estatura); la mano y el pie se mueven
    con su extremo. La profundidad de la red en esas articulaciones es lo menos fiable (una rodilla visible salía a
    10 cm del suelo). Las no vistas (``unseen``: (n, 8) en el orden de ``UNSEEN_MP``) no se tocan aquí: las
    reconstruyen ``plant_feet`` y ``fix_arms``."""
    n = len(frames)
    ok = np.array([q is not None for q in frames])
    if ok.sum() < 3:
        return frames, {}
    C = np.asarray(cam_center, float)
    U = np.zeros((n, 33), bool)
    if unseen is not None:
        U[:, UNSEEN_MP] = np.asarray(unseen, bool)
    P = np.full((n, 33, 3), np.nan)
    P[ok] = np.array([q for q in frames if q is not None])
    out = P.copy()
    moved = {}
    for l1, l2, r, m, e, ext in CHAINS:
        # 1) la articulación intermedia, a L1 de la raíz; 2) el extremo, a L2 de la intermedia ya colocada
        for j, parent, L, carry in ((m, r, lengths[l1], ()), (e, m, lengths[l2], ext)):
            dt = np.full(n, np.nan)
            for f in np.flatnonzero(ok & ~U[:, j]):
                hip_y = out[f, parent, 1]
                okf = (lambda x, hy=hip_y: floor_y + KNEE_MIN <= x[1] <= hy + 0.1) if j in (25, 26) else None
                dt[f] = _on_ray(C, P[f, j], out[f, parent], L, okf)
            good = np.isfinite(dt)
            if good.sum() >= 2:  # suavizado del desplazamiento (sin mezclar tramos con y sin ver)
                for a, b in _runs(good):
                    if b > a:
                        dt[a:b + 1] = gaussian_filter1d(dt[a:b + 1], sigma, mode="nearest")
            for f in np.flatnonzero(good):
                u = P[f, j] - C
                u = u / np.linalg.norm(u)
                out[f, j] = P[f, j] + u * dt[f]
                for x in carry:
                    out[f, x] = P[f, x] + u * dt[f]
            moved[j] = round(float(np.nanmedian(np.abs(dt))), 3) if good.any() else None
    return [None if not ok[f] else out[f].astype(np.float32) for f in range(n)], moved


def _to_floor(C, p, h):
    """Punto del rayo de ``p`` (desde la cámara ``C``) a la altura ``h``; NaN si el rayo no baja."""
    u = p - C
    if not np.isfinite(u).all() or u[1] > -1e-6:
        return np.full(3, np.nan)
    return C + u * ((h - C[1]) / u[1])


def _reach_ray(C, hip, p, reach):
    """Desplazamiento que deja ``p`` al alcance de la cadera moviéndolo por su rayo (la imagen no cambia), lo
    mínimo; si el rayo no pasa a ese alcance, hacia la cadera (``_reach``)."""
    if C is None:
        return _reach(hip, p, reach)
    v = p - hip
    if np.linalg.norm(v) <= reach:
        return np.zeros(3)
    d0 = np.linalg.norm(p - C)
    u = (p - C) / max(d0, 1e-9)
    t0 = float((hip - C) @ u)
    perp2 = float(np.sum((hip - C - t0 * u) ** 2))
    if perp2 >= reach * reach:
        return _reach(hip, p, reach)
    h = np.sqrt(reach * reach - perp2)
    # de las dos soluciones del rayo y de acercarlo a la cadera, la que menos lo mueve sin dejarlo más de 10 cm
    # por encima de la más baja: la red falla la profundidad del pie y, por un rayo rasante, quedar al alcance
    # puede subirlo decenas de centímetros (o alejarlo casi un metro)
    cands = [u * (t - d0) for t in (t0 - h, t0 + h)] + [_reach(hip, p, reach)]
    ymin = min((p + dv)[1] for dv in cands)
    return min((dv for dv in cands if (p + dv)[1] <= ymin + 0.1), key=lambda dv: float(np.linalg.norm(dv)))


def plant_feet(frames: list, floor_y: float, fps: float, hidden=None, lengths: dict | None = None,
               cam_center=None) -> tuple[list, dict]:
    """frames: n × [None | (33, 3)] en metros; hidden: (n, 2) bool (tobillo izq./der. no visto) o (n, 4) (además
    rodilla izq./der.). Con ``cam_center``, un pie visto y apoyado va donde sus rayos cortan el suelo (la imagen
    manda; la profundidad de la red en los pies falla hasta 30 cm) y el apoyo se detecta con ese punto quieto.
    Devuelve (frames corregidos, estadísticas)."""
    C = None if cam_center is None else np.asarray(cam_center, float)
    n = len(frames)
    ok = np.array([q is not None for q in frames])
    if ok.sum() < MIN_RUN:
        return frames, {}
    P = np.full((n, 33, 3), np.nan)
    P[ok] = np.array([q for q in frames if q is not None])
    out = P.copy()
    H = np.zeros((n, 4), bool)
    if hidden is not None:
        h = np.asarray(hidden, bool)
        H[:, :h.shape[1]] = h
    hid_ank, hid_knee = H[:, :2], H[:, 2:]
    L_thigh, L_shin = {}, {}
    for i, (s, g) in enumerate(LEGS.items()):
        L_thigh[s] = _median_len(P, g["knee"], g["hip"], ok & ~hid_knee[:, i])
        L_shin[s] = _median_len(P, g["foot"][0], g["knee"], ok & ~hid_knee[:, i] & ~hid_ank[:, i])
        if lengths:  # las del jugador (de su estatura), iguales en las dos piernas
            L_thigh[s], L_shin[s] = lengths["thigh"], lengths["shin"]
    FWD = np.array([_fwd(P[f]) if ok[f] else np.zeros(3) for f in range(n)])
    # altura del tobillo sobre la planta (donde el pie se ve)
    ank_h = {}
    for i, (s, g) in enumerate(LEGS.items()):
        a_, h_, t_ = g["foot"]
        m = ok & ~hid_ank[:, i]
        d = P[m, a_, 1] - np.minimum(P[m, h_, 1], P[m, t_, 1])
        ank_h[s] = float(np.clip(np.median(d), 0.03, 0.12)) + SOLE if m.sum() >= 5 else 0.09
    stats = {}
    for si, (s, g) in enumerate(LEGS.items()):
        foot = list(g["foot"])
        F = P[:, foot]  # (n, 3, 3)
        reach = 0.97 * (L_thigh[s] + L_shin[s])
        # sin picos: mediana de 5 fotogramas, por tramos con pose
        Fm = F.copy()
        hw = np.zeros(n)
        for a, b in _runs(ok):
            if b - a >= 4:
                Fm[a:b + 1] = median_filter(F[a:b + 1], size=(5, 1, 1), mode="nearest")
            if b - a >= 2 and hid_ank[a:b + 1, si].any():
                hw[a:b + 1] = np.clip(gaussian_filter1d(hid_ank[a:b + 1, si].astype(float), 2.0, mode="nearest") * 1.5,
                                      0, 1)
                src = Fm[a:b + 1].copy()
                for t in range(b - a + 1):
                    if hid_knee[a + t, si]:  # sin rodilla: el pie bajo la cadera, en postura de espera
                        q = P[a + t]
                        out_dir = q[g["hip"]] - (q[23] + q[24]) / 2
                        out_dir[1] = 0
                        out_dir = out_dir / max(np.linalg.norm(out_dir), 1e-6)
                        tgt = q[g["hip"]] + out_dir * STANCE_W + FWD[a + t] * 0.05
                        src[t, :, 0] += tgt[0] - src[t, 0, 0]
                        src[t, :, 2] += tgt[2] - src[t, 0, 2]
                    elif hid_ank[a + t, si]:  # la rodilla se ve: el pie en el suelo, a una espinilla de ella
                        K = P[a + t, g["knee"]]
                        dy = K[1] - (floor_y + ank_h[s])
                        dh = src[t, 0] - K
                        dh[1] = 0
                        nh = np.linalg.norm(dh)
                        dh = dh / nh if nh > 1e-6 else FWD[a + t]
                        hd = np.sqrt(max(L_shin[s] ** 2 - dy ** 2, 0.0))
                        tgt = K + dh * hd
                        tgt[1] = K[1] - min(dy, L_shin[s]) if dy > L_shin[s] else floor_y + ank_h[s]
                        src[t] += tgt - src[t, 0]
                    if hid_ank[a + t, si]:  # forma del pie inventada: pie normal, talón y punta en la planta
                        fw = FWD[a + t]
                        drop = np.array([0.0, -(ank_h[s] - SOLE), 0.0])
                        src[t, 1] = src[t, 0] + drop - fw * 0.04
                        src[t, 2] = src[t, 0] + drop + fw * 0.15
                Fs = gaussian_filter1d(src, SIGMA_HIDDEN, axis=0, mode="nearest")
                lo = np.minimum(Fs[:, 1, 1], Fs[:, 2, 1]) - floor_y
                Fs[:, :, 1] += (SOLE - lo)[:, None]
                for t in range(len(Fs)):
                    Fs[t] += _reach(P[a + t, g["hip"]], Fs[t, 0], reach)
                w = hw[a:b + 1, None, None]
                Fm[a:b + 1] = (1 - w) * Fm[a:b + 1] + w * Fs
        # pie apoyado según la imagen: tobillo, talón y punta donde sus rayos cortan el suelo (a su altura)
        G = np.full_like(Fm, np.nan)
        Graw = np.full((n, 3), np.nan)  # tobillo en el suelo sin tocar: el apoyo se detecta con él
        if C is not None:
            for f in np.flatnonzero(ok & (hw < 0.5)):
                gf = np.array([_to_floor(C, Fm[f, j], floor_y + hh) for j, hh in enumerate((ank_h[s], SOLE, SOLE))])
                if not np.isfinite(gf).all():
                    continue
                ft = np.linalg.norm(gf[2] - gf[1])
                if not 0.12 <= ft <= 0.35:  # forma del pie imposible en el suelo (rayos rasantes): pie normal
                    d = gf[2] - gf[1]
                    d[1] = 0
                    nd = np.linalg.norm(d)
                    d = d / nd if nd > 1e-6 else FWD[f]
                    gf[1] = gf[0] + np.array([0, SOLE - ank_h[s], 0]) - d * 0.05
                    gf[2] = gf[0] + np.array([0, SOLE - ank_h[s], 0]) + d * 0.17
                Graw[f] = gf[0]
                gf += _reach_ray(C, P[f, g["hip"]], gf[0], reach)  # el pie entero, por el rayo del tobillo
                G[f] = gf
        gok = np.isfinite(G).all((1, 2))
        c = np.where(gok[:, None], Graw, Fm.mean(1))  # posición del pie para medir su velocidad
        low = np.minimum(Fm[:, 1, 1], Fm[:, 2, 1]) - floor_y
        sp = np.full(n, np.inf)
        for a, b in _runs(ok):
            if b - a >= 2:
                cs = gaussian_filter1d(c[a:b + 1, [0, 2]], 2.0, axis=0, mode="nearest")
                sp[a:b + 1] = np.linalg.norm(np.gradient(cs, axis=0), axis=1) * fps
        stance = ok & (sp < V_STANCE) & ((low < MAX_LOW) | gok)
        runs = [r for r in _runs(stance) if r[1] - r[0] + 1 >= MIN_RUN]
        # fuera de los apoyos, un pie visto que la red pone cerca del suelo va por su rayo hasta el suelo (la red
        # falla su profundidad hasta casi un metro); la mezcla es gradual
        near = gok & (low < 0.25)
        wm = np.clip(gaussian_filter1d(near.astype(float), 2.0, mode="nearest") * 1.5, 0, 1) * gok
        Fb = Fm.copy()
        Fb[gok] = (1 - wm[gok, None, None]) * Fm[gok] + wm[gok, None, None] * G[gok]
        T = np.zeros((n, 3, 3))  # pie objetivo en los apoyos y sus rampas
        w = np.zeros(n)
        for a, b in runs:
            gr = gok[a:b + 1]
            if gr.sum() >= max(3, (b - a + 1) // 2):  # visto: donde lo dice la imagen, quieto
                tgtF = np.median(G[a:b + 1][gr], 0)
            else:  # sin rayos útiles: la posición mediana de la red, con la planta en el suelo
                tgtF = np.median(Fm[a:b + 1], 0)
                tgtF[:, 1] += SOLE - np.median(low[a:b + 1])
            for f in range(max(0, a - RAMP), min(n, b + RAMP + 1)):
                if not ok[f]:
                    continue
                if a <= f <= b:
                    wf = 1.0
                else:  # rampa: entra y sale del apoyo gradualmente
                    e = a if f < a else b
                    wf = 0.5 * (1 + np.cos(np.pi * abs(f - e) / (RAMP + 1)))
                if wf > w[f]:
                    w[f], T[f] = wf, tgtF
        hyper = 0
        for f in np.flatnonzero(ok):
            newF = (1 - w[f]) * Fb[f] + w[f] * T[f]
            # nunca bajo el suelo (también con el pie en el aire): cada punto que lo atraviesa sube por su rayo
            # (la imagen no cambia); sin cámara, el pie entero
            for j, hh in enumerate((ank_h[s], SOLE, SOLE)):
                if newF[j, 1] < floor_y + hh - 1e-6:
                    q = None if C is None else _to_floor(C, newF[j], floor_y + hh)
                    if q is not None and np.isfinite(q).all() and np.linalg.norm(q - newF[j]) < 0.6:
                        newF[j] = q
            lo = min(newF[1, 1], newF[2, 1]) - floor_y
            if lo < SOLE - 1e-6:
                newF[:, 1] += SOLE - lo
            hp = P[f, g["hip"]]
            newF = newF + _reach_ray(C, hp, newF[0], reach)
            # forma del pie: la de un pie normal (la red a veces pone el talón 30 cm bajo el tobillo), con la
            # dirección talón→punta de la red en horizontal
            d = newF[2] - newF[1]
            d[1] = 0
            nd = np.linalg.norm(d)
            d = d / nd if nd > 0.03 else FWD[f]
            newF[1] = newF[0] + np.array([0, SOLE - ank_h[s], 0]) - d * 0.05
            newF[2] = newF[0] + np.array([0, SOLE - ank_h[s], 0]) + d * 0.17
            lo = min(newF[1, 1], newF[2, 1]) - floor_y
            if lo < SOLE - 1e-6:
                newF[:, 1] += SOLE - lo
            out[f, foot] = newF
            # rodilla: longitudes del jugador y flexión hacia delante
            k0 = P[f, g["knee"]]
            u = newF[0] - hp
            u = u / max(np.linalg.norm(u), 1e-6)
            v = (k0 - hp) - ((k0 - hp) @ u) * u
            fw = FWD[f] - (FWD[f] @ u) * u
            if hid_knee[f, si] or v @ fw < -0.02:
                hyper += int(not hid_knee[f, si])
                pole = hp + fw * 0.3 + (newF[0] - hp) * 0.5
            else:
                pole = k0
            out[f, g["knee"]] = _ik_knee(hp, newF[0], pole, L_thigh[s], L_shin[s])
        planted = np.zeros(n, bool)
        for a, b in runs:
            planted[a:b + 1] = True
        stats[s] = dict(stance_frac=round(float(planted[ok].mean()), 3), runs=len(runs),
                        hidden_frac=round(float((hw[ok] > 0.5).mean()), 3), hyperextended=hyper,
                        thigh=round(L_thigh[s], 3), shin=round(L_shin[s], 3))
    res = [None if not ok[f] else out[f].astype(np.float32) for f in range(n)]
    return res, stats


def fix_arms(frames: list, lengths: dict | None = None) -> tuple[list, dict]:
    """Brazos con las longitudes del jugador: el codo por IK de dos huesos entre hombro y muñeca (la red solo decide
    el plano de flexión); si la muñeca queda más lejos de lo que llega el brazo, se acerca al hombro con la mano."""
    n = len(frames)
    ok = np.array([q is not None for q in frames])
    if ok.sum() < 5:
        return frames, {}
    P = np.full((n, 33, 3), np.nan)
    P[ok] = np.array([q for q in frames if q is not None])
    out = P.copy()
    st = {}
    for s, g in ARMS.items():
        Lu = _median_len(P, g["el"], g["sh"], ok)
        Lf = _median_len(P, g["w"], g["el"], ok)
        if lengths:
            Lu, Lf = lengths["upper"], lengths["fore"]
        moved = 0
        for f in np.flatnonzero(ok):
            sh, w = P[f, g["sh"]], P[f, g["w"]]
            d = w - sh
            dn = np.linalg.norm(d)
            if dn > 0.99 * (Lu + Lf):
                shift = d / dn * (0.99 * (Lu + Lf)) + sh - w
                for j in (g["w"],) + g["hand"]:
                    out[f, j] = P[f, j] + shift
                moved += 1
            out[f, g["el"]] = _ik_knee(sh, out[f, g["w"]], P[f, g["el"]], Lu, Lf)
        st[s] = dict(upper=round(Lu, 3), fore=round(Lf, 3), wrist_pulled=moved)
    return [None if not ok[f] else out[f].astype(np.float32) for f in range(n)], st
