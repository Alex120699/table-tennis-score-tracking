"""Peloteos sintéticos completos para entrenar la red «primero 3D».

Cada peloteo: lanzamiento del saque, saque (bote en el campo propio y en el contrario), golpes alternos hasta un
fallo (bola larga o ancha, a la red, o el que recibe no llega), con gravedad, arrastre, una aceleración de
efecto constante por vuelo (como en ``ball/rally.py``), botes con restitución y fricción al azar y, a veces, un
toque de red que deja pasar la bola. Se simula a ``SUB`` pasos por fotograma y se muestrea a la cadencia del
vídeo con una fase al azar, así que los eventos caen entre fotogramas como en la realidad; la etiqueta es el
fotograma más cercano (igual que las marcas manuales).

Sistema de la mesa (``config``): x ancho, y arriba, z largo; mesa en y = 0,76, red en z = 0.

Rangos ajustados a los ajustes 3D del partido de prueba y a las marcas manuales (puntos 0–6): golpe → bote
~17 fotogramas de mediana (5–32), bote → golpe ~12 (6–29), saque: bote propio a ~5 fotogramas y el contrario
~23 después; golpes a 0,6–1,6 m de altura y |z| 1,0–3,0 m sobre todo.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numba import njit

from ..config import NET_POST_X, NET_TOP_Y, TABLE_HALF_L, TABLE_HALF_W, TABLE_Y

R_BALL = 0.02
TOP = TABLE_Y + R_BALL
EV = {"hit": 1, "bounce": 2, "net": 3}


@dataclass
class SynthCfg:
    fps: float = 60.0
    sub: int = 10  # pasos de simulación por fotograma
    g: float = 9.81
    drag_k: float = 0.14
    max_shots: int = 18
    p_continue: float = 0.9  # probabilidad de que el siguiente golpe siga el peloteo
    p_net_touch: float = 0.04
    spin_sigma: float = 4.0  # m/s², efecto por vuelo (componentes)
    pre: tuple = (5, 60)  # fotogramas antes del lanzamiento del saque
    post: tuple = (10, 60)  # fotogramas tras el último evento
    tails: bool = False  # finales más reales: golpes que salen mal, bola que cae de la red botando o que bota en el suelo


@njit(cache=True)
def _flight(p0, v0, e, dt, g, k, max_steps, stop_table, stop_net):
    """Vuelo libre hasta el primer contacto. Devuelve (posiciones (n+1, 3), velocidad final, código):
    0 = fin de pasos, 1 = bote en la mesa (cruza el plano superior hacia abajo dentro de la mesa),
    2 = red (cruza z = 0 por debajo del borde superior de la red y entre los postes), 3 = suelo."""
    out = np.empty((max_steps + 1, 3))
    px, py, pz = p0[0], p0[1], p0[2]
    vx, vy, vz = v0[0], v0[1], v0[2]
    out[0, 0], out[0, 1], out[0, 2] = px, py, pz
    for i in range(max_steps):
        s = math.sqrt(vx * vx + vy * vy + vz * vz)
        ax, ay, az = e[0] - k * s * vx, e[1] - g - k * s * vy, e[2] - k * s * vz
        nx, ny, nz = px + vx * dt, py + vy * dt, pz + vz * dt
        vx, vy, vz = vx + ax * dt, vy + ay * dt, vz + az * dt
        code = 0
        if stop_table and ny < 0.78 <= py and vy < 0 and abs(nx) < 0.7625 and abs(nz) < 1.37:
            code = 1
        elif stop_net and nz * pz <= 0 and pz != 0 and ny < 0.9125 + 0.02 and abs(nx) < 0.915:
            code = 2
        elif ny < 0.02:
            code = 3
        px, py, pz = nx, ny, nz
        out[i + 1, 0], out[i + 1, 1], out[i + 1, 2] = px, py, pz
        if code:
            return out[:i + 2], np.array([vx, vy, vz]), code
    return out, np.array([vx, vy, vz]), 0


@njit(cache=True)
def _aim(p0, p1, n, dt, g, k, e):
    """Velocidad inicial para llegar de p0 a p1 en n pasos (Newton, vuelo libre sin contactos)."""
    t = n * dt
    v = (p1 - p0) / t
    v[1] += 0.5 * g * t
    J = np.empty((3, 3))
    for _ in range(25):
        o, _, _ = _flight(p0, v, e, dt, g, k, n, False, False)
        r = o[-1] - p1
        if max(abs(r[0]), abs(r[1]), abs(r[2])) < 1e-6:
            break
        for j in range(3):
            vv = v.copy()
            vv[j] += 1e-5
            o2, _, _ = _flight(p0, vv, e, dt, g, k, n, False, False)
            J[:, j] = (o2[-1] - o[-1]) / 1e-5
        v = v - np.linalg.solve(J, r)
    return v


class _Sim:
    def __init__(self, cfg: SynthCfg, rng: np.random.Generator):
        self.c, self.rng = cfg, rng
        self.dt = 1 / (cfg.fps * cfg.sub)
        self.path = []  # trozos (n, 3) a paso fino
        self.events = []  # (índice fino, tipo)
        self.n = 0  # pasos finos acumulados

    def add(self, seg, kind=None):
        """Añade un trozo que empieza en la última posición (se omite su primer punto salvo al principio)."""
        seg = seg if not self.path else seg[1:]
        self.path.append(seg)
        self.n += len(seg)
        if kind:
            self.events.append((self.n - 1, kind))

    def spin(self, scale=1.0):
        return self.rng.normal(0, self.c.spin_sigma * scale, 3)

    def fly(self, p, v, e, secs, table=True, net=True):
        seg, vend, code = _flight(p, v, e, self.dt, self.c.g, self.c.drag_k, int(secs / self.dt), table, net)
        return seg, vend, code

    def floor(self):
        """Uno o dos botes en el suelo (sin etiqueta: el punto ya ha acabado)."""
        for _ in range(int(self.rng.integers(0, 3))):
            a = self.path[-1]
            if len(a) < 3 or a[-1, 1] > 0.05:
                return
            v = (a[-1] - a[-2]) / self.dt * np.array([0.7, -0.75, 0.7])
            self.add(self.fly(a[-1] + np.array([0, 0.03, 0]), v, np.zeros(3), 0.8, table=False, net=False)[0])

    def bounce(self, v):
        r = self.rng
        return np.array([v[0] * r.uniform(0.6, 0.95), -v[1] * r.uniform(0.78, 0.95), v[2] * r.uniform(0.6, 0.95)])


def _land(rng, side, long=False, wide=False):
    """Punto de bote en el campo de ``side`` (signo de z); ``long``/``wide``: fuera de la mesa (fallo)."""
    z = side * (rng.uniform(1.40, 1.9) if long else rng.uniform(0.15, 1.30))
    x = rng.choice([-1, 1]) * rng.uniform(0.80, 1.2) if wide else rng.uniform(-0.70, 0.70)
    return np.array([x, TOP if not (long or wide) else 0.6, z])


def rally(cfg: SynthCfg, rng: np.random.Generator, max_tries: int = 20):
    """Un peloteo. Devuelve (posiciones a paso fino (N, 3), eventos [(índice fino, tipo)]) o None."""
    for _ in range(max_tries):
        out = _try_rally(cfg, rng)
        if out is not None:
            return out
    return None


def _try_rally(cfg, rng):
    S = _Sim(cfg, rng)
    side = rng.choice([-1.0, 1.0])  # campo del que saca
    # lanzamiento: la bola sube desde la mano y se golpea al bajar
    p = np.array([rng.uniform(-0.75, 0.75), rng.uniform(0.72, 0.95), side * rng.uniform(1.40, 1.85)])
    hold = int(rng.integers(*cfg.pre)) * cfg.sub
    S.add(np.repeat(p[None], hold + 1, 0))  # en la mano (quieta)
    v = np.array([rng.normal(0, 0.1), rng.uniform(1.6, 3.2), rng.normal(0, 0.1)])
    seg, v, _ = S.fly(p, v, np.zeros(3), 1.2, table=False, net=False)
    y_hit = rng.uniform(0.76, 1.0)
    top_i = int(np.argmax(seg[:, 1]))
    j = top_i + int(np.argmax(seg[top_i:, 1] < y_hit)) if (seg[top_i:, 1] < y_hit).any() else len(seg) - 1
    S.add(seg[:j + 1])
    p = seg[j].copy()
    # saque: bote propio y luego el contrario (por rechazo)
    for _ in range(30):
        e = S.spin(0.7)
        b1 = _land(rng, side)
        b1[2] = side * rng.uniform(0.25, 1.1)
        n1 = int(rng.uniform(4, 9) * cfg.sub)
        v0 = _aim(p, b1, n1, S.dt, cfg.g, cfg.drag_k, e)
        if not np.all(np.isfinite(v0)) or np.linalg.norm(v0) > 14:
            continue
        s1, vb, c1 = S.fly(p, v0, e, 0.6)
        if c1 != 1 or s1[-1, 2] * side < 0:
            continue
        e2 = S.spin(0.7)
        s2, vb2, c2 = S.fly(s1[-1], S.bounce(vb), e2, 1.0)
        if c2 == 1 and s2[-1, 2] * side < 0:
            break
    else:
        return None
    S.events.append((S.n - 1, "hit"))  # golpe del saque en el último punto del lanzamiento
    S.add(s1, "bounce")
    S.add(s2, "bounce")
    vcur, side = S.bounce(vb2), -side  # ahora golpea el que recibe
    pcur = s2[-1]
    for shot in range(cfg.max_shots):
        # vuelo tras el bote hasta que el que recibe golpea (o no llega)
        e = S.spin(0.5)
        reach = rng.random() < cfg.p_continue
        t_hit = rng.uniform(0.09, 0.45)
        seg, _, code = S.fly(pcur, vcur, e, t_hit if reach else 1.5, table=False, net=False)
        if reach and code == 0 and 0.6 < seg[-1, 1] < 1.8 and abs(seg[-1, 2]) > 0.6 and abs(seg[-1, 0]) < 1.8:
            S.add(seg, "hit")
            p = seg[-1].copy()
        else:  # no llega: la bola sigue hasta el suelo o fuera
            S.add(seg)
            if cfg.tails and code == 0:
                S.floor()
            break
        # golpe hacia el campo contrario (a veces fallo: larga, ancha o a la red)
        miss = rng.random() > cfg.p_continue
        kind = rng.choice(["long", "wide", "net"], p=[0.4, 0.4, 0.2]) if miss else None
        if miss and cfg.tails and rng.random() < 0.35:  # le da mal: la bola sale en cualquier dirección
            d = rng.normal(0, 1, 3)
            d[1] = abs(d[1]) * rng.choice([1.0, 1.0, -0.5])
            seg, _, _ = S.fly(p, d / np.linalg.norm(d) * rng.uniform(1.5, 14), S.spin(), 1.5)
            S.add(seg)
            break
        for _ in range(30):
            e = S.spin()
            tgt = _land(rng, -side, long=kind == "long", wide=kind == "wide")
            n = int(rng.uniform(8, 32) * cfg.sub) if kind != "net" else int(rng.uniform(5, 15) * cfg.sub)
            if kind == "net":
                tgt = np.array([rng.uniform(-0.6, 0.6), rng.uniform(0.80, 0.90), 0.0])
            v0 = _aim(p, tgt, n, S.dt, cfg.g, cfg.drag_k, e)
            if not np.all(np.isfinite(v0)) or np.linalg.norm(v0) > 25:
                continue
            seg, vend, code = S.fly(p, v0, e, 1.5)
            if kind is None and code == 2 and rng.random() < cfg.p_net_touch * 3:
                # toque de red que pasa: la bola sigue por encima con menos velocidad
                S.add(seg, "net")
                vend = vend * rng.uniform(0.5, 0.8)
                vend[1] = abs(vend[1]) * rng.uniform(0.2, 1.0)
                seg, vend, code = S.fly(seg[-1] + np.array([0, 0.02, 0]), vend, S.spin(0.3), 1.0)
                if code == 1 and seg[-1, 2] * side < 0:
                    kind = "net_pass"
                    break
                return None
            ok = (code == 1 and seg[-1, 2] * side < 0) if kind is None else (code in (0, 3) if kind != "net" else code == 2)
            if ok:
                break
        else:
            return None
        if kind in (None, "net_pass"):
            S.add(seg, "bounce")
            pcur, vcur, side = seg[-1], S.bounce(vend), -side
            continue
        if kind == "net":
            S.add(seg, "net")
            seg, _, _ = S.fly(seg[-1], np.array([0, -0.5, -np.sign(seg[-1, 2] - seg[-2, 2]) * 0.5]), np.zeros(3), 0.6,
                              table=True, net=False)
            if cfg.tails:  # rueda y bota en el campo de quien falló hasta salirse
                v = np.array([rng.normal(0, 0.4), -rng.uniform(1, 2.2), side * rng.uniform(0.1, 1.2)])
                for _ in range(int(rng.integers(1, 7))):
                    if len(seg) < 3 or seg[-1, 1] > 0.79 or abs(seg[-1, 0]) > 0.76 or abs(seg[-1, 2]) > 1.36:
                        break
                    S.add(seg, "bounce")
                    v = S.bounce(v)
                    seg, v, _ = S.fly(seg[-1], v, np.zeros(3), 1.0, table=True, net=False)
        S.add(seg)
        if cfg.tails:
            S.floor()
        break
    tail = int(rng.integers(*cfg.post)) * cfg.sub
    last = S.path[-1][-1]
    S.add(np.repeat(last[None], 2, 0))
    path = np.concatenate(S.path)
    return path, S.events, tail


def to_video(path, events, tail, cfg: SynthCfg, rng):
    """Muestrea a la cadencia del vídeo con fase al azar. Devuelve (pos (T, 3), eventos por fotograma (T,) int8:
    0 nada, 1 golpe, 2 bote, 3 red)."""
    phase = int(rng.integers(cfg.sub))
    idx = np.arange(phase, len(path), cfg.sub)
    pos = path[idx]
    ev = np.zeros(len(idx), np.int8)
    for i, k in events:
        f = int(round((i - phase) / cfg.sub))
        if 0 <= f < len(ev):
            ev[f] = EV[k]
    # la bola sale del campo tras el final: se deja de ver (se marca con NaN los fotogramas de cola)
    if tail:
        pos = np.concatenate([pos, np.full((tail // cfg.sub, 3), np.nan)])
        ev = np.concatenate([ev, np.zeros(tail // cfg.sub, np.int8)])
    return pos.astype(np.float32), ev


def project(cam, pos, zone, scale: int = 2):
    """3D → píxeles de trabajo (1080p) y visibilidad (dentro de la zona del detector y delante de la cámara)."""
    ok = np.isfinite(pos).all(1)
    uv = np.full((len(pos), 2), np.nan, np.float32)
    if ok.any():
        uv[ok] = cam.project(pos[ok]) / scale
    x, y, w, h = zone
    vis = ok & (uv[:, 0] >= x) & (uv[:, 0] < x + w) & (uv[:, 1] >= y) & (uv[:, 1] < y + h)
    return uv, vis


def make_dataset(cam, zone, n: int, seed: int = 0, cfg: SynthCfg = SynthCfg(), log=print):
    """Genera ``n`` peloteos. Devuelve arrays concatenados + desplazamientos."""
    rng = np.random.default_rng(seed)
    P, U, V, E, off = [], [], [], [], [0]
    while len(off) - 1 < n:
        r = rally(cfg, rng)
        if r is None:
            continue
        pos, ev = to_video(*r, cfg, rng)
        if (ev > 0).sum() < 2:
            continue
        uv, vis = project(cam, pos, zone)
        P.append(pos); U.append(uv); V.append(vis); E.append(ev); off.append(off[-1] + len(pos))
        if log and (len(off) - 1) % 5000 == 0:
            log(f"  {len(off) - 1}/{n} peloteos")
    return dict(pos=np.concatenate(P), uv=np.concatenate(U), vis=np.concatenate(V), ev=np.concatenate(E),
                off=np.array(off))
