"""Eventos del peloteo a partir de la trayectoria 2D de la bola (paso 4).

En vuelo libre la bola describe en la imagen una curva suave (casi una parábola). Un golpe, un bote o un toque
de red la rompen: la velocidad cambia de golpe. Por cada fotograma se ajusta una parábola a las observaciones
de antes (``win`` fotogramas) y otra a las de después, y se mide la diferencia de velocidad entre las dos en ese
instante. Los máximos locales que superan un umbral son eventos; el instante se afina buscando dónde se cortan
las dos parábolas.

Tipo de evento, con la cámara calibrada:
- **bote**: en la imagen la bola bajaba y pasa a subir, y el punto de la mesa bajo ese píxel cae dentro del
  tablero;
- **red**: el plano de la red (Z = 0) bajo ese píxel cae en la red (|x| ≤ poste, altura entre la mesa y la
  cinta + margen) y la bola pierde casi toda su velocidad horizontal o la invierte;
- **golpe**: el resto.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..config import NET_POST_X, NET_TOP_Y, TABLE_HALF_L, TABLE_HALF_W, TABLE_Y
from ..geometry import Camera


@dataclass
class KinEvent:
    f: int
    t: float  # instante afinado (fotogramas, con decimales)
    kind: str  # "hit" | "bounce" | "net"
    strength: float  # cambio de velocidad (px/fotograma, en píxeles del vídeo original)
    uv: tuple


@dataclass
class KinCfg:
    win: int = 5  # observaciones a cada lado
    max_span: int = 9  # las observaciones de cada lado deben caber en esta ventana de fotogramas
    min_dv: float = 10.0  # px/fotograma (vídeo 4K); se escala con la altura de la imagen
    min_sep: int = 4  # fotogramas entre dos eventos
    gap_min: int = 3  # huecos de al menos estos fotogramas se examinan por si esconden un evento
    gap_max: int = 20
    gap_meet_px: float = 40.0  # (4K) las dos parábolas deben cortarse a menos de esto dentro del hueco
    table_margin: float = 0.12  # m
    net_margin: float = 0.06  # m sobre la cinta


def _fit(fs, P, deg):
    deg = min(deg, len(fs) - 1)
    return [np.polyfit(fs, P[:, k], deg) for k in range(2)]


def _val(c, t):
    return np.array([np.polyval(c[0], t), np.polyval(c[1], t)])


def _vel(c, t):
    return np.array([np.polyval(np.polyder(c[0]), t), np.polyval(np.polyder(c[1]), t)])


def change_profile(obs: dict, cfg: KinCfg = KinCfg()):
    """Para cada fotograma observado: (f, Δv, v_antes, v_después, ajustes)."""
    fs = np.array(sorted(obs))
    P = np.array([obs[f] for f in fs], float)
    out = []
    for i, f in enumerate(fs):
        b = [j for j in range(max(0, i - cfg.win), i + 1) if f - fs[j] <= cfg.max_span]
        a = [j for j in range(i, min(len(fs), i + cfg.win + 1)) if fs[j] - f <= cfg.max_span]
        if len(b) < 3 or len(a) < 3:
            continue
        cb, ca = _fit(fs[b], P[b], 2), _fit(fs[a], P[a], 2)
        vb, va = _vel(cb, f), _vel(ca, f)
        out.append((int(f), float(np.linalg.norm(va - vb)), vb, va, cb, ca))
    return out


def gap_events(obs: dict, cfg: KinCfg = KinCfg(), scale: float = 1.0):
    """Eventos escondidos en huecos de la trayectoria (p. ej. el golpe del saque cuando la bola desaparece
    junto a la pala): se prolongan la parábola de antes y la de después del hueco y se busca su corte."""
    fs = np.array(sorted(obs))
    P = np.array([obs[f] for f in fs], float)
    out = []
    for i in range(len(fs) - 1):
        g = fs[i + 1] - fs[i]
        if g < cfg.gap_min or g > cfg.gap_max:
            continue
        b, a = list(range(max(0, i - cfg.win + 1), i + 1)), list(range(i + 1, min(len(fs), i + 1 + cfg.win)))
        if len(b) < 3 or len(a) < 3:
            continue
        cb, ca = _fit(fs[b], P[b], 2), _fit(fs[a], P[a], 2)
        ts = np.linspace(fs[i], fs[i + 1], 4 * g + 1)
        d = [np.linalg.norm(_val(cb, t) - _val(ca, t)) for t in ts]
        k = int(np.argmin(d))
        if d[k] > cfg.gap_meet_px * scale:
            continue
        t = float(ts[k])
        vb, va = _vel(cb, t), _vel(ca, t)
        out.append((int(round(t)), float(np.linalg.norm(va - vb)), vb, va, cb, ca, t))
    return out


def classify(cam: Camera, uv, vb, va, cfg: KinCfg, top: float) -> str:
    d = cam.ray(*uv)
    c = cam.center
    if vb[1] > 0 > va[1]:  # bajaba y sube (el eje v de la imagen apunta hacia abajo)
        p = c + (top - c[1]) / d[1] * d
        if abs(p[0]) <= TABLE_HALF_W + cfg.table_margin and abs(p[2]) <= TABLE_HALF_L + cfg.table_margin:
            return "bounce"
    if abs(d[2]) > 1e-9:
        q = c + (0.0 - c[2]) / d[2] * d
        on_net = abs(q[0]) <= NET_POST_X + 0.05 and TABLE_Y - 0.02 <= q[1] <= NET_TOP_Y + cfg.net_margin
        if on_net and np.linalg.norm(va) < 0.6 * np.linalg.norm(vb):
            return "net"
    return "hit"


def detect(obs: dict, cam: Camera, image_height: int, top: float = TABLE_Y + 0.02,
           cfg: KinCfg = KinCfg()) -> list[KinEvent]:
    """``obs``: {f: (u, v)} en píxeles del vídeo original."""
    obs = {int(f): np.asarray(v, float) for f, v in obs.items()}
    prof = change_profile(obs, cfg)
    thr = cfg.min_dv * image_height / 2160
    cand = [p for k, p in enumerate(prof) if p[1] >= thr
            and all(p[1] >= q[1] for q in prof[max(0, k - cfg.min_sep):k + cfg.min_sep + 1])]
    events = []
    for f, dv, vb, va, cb, ca in cand:
        ts = np.linspace(f - 1.5, f + 1.5, 61)  # cruce de las dos parábolas
        t = float(ts[np.argmin([np.linalg.norm(_val(cb, s) - _val(ca, s)) for s in ts])])
        uv = tuple(((_val(cb, t) + _val(ca, t)) / 2).round(1))
        events.append(KinEvent(f, round(t, 2), classify(cam, uv, vb, va, cfg, top), round(dv, 1), uv))
    for f, dv, vb, va, cb, ca, t in gap_events(obs, cfg, image_height / 2160):
        if dv >= thr and all(abs(f - e.f) >= cfg.min_sep for e in events):
            uv = tuple(((_val(cb, t) + _val(ca, t)) / 2).round(1))
            events.append(KinEvent(f, round(t, 2), classify(cam, uv, vb, va, cfg, top), round(dv, 1), uv))
    return sorted(events, key=lambda e: e.t)
