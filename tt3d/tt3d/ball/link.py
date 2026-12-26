"""Seguimiento de la bola a partir de las detecciones de la red: tramos cortos → cadenas por punto.

1. **Tramos**: ``track.build_tracks`` sobre las detecciones (score ≥ ``thr``) con velocidad mínima, así que lo que
   está quieto (logotipos, marcas de la pared) no forma tramos. Los tramos se cortan en botes y golpes.
2. **Cadenas**: grafo dirigido de tramos (B empieza después de que acabe A, con un hueco ≤ ``max_gap`` fotogramas
   y un salto de posición compatible con la velocidad de la bola). Se extrae la cadena de mayor peso (suma de
   scores menos una penalización por fotograma perdido), se quitan sus tramos y se repite mientras el peso
   supere ``min_weight``. La primera cadena de cada intervalo suele ser el peloteo; las demás, bolas devueltas al
   que saca o peloteos sueltos.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..config import BallTrackCfg
from .track import build_tracks


@dataclass
class LinkCfg:
    thr: float = 0.15
    track: BallTrackCfg = field(default_factory=lambda: BallTrackCfg(
        v_min=2, v_max=130, seed_max_acc=6, radius0=8, radius_k=0.3, min_len=4))
    max_gap: int = 20  # fotogramas sin bola entre dos tramos de la misma cadena
    link_speed: float = 60.0  # px/fotograma: salto máximo entre el final de un tramo y el inicio del siguiente
    link_slack: float = 25.0
    gap_cost: float = 0.25  # por fotograma perdido
    min_weight: float = 6.0
    min_speed: float = 3.0  # px/fotograma (mediana del tramo): por debajo son logotipos que se mueven con el cuerpo
    refine: bool = True  # repaso de cada cadena con predicción local (ver ``refine``)
    refine_thr: float = 0.08
    refine_win: int = 5
    refine_radius: float = 22.0  # px (resolución de trabajo)
    refine_iters: int = 3
    extend: int = 15  # fotogramas que se prolonga la cadena por cada extremo (golpe de saque, final del punto)
    extend_thr: float = 0.25
    extend_radius: float = 45.0  # px: amplio, la predicción cruza a veces el primer bote del saque
    extend_miss: int = 2  # fotogramas seguidos sin bola que paran la prolongación
    static_radius: float = 4.0  # px: detecciones que no se mueven de aquí…
    static_window: int = 60  # … durante ± estos fotogramas…
    static_count: int = 20  # … en al menos estos fotogramas, no son la bola (un papel, un logotipo, un reflejo)


@dataclass
class Chain:
    frames: dict  # {f: [x, y, score]}
    weight: float

    @property
    def start(self):
        return min(self.frames)

    @property
    def end(self):
        return max(self.frames)


def drop_static(det: dict, f0: int, f1: int, cfg: LinkCfg = LinkCfg()) -> dict:
    """``det`` de [f0, f1] sin las detecciones fijas: las que tienen otra a menos de ``static_radius`` en al menos
    ``static_count`` fotogramas de los ± ``static_window`` de alrededor. Un objeto blanco y quieto junto a la mesa
    (el acta del árbitro) puede dar una detección en casi la mitad de los fotogramas, justo donde bota el saque; la
    bola solo está tan quieta en la mano antes de sacar, y ahí no hace falta."""
    r, w = cfg.static_radius, cfg.static_window
    cell = {}  # (cx, cy) → fotogramas con una detección en la celda
    for f in range(f0 - w, f1 + w + 1):
        for p in det.get(f, []):
            if p[2] >= cfg.refine_thr:
                cell.setdefault((int(p[0] // r), int(p[1] // r)), []).append((f, p[0], p[1]))
    out = {}
    for f in range(f0, f1 + 1):
        keep = []
        for p in det.get(f, []):
            cx, cy = int(p[0] // r), int(p[1] // r)
            fr = {g for dx in (-1, 0, 1) for dy in (-1, 0, 1) for g, x, y in cell.get((cx + dx, cy + dy), ())
                  if abs(g - f) <= w and (x - p[0]) ** 2 + (y - p[1]) ** 2 <= r * r}
            if len(fr) < cfg.static_count:
                keep.append(p)
        if keep:
            out[f] = keep
    return out


def _tracklets(det: dict, f0: int, f1: int, cfg: LinkCfg):
    C, S = {}, {}
    for f in range(f0, f1 + 1):
        ps = [p for p in det.get(f, []) if p[2] >= cfg.thr]
        C[f] = [p[:2] for p in ps]
        for p in ps:
            S[(f, round(p[0], 1), round(p[1], 1))] = p[2]
    out = []
    for t in build_tracks(C, {}, 1920, 1080, cfg.track, log=lambda *a: None):
        # los fotogramas interpolados por build_tracks (uno perdido) no tienen score: cuentan 0
        fr = {f: [p[0], p[1], S.get((f, round(p[0], 1), round(p[1], 1)), 0.0)] for f, p in t.items()}
        P = np.array([fr[f][:2] for f in sorted(fr)])
        if np.median(np.linalg.norm(np.diff(P, axis=0), axis=1)) >= cfg.min_speed:
            out.append(fr)
    return out


def link(det: dict, f0: int, f1: int, cfg: LinkCfg = LinkCfg()) -> list[Chain]:
    """Cadenas en ``[f0, f1]`` ordenadas por peso (la primera es la principal). ``det``: {f: [[x, y, s], ...]}."""
    det = drop_static(det, f0 - cfg.extend, f1 + cfg.extend, cfg)
    tr = sorted(_tracklets(det, f0, f1, cfg), key=lambda t: min(t))
    chains = []
    alive = list(range(len(tr)))
    while alive:
        n = len(alive)
        T = [tr[i] for i in alive]
        st = [min(t) for t in T]
        en = [max(t) for t in T]
        w = [sum(v[2] for v in t.values()) for t in T]
        best = list(w)
        prev = [-1] * n
        for j in range(n):
            for i in range(j):
                gap = st[j] - en[i]
                if gap <= 0 or gap > cfg.max_gap:
                    continue
                a, b = np.array(T[i][en[i]][:2]), np.array(T[j][st[j]][:2])
                if np.linalg.norm(b - a) > cfg.link_speed * gap + cfg.link_slack:
                    continue
                v = best[i] + w[j] - cfg.gap_cost * (gap - 1)
                if v > best[j]:
                    best[j], prev[j] = v, i
        j = int(np.argmax(best))
        if best[j] < cfg.min_weight:
            break
        path = []
        while j >= 0:
            path.append(j)
            j = prev[j]
        frames = {}
        for k in reversed(path):
            frames.update(T[k])
        frames = dict(sorted(frames.items()))
        if cfg.refine:
            frames = refine(det, frames, cfg)
        chains.append(Chain(frames, round(float(max(best)), 2)))
        used = {alive[k] for k in path}
        alive = [i for i in alive if i not in used]
    return chains


def whole(chains: list[Chain], max_gap: int = 45) -> Chain:
    """La cadena principal con los trozos que encajan justo antes o después (la bola se perdió un momento)."""
    fr = dict(chains[0].frames)
    weight = chains[0].weight
    for c in chains[1:]:
        if 0 < min(fr) - c.end <= max_gap or 0 < c.start - max(fr) <= max_gap:
            fr = {**c.frames, **fr}
            weight += c.weight
    return Chain(fr, weight)


def _predict(cur: dict, f: int, side: int, win: int):
    """Posición en ``f`` extrapolada con una parábola (en u y v) de la cadena a un lado (side=-1 antes, +1 después)."""
    fs = [g for g in range(f + side, f + side * (win + 1), side) if g in cur]
    if len(fs) < 3:
        return None
    t = np.array(fs, float) - f
    P = np.array([cur[g][:2] for g in fs])
    deg = 2 if len(fs) >= 4 else 1
    return np.array([np.polyval(np.polyfit(t, P[:, k], deg), 0.0) for k in (0, 1)])


def refine(det: dict, frames: dict, cfg: LinkCfg = LinkCfg()) -> dict:
    """Repasa una cadena fotograma a fotograma: predice la posición con la propia cadena a cada lado (parábolas
    cortas, así que los botes y golpes no la rompen) y elige la detección más cercana con más score dentro de
    ``refine_radius``. Corrige el zigzag entre dos detecciones de la misma bola (el estelado de una bola rápida da
    a veces dos picos) y rellena los huecos de los tramos en botes y golpes."""
    cur = dict(frames)
    f0, f1 = min(cur), max(cur)
    for _ in range(cfg.refine_iters):
        new = {}
        for f in range(f0, f1 + 1):
            preds = [q for q in (_predict(cur, f, -1, cfg.refine_win), _predict(cur, f, 1, cfg.refine_win))
                     if q is not None]
            if not preds:
                if f in cur:
                    new[f] = cur[f]
                continue
            best, bc = None, np.inf
            for d in det.get(f, []):
                if d[2] < cfg.refine_thr:
                    continue
                dist = min(np.hypot(d[0] - q[0], d[1] - q[1]) for q in preds)
                if dist > cfg.refine_radius:
                    continue
                c = dist / cfg.refine_radius - d[2]
                if c < bc:
                    best, bc = [float(d[0]), float(d[1]), float(d[2])], c
            if best is not None:
                new[f] = best
            elif f in frames:  # sin candidato cerca de la predicción (evento brusco): se queda el original
                new[f] = frames[f]
        if new == cur:
            break
        cur = new
    for side in (-1, 1):  # prolongar: el saque suele quedar fuera (la bola sale lenta de la mano y de la pala)
        f, miss = (min(cur) if side < 0 else max(cur)), 0
        for _ in range(cfg.extend):
            f += side
            q = _predict(cur, f, -side, cfg.refine_win)
            if q is None:
                break
            g = [h for h in (f - side, f - 2 * side) if h in cur]  # radio según la velocidad (bola rápida)
            sp = np.hypot(*np.subtract(cur[g[0]][:2], cur[g[1]][:2])) if len(g) == 2 else 0.0
            rad = max(cfg.extend_radius, 1.2 * sp)
            c = [d for d in det.get(f, []) if d[2] >= cfg.extend_thr and np.hypot(d[0] - q[0], d[1] - q[1]) <= rad]
            if not c:
                miss += 1
                if miss >= cfg.extend_miss:
                    break
                continue
            d = min(c, key=lambda d: np.hypot(d[0] - q[0], d[1] - q[1]) / rad - d[2])
            cur[f], miss = [float(d[0]), float(d[1]), float(d[2])], 0
    return dict(sorted(cur.items()))


def link_points(det: dict, points: list[dict], cfg: LinkCfg = LinkCfg(), pad: int = 30) -> dict:
    """Por cada punto de ``points.json`` (± ``pad`` fotogramas) devuelve sus cadenas."""
    return {p["id"]: link(det, max(0, p["f_start"] - pad), p["f_end"] + pad, cfg) for p in points}


def as_detections(chains) -> dict:
    """Cadenas → mismo formato que las detecciones (una por fotograma), para evaluar con ``labeler.score``."""
    out = {}
    for ch in chains:
        for f, v in ch.frames.items():
            if f not in out or v[2] > out[f][0][2]:
                out[f] = [[v[0], v[1], max(v[2], 1e-3)]]
    return out
