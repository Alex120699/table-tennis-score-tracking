"""Candidatos de evento por imagen + audio (paso 4).

Los golpes y los botes suenan secos: los transitorios de audio (``segment/audio.onsets``) dan instantes que la
cinemática se salta (bola tapada, eventos suaves) y llegan con un retraso casi constante (``audio_lag``, ~1,9
fotogramas en el vídeo de prueba). Cada transitorio que no está ya junto a un evento de la cinemática se añade
como candidato, con el tipo que diga la cinemática en ese fotograma (``kinematics.classify``). Si coincide con un
evento de la cinemática, opcionalmente se lleva el evento al instante del audio (``snap``), que es más preciso.
La elección final (quitar lo que sobra, mover) la hace ``rally.select_events``: los candidatos que solo vienen
del audio se pueden quitar aunque sean botes.

(Un primer intento, tipo por la posición 3D con todos los candidatos como puntos libres, salía degenerado.)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..ball.rally import Event
from ..config import TABLE_Y
from ..geometry import Camera
from .kinematics import KinCfg, change_profile, classify, detect


@dataclass
class FuseCfg:
    audio_lag: float = 1.9  # fotogramas que el sonido llega tarde
    audio_k: float = 6.0  # fuerza mínima del transitorio
    near: int = 3  # fotogramas: un transitorio a esta distancia de un evento de la cinemática es el mismo
    pre: int = 6  # transitorios hasta esto antes de la primera observación (golpe de saque)
    snap: bool = False


def audio_frames(onsets, fps: float, f0: int, f1: int, cfg: FuseCfg = FuseCfg()) -> list[int]:
    t, s = np.asarray(onsets.times), np.asarray(onsets.strength)
    fa = t * fps - cfg.audio_lag
    sel = (s >= cfg.audio_k) & (fa >= f0 - cfg.pre) & (fa <= f1)
    return sorted({int(round(x)) for x in fa[sel]})


def candidates(obs: dict, cam: Camera, H: int, onsets, fps: float, cfg: FuseCfg = FuseCfg(),
               kin: KinCfg = KinCfg(), top: float = TABLE_Y + 0.02):
    """Devuelve (eventos candidatos, fotogramas que solo vienen del audio)."""
    fs = sorted(obs)
    K = detect(obs, cam, H, cfg=kin)
    ev = {e.f: e.kind for e in K}
    audio_only = set()
    if onsets is not None:
        prof = {p[0]: p for p in change_profile(obs, kin)}
        for fa in audio_frames(onsets, fps, fs[0], fs[-1], cfg):
            near = [k for k in ev if abs(k - fa) <= cfg.near]
            if near:
                if cfg.snap:
                    k = min(near, key=lambda k: abs(k - fa))
                    if fa not in ev:
                        ev[fa] = ev.pop(k)
                continue
            p = prof.get(fa)
            if p is None:  # sin observaciones a los dos lados (antes de verse la bola: saque)
                kind = "hit"
            else:
                uv = tuple(np.asarray(obs[fa], float)) if fa in obs else None
                kind = classify(cam, uv, p[2], p[3], kin, top) if uv is not None else "hit"
            ev[fa] = kind
            audio_only.add(fa)
    out = [Event(f, k) for f, k in sorted(ev.items())]
    merged = []  # dos candidatos a menos de 2 fotogramas: uno (el de la cinemática)
    for e in out:
        if merged and e.f - merged[-1].f < 2:
            if merged[-1].f in audio_only:
                merged[-1] = e
            continue
        merged.append(e)
    return merged, {f for f in audio_only if any(e.f == f for e in merged)}
