"""Colocar los jugadores en el sistema de la mesa (SPEC §5.3).

- Rotación: ``p_mesa = Rᵀ · p_cam``.
- Traslación: el punto de pie más bajo en la imagen toca el suelo (rayo ∩ y = 0), suavizado ±6 fotogramas.
- Después se baja/sube el esqueleto para que el pie más bajo quede en y = 0.
"""
from __future__ import annotations

import warnings

import numpy as np

from ..config import PlacementCfg
from ..geometry import Camera

FEET = [27, 28, 29, 30, 31, 32]


def _smooth(a: np.ndarray, k: int) -> np.ndarray:
    b = a.copy()
    n = len(a)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for i in range(n):
            if np.isfinite(a[i]).all():
                b[i] = np.nanmean(a[max(0, i - k):min(n, i + k + 1)], 0)
    return b


def place_players(poses: dict, cam: Camera, width: int, height: int, cfg: PlacementCfg,
                  log=print) -> dict[str, list]:
    """Devuelve {jugador: [None | array (33, 3) en metros, sistema mesa]} por fotograma."""
    N = poses["n"]
    out_all = {}
    for name, frames in poses["players"].items():
        out = [None] * N
        hip = np.array([np.mean(np.array(f["img"])[[23, 24]], 0) if f else [np.nan, np.nan] for f in frames])
        cut = N
        for i in range(1, N):
            if np.isfinite(hip[i]).all() and np.isfinite(hip[i - 1]).all() and abs(hip[i, 0] - hip[i - 1, 0]) > cfg.hip_jump:
                cut = i
                break
        world = np.full((N, 33, 3), np.nan)
        foot = np.full((N, 3), np.nan)
        for i, f in enumerate(frames[:cut]):
            if not f:
                continue
            pc = np.array(f["world"])[:, :3]
            pw = (cam.R.T @ pc.T).T
            world[i] = pw
            im = np.array(f["img"]) * [width, height]
            lo = FEET[int(np.argmax(im[FEET, 1]))]
            foot[i] = cam.on_plane(*im[lo], y=0.0) - pw[lo] * [1, 0, 1]
        foot = _smooth(foot, cfg.foot_smooth)
        world = _smooth(world, cfg.joint_smooth)
        for i in range(N):
            if np.isfinite(world[i]).all() and np.isfinite(foot[i]).all():
                p = world[i] + [foot[i][0], 0, foot[i][2]]
                p[:, 1] -= p[FEET, 1].min()
                out[i] = p
        out_all[name] = out
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            log(f"  {name}: posición media en el suelo {np.nanmean(foot, 0).round(2)}, corte en {cut}")
    return out_all


def bat(players: dict, name: str, k: int, offset: float) -> np.ndarray | None:
    """Pala estimada = muñeca derecha + ``offset`` en la dirección codo→mano (no medida)."""
    p = players[name][k]
    if p is None:
        return None
    hand = (p[18] + p[20]) / 2
    d = hand - p[14]
    d /= np.linalg.norm(d)
    return p[16] + d * offset
