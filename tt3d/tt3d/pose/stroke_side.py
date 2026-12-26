"""Derecha o revés de cada golpe a partir del esqueleto 2D+profundidad que ya guarda ``players.npz``.

La regla geométrica de ``paddle.strokes`` (lado del cuerpo en que está la bola) falla casi siempre porque la profundidad de los
hombros que da la red de pose no es fiable vista de lado. Aquí una red pequeña mira el movimiento de brazos y tronco
alrededor del golpe. Se entrena con ``strokes_pose.py`` (raíz del proyecto), que usa estas mismas funciones.

El cuerpo se centra en los hombros, se mide en «troncos» y se gira según dónde está la mesa para la cámara (``facing``), para
que todos golpeen hacia el mismo sitio, se grabe de lado o desde detrás; a los zurdos se les refleja, y así la red solo ve diestros.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[3] / "data" / "strokes"
MODEL = DATA / "strokes_pose_v1.pt"
KINDS = ("derecha", "revés", None)         # None: no es un golpe o no se ve
BACK, AHEAD, WIN = 24, 14, 31              # fotogramas antes y después del golpe; ventana que mira la red
L = [5, 7, 9, 11, 91, 96, 100, 108]        # hombro, codo, muñeca, cadera; mano: raíz, índice, corazón, meñique
R = [6, 8, 10, 12, 112, 117, 121, 129]
JOINTS = R + L + [0]


def facing(cam, side_z: float) -> tuple[float, float]:
    """Hacia dónde mira quien juega en el extremo ``side_z`` (signo de z), en ejes de cámara: (derecha, fondo)."""
    d = np.asarray(cam.R, float) @ np.array([0.0, 0.0, -side_z])
    n = np.hypot(d[0], d[2])
    return float(d[0] / n), float(d[2] / n)


def clip_of(D: dict, idx: np.ndarray, f: int) -> np.ndarray:
    """T,J,4 (px, m, confianza) alrededor del fotograma ``f`` del jugador elegido; NaN donde no se le ve."""
    x = np.full((BACK + AHEAD + 1, len(JOINTS), 4), np.nan, np.float32)
    for i, g in enumerate(range(f - BACK, f + AHEAD + 1)):
        if 0 <= g < len(idx) and idx[g] >= 0:
            j = idx[g]
            x[i] = np.concatenate([D["k2"][j], D["kz"][j][:, None], D["sc"][j][:, None]], 1)[JOINTS]
    return x


def features(x: np.ndarray, face: np.ndarray, left: np.ndarray) -> np.ndarray:
    """N,T,J,4 (px, m, confianza) → N,T,J,3 en metros con origen entre los hombros; ``face``: N,2 de ``facing``; ``left``: zurdo."""
    x = x.copy()
    x[left] = x[left][:, :, list(range(8, 16)) + list(range(8)) + [16]]
    n, t = x.shape[:2]
    for i in range(n):                                   # huecos: se repite el fotograma visto más cercano
        ok = np.flatnonzero(np.isfinite(x[i, :, 0, 0]))
        if len(ok):
            x[i] = x[i, ok[np.abs(np.arange(t)[:, None] - ok).argmin(1)]]
    x = np.nan_to_num(x)
    s, e = x[:, :, 0], x[:, :, 8]                        # hombros derecho e izquierdo
    trunk = np.hypot(*np.moveaxis((s + e - x[:, :, 3] - x[:, :, 11])[..., :2] / 2, -1, 0))
    scale = 0.5 / np.maximum(np.median(trunk, 1), 20)    # el tronco mide ~0,5 m
    p = x[..., :3] - ((s + e) / 2)[:, :, None, :3]
    p[..., :2] *= scale[:, None, None, None]
    fx, fz = (np.asarray(face, np.float32)[:, k, None, None] for k in (0, 1))
    p = np.stack([p[..., 0] * fx + p[..., 2] * fz, p[..., 1], -p[..., 0] * fz + p[..., 2] * fx], -1)   # mira hacia +x
    p[left] *= np.array([1, 1, -1], np.float32)
    return p.astype(np.float32)


def body_frame(p):
    """Añade cada punto visto desde el cuerpo (hacia su derecha, hacia delante) y las velocidades."""
    import torch
    lat = p[:, :, 0] - p[:, :, 8]
    lat = lat[..., [0, 2]] / lat[..., [0, 2]].norm(dim=-1, keepdim=True).clamp_min(0.05)
    xz = p[..., [0, 2]]
    right = (xz * lat[:, :, None]).sum(-1)
    front = xz[..., 0] * -lat[:, :, None, 1] + xz[..., 1] * lat[:, :, None, 0]
    z = torch.cat([p, right[..., None], front[..., None]], -1)
    v = torch.zeros_like(z)
    v[:, 1:-1] = (z[:, 2:] - z[:, :-2]) * 3
    return torch.cat([z, v], -1).flatten(2).transpose(1, 2)


def make(channels: int):
    from torch import nn
    return nn.Sequential(nn.Conv1d(channels, 96, 1), nn.BatchNorm1d(96), nn.GELU(), nn.Dropout(0.3),
                         nn.Conv1d(96, 96, 5, 2, 2), nn.BatchNorm1d(96), nn.GELU(), nn.Dropout(0.3),
                         nn.Conv1d(96, 96, 5, 2, 2), nn.BatchNorm1d(96), nn.GELU(), nn.AdaptiveAvgPool1d(3), nn.Flatten(), nn.Dropout(0.4), nn.Linear(288, 3))


def predict(net, P):
    import torch
    with torch.no_grad():
        return sum(net(body_frame(P[:, s:s + WIN])).softmax(1) for s in (2, 4, 6)) / 3


@lru_cache(1)
def _nets(stamp: float):
    import torch
    nets = []
    for state in torch.load(MODEL, map_location="cpu", weights_only=True):
        net = make(len(JOINTS) * 10)
        net.load_state_dict(state)
        nets.append(net.eval())
    return nets


def _reviewed(match: str) -> dict:
    """Golpes de este partido que ha revisado el usuario: su etiqueta manda sobre la red."""
    path = DATA / "labels.json"
    if not match.isdigit() or not path.is_file():
        return {}
    kind = {"derecha": 0, "reves": 1, "descartado": 2, "aire": 2, "acabado": 2}
    return {tuple(map(int, k.split("_")[1:])): kind[v] for k, v in json.loads(path.read_text(encoding="utf-8")).items()
            if k.startswith(match + "_")}


def classify(run_dir, tracks: dict, scenes: dict, hands: dict, cam) -> dict:
    """{pid: {quién: {fotograma: (tipo, lado más probable)}}} de todos los golpes. ``tracks``: {pid: (D, {lado: idx})}."""
    if not MODEL.is_file():
        return {}
    import torch
    keys, X, face, left = [], [], [], []
    for pid, S in scenes.items():
        D, idx = tracks[pid]
        for e in S.get("event_list") or []:
            if not e.get("label", "").startswith("Golpe"):
                continue
            for who, side in S["player_side"].items():
                x = clip_of(D, idx[side], e["f"])
                if np.isfinite(x[BACK - 8:BACK + 9, 0, 0]).any():
                    keys.append((pid, who, int(e["f"])))
                    X.append(x)
                    face.append(facing(cam, S["side_z"][side]))
                    left.append(hands.get(who) == "L")
    out = {pid: {who: {} for who in S["player_side"]} for pid, S in scenes.items()}
    if not keys:
        return out
    P = torch.from_numpy(features(np.stack(X), np.array(face), np.array(left)))
    nets = _nets(MODEL.stat().st_mtime)
    prob = (sum(predict(n, P) for n in nets) / len(nets)).numpy()
    mine = _reviewed(Path(run_dir).name)
    for (pid, who, f), p in zip(keys, prob):
        k = mine.get((pid, f), int(p.argmax()))
        out[pid][who][f] = (KINDS[k], KINDS[k if k < 2 else int(p[:2].argmax())])
    return out
