"""Conjunto de entrenamiento del detector de bola sacado del propio partido (autoetiquetado).

Etiquetas:
- **positivos**: puntos de trayectorias que cruzan la mesa (recorrido horizontal ≥ ``min_span`` px). En una
  muestra revisada a ojo, 22 de 24 eran la bola (las otras 2, logotipos junto a la bola).
- **negativos difíciles**: puntos de trayectorias cortas (recorrido < ``max_neg_span`` px): casi todos son
  logotipos de camisetas, manos o palas. Solo se usa la pérdida en una ventana alrededor de ellos (el resto del
  fotograma puede tener la bola sin etiquetar).

Los fotogramas (zona de juego a la resolución de trabajo) se guardan en JPEG de calidad 95 junto con sus
vecinos t−1 y t+1. Por defecto se reserva el último 20 % del partido como validación.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch

from .net import STRIDE

CROP = 320


def tracks_to_labels(tracks: list[dict], min_span: float = 120, max_neg_span: float = 60):
    pos, neg = {}, {}
    for t in tracks:
        xs = [v[0] for v in t.values()]
        span = max(xs) - min(xs)
        if span >= min_span:
            for f, p in t.items():
                pos[int(f)] = (float(p[0]), float(p[1]))
        elif span < max_neg_span:
            for f, p in t.items():
                neg.setdefault(int(f), []).append((float(p[0]), float(p[1])))
    return pos, neg


def static_detections(det: dict, radius: float = 4.0, min_frames: int = 15) -> dict[int, list]:
    """Detecciones que se quedan quietas (± ``radius`` px) durante ≥ ``min_frames`` fotogramas seguidos:
    logotipos, marcas de la pared… La bola en juego nunca está quieta tanto tiempo. ``det``: {f: [[x, y], ...]}."""
    out: dict[int, list] = {}

    def close(groups):
        for a in groups:
            if len(a[2]) >= min_frames:
                for g, x, y in a[2]:
                    out.setdefault(g, []).append((x, y))

    active: list[list] = []  # [x, y, [(f, x, y), ...]]
    last = None
    for f in sorted(det):
        if last is not None and f != last + 1:
            close(active)
            active = []
        nxt = []
        for x, y in det[f]:
            m = next((a for a in active if abs(a[0] - x) <= radius and abs(a[1] - y) <= radius), None)
            if m is None:
                m = [x, y, []]
            else:
                active.remove(m)
            m[2].append((f, x, y))
            nxt.append(m)
        close(active)  # los que no han seguido en este fotograma
        active, last = nxt, f
    close(active)
    return out


def extract_frames(video, zone, frames: set[int], out_dir: Path, scale: int = 2, backend: str = "auto",
                   log=print) -> None:
    """Guarda ``out_dir/<f>.jpg`` (recorte de la zona) para cada fotograma pedido, en una sola pasada."""
    from ..io.stream import FrameStream
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = sorted(f for f in frames if not (out_dir / f"{f}.jpg").exists())
    if not todo:
        return
    # se recorren tramos contiguos para no decodificar el partido entero si no hace falta
    runs, a = [], todo[0]
    for p, q in zip(todo, todo[1:] + [None]):
        if q is None or q - p > 300:
            runs.append((a, p + 1))
            a = q
    want = set(todo)
    n = 0
    for a, b in runs:
        for i, im in FrameStream(video, a, b, scale=scale, crop=tuple(zone), backend=backend):
            if i in want:
                cv2.imwrite(str(out_dir / f"{i}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
                n += 1
                if n % 2000 == 0:
                    log(f"  fotogramas guardados: {n}/{len(todo)}")


def build(video, zone, tracks: list[dict], out_dir, n_frames: int, val_frac: float = 0.2, scale: int = 2,
          backend: str = "auto", log=print, pos_tracks: list[dict] = (), extra_neg: dict | None = None,
          max_neg: int = 12000, seed: int = 0, pos_min_span: float = 120) -> dict:
    """``tracks``: trayectorias de la heurística (positivos y negativos difíciles); ``pos_tracks``: trayectorias
    de un modelo anterior (solo positivos: sus trayectorias cortas pueden ser trozos de bola), con recorrido
    horizontal ≥ ``pos_min_span`` px (con el maestro de Uplifting, 30 px: 92 % de precisión y 64 % de las bolas
    en las etiquetas manuales; 120 px se queda en el 41 %); ``extra_neg``: más negativos, p. ej.
    ``static_detections``."""
    out_dir = Path(out_dir)
    x0, y0, w, h = zone
    pos, neg = tracks_to_labels(tracks)
    pos.update(tracks_to_labels(list(pos_tracks), min_span=pos_min_span)[0])
    for f, ps in (extra_neg or {}).items():
        neg.setdefault(int(f), []).extend(ps)
    if len(neg) > max_neg:
        neg = {f: neg[f] for f in random.Random(seed).sample(sorted(neg), max_neg)}
    inside = lambda p: 8 <= p[0] - x0 < w - 8 and 8 <= p[1] - y0 < h - 8
    pos = {f: p for f, p in pos.items() if inside(p)}
    neg = {f: [p for p in ps if inside(p)] for f, ps in neg.items() if f not in pos}
    neg = {f: ps for f, ps in neg.items() if ps}
    split = int(n_frames * (1 - val_frac))
    need = set()
    for f in list(pos) + list(neg):
        need.update((f - 1, f, f + 1))
    log(f"  {len(pos)} positivos, {len(neg)} negativos difíciles; {len(need)} fotogramas a guardar")
    extract_frames(video, zone, need, out_dir / "frames", scale, backend, log)
    rel = lambda p: [round(p[0] - x0, 2), round(p[1] - y0, 2)]
    lab = dict(zone=list(zone), split_frame=split,
               pos={str(f): rel(p) for f, p in sorted(pos.items())},
               neg={str(f): [rel(p) for p in ps] for f, ps in sorted(neg.items())})
    (out_dir / "labels.json").write_text(json.dumps(lab))
    return lab


# ---------------------------------------------------------------------------------------------------------
def load_triplet(frames_dir: Path, f: int) -> np.ndarray:
    ims = [cv2.imread(str(frames_dir / f"{k}.jpg")) for k in (f - 1, f, f + 1)]
    if any(im is None for im in ims):
        raise FileNotFoundError(f"faltan fotogramas alrededor de {f} en {frames_dir}")
    return np.concatenate(ims, 2)  # (H, W, 9)


class BallDataset(torch.utils.data.Dataset):
    """Recortes de CROP×CROP con el mapa de calor objetivo (gaussiana, σ en celdas), desplazamiento y máscara."""

    def __init__(self, root, train: bool = True, sigma: float = 1.0, neg_window: int = 48, epoch_neg: int = 3000,
                 seed: int = 0):
        root = Path(root)
        self.frames_dir = root / "frames"
        lab = json.loads((root / "labels.json").read_text())
        sel = (lambda f: f < lab["split_frame"]) if train else (lambda f: f >= lab["split_frame"])
        self.pos = {int(f): p for f, p in lab["pos"].items() if sel(int(f))}
        self.neg = {int(f): ps for f, ps in lab["neg"].items() if sel(int(f))}
        self.train, self.sigma, self.win = train, sigma, neg_window
        rng = random.Random(seed)
        negs = sorted(self.neg)
        self.items = [("pos", f) for f in sorted(self.pos)]
        self.items += [("neg", f) for f in (rng.sample(negs, min(epoch_neg, len(negs))) if train else negs)]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, k):
        kind, f = self.items[k]
        im = load_triplet(self.frames_dir, f)
        H, W = im.shape[:2]
        rng = np.random.default_rng() if self.train else np.random.default_rng(k)
        anchor = self.pos[f] if kind == "pos" else self.neg[f][rng.integers(len(self.neg[f]))]
        if kind == "pos" and rng.random() < 0.15:  # a veces un recorte cualquiera (la bola puede no estar)
            cx, cy = rng.integers(0, W - CROP + 1), rng.integers(0, H - CROP + 1)
        else:
            m = 24
            cx = int(np.clip(anchor[0] - rng.integers(m, CROP - m), 0, W - CROP))
            cy = int(np.clip(anchor[1] - rng.integers(m, CROP - m), 0, H - CROP))
        x = im[cy:cy + CROP, cx:cx + CROP].astype(np.float32) / 255
        ball = None
        if f in self.pos:
            bx, by = self.pos[f][0] - cx, self.pos[f][1] - cy
            if 0 <= bx < CROP and 0 <= by < CROP:
                ball = [bx, by]
        mask = np.ones((CROP // STRIDE, CROP // STRIDE), np.float32)
        if kind == "neg" and f not in self.pos:  # solo se sabe que no hay bola cerca de los falsos positivos
            mask[:] = 0
            r = self.win // STRIDE
            for px, py in self.neg[f]:
                gx, gy = int((px - cx) / STRIDE), int((py - cy) / STRIDE)
                mask[max(0, gy - r):max(0, gy + r), max(0, gx - r):max(0, gx + r)] = 1
        if self.train:
            if rng.random() < 0.5:  # espejo horizontal
                x = x[:, ::-1]
                mask = mask[:, ::-1]
                if ball:
                    ball[0] = CROP - 1 - ball[0]
            if rng.random() < 0.5:  # tiempo al revés
                x = np.concatenate([x[..., 6:9], x[..., 3:6], x[..., 0:3]], 2)
            x = x * rng.uniform(0.7, 1.3) + rng.uniform(-0.1, 0.1)  # brillo y contraste
            x = x * np.tile(rng.uniform(0.9, 1.1, size=3), 3).astype(np.float32)  # balance de color
            x = np.clip(x, 0, 1)
        hm, off, has = self._target(ball)
        return (torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))), torch.from_numpy(hm),
                torch.from_numpy(off), torch.tensor(has), torch.from_numpy(np.ascontiguousarray(mask)))

    def _target(self, ball):
        n = CROP // STRIDE
        hm = np.zeros((n, n), np.float32)
        if ball is None:
            return hm, np.zeros(4, np.float32), 0.0
        gx, gy = ball[0] / STRIDE - 0.5, ball[1] / STRIDE - 0.5
        ix, iy = int(round(gx)), int(round(gy))
        yy, xx = np.mgrid[0:n, 0:n]
        hm = np.exp(-((xx - gx) ** 2 + (yy - gy) ** 2) / (2 * self.sigma ** 2)).astype(np.float32)
        hm[iy, ix] = 1.0
        return hm, np.array([gx - ix, gy - iy, ix, iy], np.float32), 1.0  # dx, dy y celda


def focal_loss(logit, hm, mask, alpha=2.0, beta=4.0):
    """Pérdida focal de CenterNet; ``hm`` = 1 en el centro de la bola."""
    p = torch.sigmoid(logit.float()).clamp(1e-4, 1 - 1e-4)
    pos = hm.eq(1).float()
    l_pos = -((1 - p) ** alpha) * torch.log(p) * pos
    l_neg = -((1 - hm) ** beta) * (p ** alpha) * torch.log(1 - p) * (1 - pos)
    n = pos.sum().clamp(min=1)
    return ((l_pos + l_neg) * mask).sum() / n
