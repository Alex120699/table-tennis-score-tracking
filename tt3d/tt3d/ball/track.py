"""Filtrar candidatos sobre los cuerpos y encadenarlos en trayectorias 2D suaves."""
from __future__ import annotations

import numpy as np

from ..config import BallTrackCfg

BODY = [[11, 12], [11, 23], [12, 24], [23, 24], [23, 25], [25, 27], [24, 26], [26, 28], [11, 13], [12, 14],
        [0, 11], [0, 12]]


def _on_body(poses, k, x, y, W, H, cfg: BallTrackCfg) -> bool:
    for frames in poses.values():
        f = frames[k] if k < len(frames) else None
        if not f:
            continue
        im = np.array(f["img"]) * [W, H]
        for a, b in BODY:
            A, B = im[a], im[b]
            AB = B - A
            t = np.clip(np.dot([x, y] - A, AB) / max(1e-6, AB @ AB), 0, 1)
            if np.linalg.norm(A + t * AB - [x, y]) < cfg.body_dist:
                return True
        if np.linalg.norm(im[0] - [x, y]) < cfg.head_dist:
            return True
    return False


def build_tracks(cands: dict, poses: dict, W: int, H: int, cfg: BallTrackCfg, log=print) -> list[dict[int, list]]:
    """Lista de trayectorias {fotograma: [x, y]} ordenadas por su primer fotograma."""
    cands = {int(k): v for k, v in cands.items()}
    C = {k: [c for c in v if not _on_body(poses, k, c[0], c[1], W, H, cfg)] for k, v in cands.items()}
    ks = sorted(C)
    used: set = set()
    tracks = []

    def nearest(k, p, r):
        best, bi = r, None
        for i, c in enumerate(C.get(k, [])):
            if (k, i) in used:
                continue
            d = np.hypot(c[0] - p[0], c[1] - p[1])
            if d < best:
                best, bi = d, i
        return bi

    for k in ks[1:-1]:
        for i, c in enumerate(C[k]):
            if (k, i) in used:
                continue
            # semilla: terna k-1, k, k+1 con velocidad casi constante
            best = None
            for a, pa in enumerate(C.get(k - 1, [])):
                for b, pb in enumerate(C.get(k + 1, [])):
                    if (k - 1, a) in used or (k + 1, b) in used:
                        continue
                    v = np.hypot(pb[0] - pa[0], pb[1] - pa[1]) / 2
                    if v < cfg.v_min or v > cfg.v_max:
                        continue
                    acc = np.hypot(pa[0] + pb[0] - 2 * c[0], pa[1] + pb[1] - 2 * c[1])
                    if acc < cfg.seed_max_acc and (best is None or acc < best[0]):
                        best = (acc, a, b)
            if not best:
                continue
            tr = {k - 1: C[k - 1][best[1]][:2], k: c[:2], k + 1: C[k + 1][best[2]][:2]}
            for direction in (1, -1):
                kk = k + 2 * direction
                while True:
                    p1, p2 = np.array(tr[kk - direction]), np.array(tr[kk - 2 * direction])
                    pred = 2 * p1 - p2
                    r = cfg.radius0 + cfg.radius_k * np.linalg.norm(p1 - p2)
                    j = nearest(kk, pred, r)
                    if j is None:
                        # se permite un fotograma perdido
                        pred2 = 3 * p1 - 2 * p2
                        j2 = nearest(kk + direction, pred2, r * 1.5)
                        if j2 is None:
                            break
                        tr[kk] = list((p1 + pred2) / 2)
                        kk += direction
                        j = j2
                    tr[kk] = C[kk][j][:2]
                    used.add((kk, j))
                    kk += direction
            if len(tr) >= cfg.min_len:
                used.update({(k - 1, best[1]), (k, i), (k + 1, best[2])})
                tracks.append({int(a): [round(float(b[0]), 1), round(float(b[1]), 1)] for a, b in sorted(tr.items())})
    tracks.sort(key=lambda t: min(t))
    for t in tracks:
        f = sorted(t)
        log(f"  trayectoria {f[0]}-{f[-1]} ({len(t)} puntos) {t[f[0]]} -> {t[f[-1]]}")
    return tracks
