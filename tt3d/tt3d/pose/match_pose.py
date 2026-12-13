"""Jugadores en 3D para los puntos de un partido (los añade a las escenas de ``tt3d match3d``).

    tt3d match-players configs/PARTIDO.match.yaml --run runs/PARTIDO [--points 0,1,2]

Por punto y por lado de la mesa (``rojo`` = jugador del extremo izquierdo de la imagen, ``negro`` = del derecho;
cambian de lado entre juegos, así que el nombre es el lado, no la persona):
1. Pose 3D con MediaPipe (API legacy, modo seguimiento) sobre un recorte que sigue al jugador desde una región
   inicial de su lado; si se pierde, vuelve a la región inicial.
2. Colocación en el sistema de la mesa (``placement.place_players``: pies en el suelo con nuestra cámara).
3. Filtro: el jugador tiene que estar detrás de su extremo de la mesa (si no, el recorte ha saltado a otra
   persona: árbitro, público, gente de otra mesa) y no puede saltar de sitio de un fotograma al siguiente.

Se lee el vídeo ligero 1080p (``preview_video``), que tiene la misma numeración que el 4K.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np

from ..config import PlacementCfg

# regiones iniciales (fracciones x0, y0, x1, y1) para la cámara de esquina del partido de prueba
ROIS = {"rojo": (0.0, 0.08, 0.45, 1.0), "negro": (0.33, 0.08, 0.98, 0.9)}
GROW_W, GROW_H, MIN_HW, MIN_HH = 0.85, 0.75, 0.10, 0.22


def _in_court(x, z, side: float, margin: float = 0.0):
    """Zona de juego de un lado: su mitad, fuera de la planta de la mesa (detrás o al lado de su extremo) y
    dentro de la pista. Vale con escalares o arrays."""
    zz = z * side
    return (zz > 0.2) & ((zz > 1.2 - margin) | (np.abs(x) > 0.6 - margin)) & (np.abs(z) < 6.0) & (np.abs(x) < 4.0)


def _floor_check(il, cam, W4, H4, side: float) -> str:
    """¿Dónde está la persona? Pie más bajo (tobillos, talones, puntas) al suelo con la cámara.
    "ok": en la zona de juego de su lado; "dudoso": cerca (p. ej. pie estimado bajo la mesa), se descarta el
    fotograma; "otra": claramente otra persona (otra mitad, lejos o fuera de la pista). Si los pies salen de
    cuadro (jugador cercano) no se puede comprobar y se acepta."""
    v, i = max((il[k][1], k) for k in range(27, 33))
    if v > 0.97:
        return "ok"
    x, _, z = cam.on_plane(il[i][0] * W4, v * H4, 0.0)
    if _in_court(x, z, side):
        return "ok"
    if z * side < -0.3 or abs(z) > 7.0 or abs(x) > 4.5:
        return "otra"
    return "dudoso"


def _pose_range(video, f0: int, n: int, rois=ROIS, complexity: int = 1, cam=None, img_wh=None, sides=None) -> dict:
    """Pose por fotograma de cada lado. Con ``cam`` (y ``img_wh``, ``sides``), las detecciones que no están
    detrás de su extremo de la mesa (público, árbitro, gente de otras mesas) se descartan en el momento; si es
    claramente otra persona, se tapa durante 0,5 s y se vuelve a buscar desde la región inicial."""
    import mediapipe as mp

    def new_pose():
        return mp.solutions.pose.Pose(static_image_mode=False, model_complexity=complexity,
                                      min_detection_confidence=0.4, min_tracking_confidence=0.4)
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    W4, H4 = img_wh or (W, H)
    st = {k: dict(roi=list(r), lost=0, frames=[], blocked=[], pose=new_pose()) for k, r in rois.items()}
    for t in range(n):
        ok, frame = cap.read()
        taken = []  # cajas (px) de los jugadores ya encontrados en este fotograma: se tapan para los demás
        for name, p in st.items():
            rec = None
            if ok:
                x0, y0, x1, y1 = p["roi"]
                X0, Y0, X1, Y1 = int(x0 * W), int(y0 * H), int(x1 * W), int(y1 * H)
                if X1 - X0 < 16 or Y1 - Y0 < 16:  # recorte degenerado (jugador en el borde): región inicial
                    p["roi"] = list(rois[name])
                    x0, y0, x1, y1 = p["roi"]
                    X0, Y0, X1, Y1 = int(x0 * W), int(y0 * H), int(x1 * W), int(y1 * H)
                p["blocked"] = [(bx, until) for bx, until in p["blocked"] if until > t]
                masks = taken + [bx for bx, _ in p["blocked"]]
                crop = frame[Y0:Y1, X0:X1]
                if masks:
                    crop = crop.copy()
                    for a0, b0, a1, b1 in masks:
                        crop[max(0, b0 - Y0):max(0, b1 - Y0), max(0, a0 - X0):max(0, a1 - X0)] = 0
                r = p["pose"].process(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
                if r.pose_world_landmarks:
                    il = [[(X0 + l.x * (X1 - X0)) / W, (Y0 + l.y * (Y1 - Y0)) / H] for l in r.pose_landmarks.landmark]
                    xs, ys = [q[0] for q in il], [q[1] for q in il]
                    mx, my = (max(xs) - min(xs)) * 0.15, (max(ys) - min(ys)) * 0.1
                    box = (int((min(xs) - mx) * W), int((min(ys) - my) * H),
                           int((max(xs) + mx) * W), int((max(ys) + my) * H))
                    where = _floor_check(il, cam, W4, H4, sides[name]) if cam is not None else "ok"
                    if where == "otra":
                        p["blocked"].append((box, t + 30))  # otra persona: se tapa y se busca de nuevo
                        p["roi"] = list(rois[name])
                        p["pose"].close()
                        p["pose"] = new_pose()
                        p["frames"].append(None)
                        continue
                    if where == "dudoso":
                        p["frames"].append(None)  # se sigue al mismo, pero este fotograma no vale
                        p["lost"] = 0
                        continue
                    wl = [[l.x, l.y, l.z, l.visibility] for l in r.pose_world_landmarks.landmark]
                    rec = dict(world=wl, img=il)
                    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
                    hw = max((max(xs) - min(xs)) * GROW_W, MIN_HW)
                    hh = max((max(ys) - min(ys)) * GROW_H, MIN_HH)
                    p["roi"] = [max(0, cx - hw), max(0, cy - hh), min(1, cx + hw), min(1, cy + hh)]
                    taken.append(box)
                    p["lost"] = 0
                else:
                    p["lost"] += 1
                    if p["lost"] >= 3:  # se ha perdido: vuelve a la región inicial
                        p["roi"] = list(rois[name])
            p["frames"].append(rec)
    for p in st.values():
        p["pose"].close()
    return dict(n=n, players={k: v["frames"] for k, v in st.items()})


def table_sides(cam, names=("rojo", "negro")) -> dict:
    """Signo de z del extremo de la mesa de cada lado de la imagen (el primer nombre es el izquierdo)."""
    from ..config import TABLE_HALF_L, TABLE_Y
    u = cam.project(np.array([[0, TABLE_Y, -TABLE_HALF_L], [0, TABLE_Y, TABLE_HALF_L]], float))[:, 0]
    left = -1.0 if u[0] < u[1] else 1.0
    return {names[0]: left, names[1]: -left}


def _plausible(players: dict, sides: dict | None = None, max_step: float = 0.35) -> dict:
    """Quita los fotogramas en que el jugador no está detrás de su extremo de la mesa o salta de sitio.
    ``sides``: signo de z del extremo de cada lado (``table_sides``); sin él, la mediana del punto."""
    out = {}
    for name, fr in players.items():
        hip = np.array([(f[23] + f[24]) / 2 if f is not None else [np.nan] * 3 for f in fr])
        ok = np.isfinite(hip).all(1)
        if ok.sum() < 5:
            out[name] = [None] * len(fr)
            continue
        side = sides[name] if sides and name in sides else np.sign(np.nanmedian(hip[ok, 2]))
        good = ok & _in_court(hip[:, 0], hip[:, 2], side, margin=0.2)
        # saltos: comparar con la mediana móvil de las posiciones buenas
        idx = np.nonzero(good)[0]
        for i in idx:
            near = idx[(idx >= i - 15) & (idx <= i + 15)]
            if np.linalg.norm(hip[i, [0, 2]] - np.median(hip[near][:, [0, 2]], 0)) > max_step * 2:
                good[i] = False
        out[name] = [f if g else None for f, g in zip(fr, good)]
    return out


def _fill_gaps(players: dict, max_gap: int = 12) -> dict:
    """Interpola linealmente los huecos cortos (pose perdida unos fotogramas) para que la figura no parpadee."""
    out = {}
    for name, fr in players.items():
        fr = list(fr)
        idx = [i for i, f in enumerate(fr) if f is not None]
        for a, b in zip(idx, idx[1:]):
            if 1 < b - a <= max_gap + 1:
                A, B = np.asarray(fr[a]), np.asarray(fr[b])
                for i in range(a + 1, b):
                    w = (i - a) / (b - a)
                    fr[i] = (1 - w) * A + w * B
        out[name] = fr
    return out


def point_players(video, cam, F0: int, n: int, img_w: int, img_h: int) -> tuple[dict, dict]:
    """Jugadores del punto (fotogramas F0 … F0+n−1). Devuelve ({nombre: [None | (33, 3)]}, estadísticas)."""
    from .placement import place_players
    sides = table_sides(cam)
    poses = _pose_range(video, F0, n, cam=cam, img_wh=(img_w, img_h), sides=sides)
    placed = place_players(poses, cam, img_w, img_h, PlacementCfg(hip_jump=10.0), log=lambda *a: None)
    good = _plausible(placed, sides)
    stats = {k: dict(pose=sum(f is not None for f in poses["players"][k]), ok=sum(f is not None for f in v))
             for k, v in good.items()}
    good = _fill_gaps(good)
    for k, v in good.items():
        stats[k]["filled"] = sum(f is not None for f in v)
    return good, stats


def _one(args):
    run_dir, pid, video, cal, W, H = args
    from ..calib.table import calibrate
    from ..scene.export import _mm
    d = Path(run_dir) / "points" / str(pid)
    scene_p = d / "scene.json"
    if not scene_p.exists():
        return pid, None
    t = time.time()
    cam, _ = calibrate(cal, W, H)
    S = json.loads(scene_p.read_text())
    players, st = point_players(video, cam, S["frame0"], S["n"], W, H)
    S["players"] = {k: [None if q is None else _mm(q) for q in v] for k, v in players.items()}
    txt = json.dumps(S, separators=(",", ":"))
    scene_p.write_text(txt)
    if (d / "viewer").exists():
        (d / "viewer" / "poses.json").write_text(txt)
    return pid, dict(st, seconds=round(time.time() - t, 1))


def run_match_players(cfg, run_dir, points=None, workers: int = 12, log=print) -> dict:
    from concurrent.futures import ProcessPoolExecutor
    from ..io.stream import stream_info
    run_dir = Path(run_dir)
    info = stream_info(cfg.video)
    video = cfg.preview_video or cfg.video
    ids = sorted(int(p.name) for p in (run_dir / "points").iterdir() if p.is_dir() and p.name.isdigit())
    ids = [i for i in ids if points is None or i in points]
    res = {}
    with ProcessPoolExecutor(workers) as ex:
        for pid, st in ex.map(_one, [(str(run_dir), i, str(video), cfg.calibration, info.width, info.height)
                                     for i in ids]):
            res[pid] = st
            log(f"  punto {pid}: {st}")
    return res
