"""Pose 3D de cada jugador fotograma a fotograma con un recorte que le sigue (SPEC §5.1).

Usa la API "legacy" ``mp.solutions.pose`` (MediaPipe ≤ 0.10.14, Python 3.11).

Formato de salida (igual que el prototipo)::

    {"fps": float, "n": int, "players": {nombre: [None | {"world": [[x,y,z,vis]×33], "img": [[u,v]×33]}]}}

``world`` está en ejes de cámara centrados en la cadera (m); ``img`` en fracciones del fotograma completo.
"""
from __future__ import annotations

import cv2

from ..config import PoseCfg
from ..io.video import iter_frames, probe


def extract_poses(video, cfg: PoseCfg, debug_path=None, log=print, start: int = 0, stop: int | None = None) -> dict:
    """Con ``start``/``stop`` procesa solo ese rango; la lista de cada jugador tiene ``None`` antes de ``start``
    para que los índices sigan siendo fotogramas absolutos."""
    import mediapipe as mp  # import diferido: es pesado y solo hace falta en esta etapa

    info = probe(video)
    W, H, fps = info.width, info.height, info.fps
    st = {}
    for name, p in cfg.players.items():
        st[name] = dict(roi=list(p.roi), frames=[None] * start,
                        pose=mp.solutions.pose.Pose(static_image_mode=cfg.static_image_mode,
                                                    model_complexity=cfg.model_complexity,
                                                    min_detection_confidence=cfg.min_detection_confidence))
    ds = cfg.debug_scale
    dbg = None
    if debug_path and cfg.debug_video:
        dbg = cv2.VideoWriter(str(debug_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W // ds, H // ds))
    colors = [(0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255)]
    n = start
    for i, frame in iter_frames(video, start, stop):
        small = cv2.resize(frame, (W // ds, H // ds)) if dbg else None
        for (name, p), col in zip(st.items(), colors):
            x0, y0, x1, y1 = p["roi"]
            X0, Y0, X1, Y1 = int(x0 * W), int(y0 * H), int(x1 * W), int(y1 * H)
            crop = cv2.cvtColor(frame[Y0:Y1, X0:X1], cv2.COLOR_BGR2RGB)
            r = p["pose"].process(crop)
            rec = None
            if r.pose_world_landmarks:
                wl = [[l.x, l.y, l.z, l.visibility] for l in r.pose_world_landmarks.landmark]
                il = [[(X0 + l.x * (X1 - X0)) / W, (Y0 + l.y * (Y1 - Y0)) / H] for l in r.pose_landmarks.landmark]
                rec = dict(world=wl, img=il)
                xs = [q[0] for q in il]
                ys = [q[1] for q in il]
                cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
                hw = max((max(xs) - min(xs)) * cfg.roi_grow_w, cfg.roi_min_half_w)
                hh = max((max(ys) - min(ys)) * cfg.roi_grow_h, cfg.roi_min_half_h)
                p["roi"] = [max(0, cx - hw), max(0, cy - hh), min(1, cx + hw), min(1, cy + hh)]
                if small is not None:
                    for q in il:
                        cv2.circle(small, (int(q[0] * W / ds), int(q[1] * H / ds)), 3, col, -1)
            if small is not None:
                a, b, c, d = [int(v * s / ds) for v, s in zip(p["roi"], (W, H, W, H))]
                cv2.rectangle(small, (a, b), (c, d), (255, 255, 0), 1)
            p["frames"].append(rec)
        if dbg:
            dbg.write(small)
        n = i + 1
        if n % 100 == 0:
            log(f"  pose: {n} fotogramas")
    if dbg:
        dbg.release()
    for p in st.values():
        p["pose"].close()
    return dict(fps=fps, n=n, players={k: v["frames"] for k, v in st.items()})


def detection_counts(poses: dict) -> dict[str, int]:
    return {k: sum(f is not None for f in v) for k, v in poses["players"].items()}
