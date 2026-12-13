"""Exportar ``scene.json`` (SPEC §1-2): coordenadas en milímetros enteros, sistema de la mesa."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def _mm(a) -> list[int]:
    return [int(round(v * 1000)) for v in np.asarray(a, float).reshape(-1)]


def camera_view(cam, image_height: int) -> dict:
    """Vista "como el vídeo" del visor: posición de la cámara, un punto 4 m por delante en el eje óptico y el
    campo de visión vertical (grados)."""
    axis = cam.R.T @ np.array([0.0, 0.0, 1.0])
    return dict(pos=[round(float(v), 3) for v in cam.center],
                target=[round(float(v), 3) for v in cam.center + 4.0 * axis],
                vfov=round(float(np.degrees(2 * np.arctan(image_height / 2 / cam.focal))), 1))


def build_scene(fps: float, n: int, players: dict, ball: list, events: dict, bounces: list,
                camera: dict | None = None) -> dict:
    scene = dict(
        fps=fps,
        n=n,
        players={k: [None if q is None else _mm(q) for q in v] for k, v in players.items()},
        ball=[None if p is None else _mm(p) for p in ball],
        events=events,
        bounces=[[round(float(c), 3) for c in b] for b in bounces],
    )
    if camera is not None:
        scene["camera"] = camera
    return scene


def write_scene(scene: dict, path: str | Path) -> None:
    Path(path).write_text(json.dumps(scene, separators=(",", ":")))
