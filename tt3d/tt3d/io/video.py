"""Lectura de vídeo (OpenCV) y transcodificación ligera para el visor (ffmpeg)."""
from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np


@dataclass(frozen=True)
class VideoInfo:
    width: int
    height: int
    fps: float
    frames: int  # estimación del contenedor; el número real lo da la lectura


def probe(path: str | Path) -> VideoInfo:
    cap = _open(path)
    info = VideoInfo(int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                     float(cap.get(cv2.CAP_PROP_FPS)), int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    cap.release()
    return info


def iter_frames(path: str | Path, start: int = 0, stop: int | None = None) -> Iterator[tuple[int, np.ndarray]]:
    """Fotogramas BGR (índice, imagen) leídos secuencialmente, para índices en [start, stop)."""
    cap = _open(path)
    i = 0
    try:
        while i < start:  # saltar sin convertir el fotograma (exacto y mucho más rápido que read)
            if not cap.grab():
                return
            i += 1
        while stop is None or i < stop:
            ok, fr = cap.read()
            if not ok:
                break
            yield i, fr
            i += 1
    finally:
        cap.release()


def read_frame(path: str | Path, index: int) -> np.ndarray:
    for i, fr in iter_frames(path, index, index + 1):
        return fr
    raise IndexError(f"el vídeo {path} no tiene el fotograma {index}")


def make_preview(src: str | Path, dst: str | Path, width: int = 960) -> None:
    """Vídeo ligero para el visor web (H.264 + AAC)."""
    ff = shutil.which("ffmpeg")
    if not ff:
        raise RuntimeError("ffmpeg no está en el PATH")
    subprocess.run([ff, "-y", "-loglevel", "error", "-i", str(src), "-vf", f"scale={width}:-2",
                    "-c:v", "libx264", "-crf", "26", "-c:a", "aac", "-b:a", "64k", str(dst)], check=True)


def _open(path) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"no se puede abrir el vídeo: {path}")
    return cap
