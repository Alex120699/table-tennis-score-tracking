"""Sonido de un partido listo para dibujarlo junto al vídeo.

Saca, a 100 valores por segundo, la onda, el nivel de dos bandas
(voces y ambiente / botes y golpes), los golpes secos detectados y el espectrograma en trozos de un minuto.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

RATE = 32000
HOP = RATE // 100
WIN = 1024  # 32 ms
TILE_S = 60
MEL_ROWS = 128
F_MIN, F_MAX = 100.0, 14000.0
VOICE = (150.0, 1500.0)
BALL = (2500.0, 10000.0)  # el bote en la mesa y el golpe de la pala son clics secos y agudos


def source(match_id: int, video_path: str) -> Path | None:
    """Un vídeo del partido que tenga sonido: el 1080p de YouTube se descarga sin él; el 4K del 3D lo trae."""
    options = [Path(video_path)]
    points = Path(__file__).parent / "data" / "runs3d" / str(match_id) / "points.json"
    if points.is_file():
        options.append(Path(json.loads(points.read_text(encoding="utf-8"))["video"]))
    for path in options:
        if path.is_file():
            res = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index",
                                  "-of", "csv=p=0", str(path)], capture_output=True, text=True)
            if res.stdout.strip():
                return path
    return None


def samples(video: Path) -> np.ndarray:
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(video), "-map", "0:a:0", "-ac", "1", "-ar", str(RATE),
                          "-f", "s16le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.int16).astype(np.float32) / 32768


def spectrum(x: np.ndarray) -> np.ndarray:
    """Potencia [fotogramas, frecuencias], un fotograma centrado cada 10 ms."""
    x = np.pad(x, WIN // 2)
    n = (len(x) - WIN) // HOP + 1
    frames = np.lib.stride_tricks.sliding_window_view(x, WIN)[::HOP][:n]
    window = np.hanning(WIN).astype(np.float32)
    return np.concatenate([np.abs(np.fft.rfft(frames[i:i + 4000] * window)).astype(np.float32) ** 2
                           for i in range(0, n, 4000)])


def level(power: np.ndarray, band: tuple[float, float]) -> np.ndarray:
    k = slice(int(band[0] * WIN / RATE), int(band[1] * WIN / RATE) + 1)
    return 10 * np.log10(power[:, k].sum(1) + 1e-7)


def clicks(power: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Golpes secos: subidas bruscas de la banda aguda respecto al ruido de los 2 s de alrededor."""
    k = slice(int(BALL[0] * WIN / RATE), int(BALL[1] * WIN / RATE) + 1)
    logp = np.log(power[:, k] + 1e-5)
    rise = np.zeros(len(logp), np.float32)
    rise[2:] = np.maximum(logp[2:] - logp[:-2], 0).mean(1)
    pad = np.pad(rise, 100, mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(pad, 201)[:len(rise)]
    med = np.concatenate([np.median(windows[i:i + 5000], axis=1) for i in range(0, len(rise), 5000)])
    strength = rise - med
    peak = strength == np.array([strength[max(0, i - 5):i + 6].max() for i in range(len(strength))])
    at = np.flatnonzero(peak & (strength > 0.55))
    return at, strength[at]


def norm(v: np.ndarray) -> list[int]:
    lo, hi = np.percentile(v, [2, 99.7])
    return np.clip((v - lo) / max(hi - lo, 1e-6) * 100, 0, 100).round().astype(int).tolist()


def build(video: Path, out: Path) -> Path:
    """Escribe ``audio.json`` y ``spec_<k>.png`` en ``out`` (si no están ya) y devuelve el JSON."""
    target = out / "audio.json"
    if target.is_file():
        return target
    out.mkdir(parents=True, exist_ok=True)
    x = samples(video)
    power = spectrum(x)
    n = len(power)
    # espectrograma con el eje de frecuencias logarítmico
    freqs = np.geomspace(F_MIN, F_MAX, MEL_ROWS + 1) * WIN / RATE
    rows = [power[:, int(a):max(int(a) + 1, int(np.ceil(b)))].mean(1) for a, b in zip(freqs, freqs[1:])]
    db = 10 * np.log10(np.stack(rows[::-1]) + 1e-7)
    lo, hi = np.percentile(db[:, ::7], [20, 99.8])
    grey = (np.clip((db - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)
    width = TILE_S * 100
    for k in range(0, n, width):
        tile = grey[:, k:k + width]
        tile = np.pad(tile, ((0, 0), (0, width - tile.shape[1])))
        cv2.imwrite(str(out / f"spec_{k // width}.png"), cv2.applyColorMap(tile, cv2.COLORMAP_MAGMA))
    # onda: máximo por intervalo, comprimida para que se vean también los sonidos flojos
    m = len(x) // HOP
    peaks = np.abs(x[:m * HOP].reshape(m, HOP)).max(1)
    wave = (np.sqrt(peaks / max(np.percentile(peaks, 99.9), 1e-6)) * 100).clip(0, 100).round().astype(int)
    at, strength = clicks(power)
    data = dict(rate=100, n=n, tile_s=TILE_S, f_min=F_MIN, f_max=F_MAX, wave=wave.tolist(), voice=norm(level(power, VOICE)),
                ball=norm(level(power, BALL)), clicks=[[round(i / 100, 2), round(float(s), 2)] for i, s in zip(at, strength)])
    target.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    return target


if __name__ == "__main__":
    import sqlite3
    import sys

    root = Path(__file__).parent / "data"
    con = sqlite3.connect(root / "matches.db")
    for mid, path in con.execute("SELECT id, video_path FROM matches").fetchall():
        if len(sys.argv) == 1 or str(mid) in sys.argv[1:]:
            video = source(mid, path)
            print(mid, build(video, root / "rally" / "audio" / str(mid)) if video else "sin sonido", flush=True)
