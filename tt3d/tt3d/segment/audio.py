"""Transitorios de audio (golpes de pala y botes) para segmentar un partido en puntos.

El audio se lee en bloques con ffmpeg (memoria constante). Un impacto de la bola es un chasquido corto y de
banda ancha: se mide el flujo espectral positivo en 1,5–8 kHz con ventanas de ~11 ms, y se buscan picos sobre
un umbral adaptativo (mediana + k·MAD de los últimos segundos), separados al menos ``min_gap_s``.
"""
from __future__ import annotations

import subprocess
from dataclasses import dataclass

import numpy as np

SR = 22050
HOP = 256  # 11,6 ms
WIN = 512


@dataclass
class Onsets:
    times: np.ndarray  # s
    strength: np.ndarray  # flujo normalizado (múltiplos del MAD local)
    envelope: np.ndarray  # flujo por ventana (para depurar y para la actividad)
    hop_s: float


def read_audio(video: str, start: float = 0.0, duration: float | None = None, block_s: float = 60.0):
    """Genera bloques mono float32 a SR Hz."""
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-ss", f"{start}", "-i", str(video)]
    if duration is not None:
        cmd += ["-t", f"{duration}"]
    cmd += ["-vn", "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    n = int(block_s * SR) * 4
    try:
        while True:
            b = p.stdout.read(n)
            if not b:
                break
            yield np.frombuffer(b[: len(b) // 4 * 4], np.float32)
    finally:
        p.stdout.close()
        p.wait()


def band_flux(video: str, start: float = 0.0, duration: float | None = None, band=(1500.0, 8000.0)) -> np.ndarray:
    """Flujo espectral positivo (log-magnitud) en la banda, una muestra cada HOP."""
    freqs = np.fft.rfftfreq(WIN, 1 / SR)
    sel = (freqs >= band[0]) & (freqs <= band[1])
    w = np.hanning(WIN).astype(np.float32)
    out, prev, tail = [], None, np.zeros(0, np.float32)
    for blk in read_audio(video, start, duration):
        x = np.concatenate([tail, blk])
        n = (len(x) - WIN) // HOP + 1
        if n <= 0:
            tail = x
            continue
        idx = np.arange(WIN)[None, :] + HOP * np.arange(n)[:, None]
        S = np.log1p(1000 * np.abs(np.fft.rfft(x[idx] * w, axis=1))[:, sel])
        d = np.diff(S, axis=0, prepend=S[:1] if prev is None else prev[None])
        out.append(np.maximum(d, 0).mean(axis=1))
        prev, tail = S[-1], x[n * HOP:]
    return np.concatenate(out) if out else np.zeros(0)


def pick_onsets(flux: np.ndarray, start: float = 0.0, k: float = 6.0, window_s: float = 3.0,
                min_gap_s: float = 0.08) -> Onsets:
    hop_s = HOP / SR
    w = max(3, int(window_s / hop_s))
    # mediana y MAD móviles (sobre ventanas sin solapar, interpoladas): barato y robusto
    nb = max(1, len(flux) // w)
    blocks = flux[: nb * w].reshape(nb, w)
    med = np.median(blocks, axis=1)
    mad = np.median(np.abs(blocks - med[:, None]), axis=1) + 1e-6
    centers = (np.arange(nb) + 0.5) * w
    med_i = np.interp(np.arange(len(flux)), centers, med)
    mad_i = np.interp(np.arange(len(flux)), centers, mad)
    z = (flux - med_i) / mad_i
    peaks = np.flatnonzero((z[1:-1] > k) & (z[1:-1] >= z[:-2]) & (z[1:-1] > z[2:])) + 1
    keep, last = [], -1e9
    for i in peaks:  # supresión de no máximos en min_gap_s
        if (i - last) * hop_s >= min_gap_s:
            keep.append(i)
            last = i
        elif z[i] > z[keep[-1]]:
            keep[-1] = i
            last = i
    keep = np.array(keep, int)
    return Onsets(start + keep * hop_s, z[keep], flux, hop_s)


def onsets(video: str, start: float = 0.0, duration: float | None = None, **kw) -> Onsets:
    return pick_onsets(band_flux(video, start, duration), start, **kw)
